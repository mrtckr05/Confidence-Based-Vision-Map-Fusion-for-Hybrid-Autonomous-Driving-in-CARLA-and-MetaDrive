"""
Map Planner — MetaDrive Hibrit
───────────────────────────────
MetaDrive navigation API'sinden ego-şerit waypoint'lerini alır,
CTE (cross-track error) ve heading_error hesaplar, eğrilik yarıçapını
tahmin eder.

CARLA src_hybrid/planning/map_planner.py ile aynı arayüz:
    planner = MapPlanner(env, num_points=10, spacing_m=3.0)
    wps    = planner.get_ahead_waypoints(vehicle)
    R      = planner.curvature_radius(wps)
    cte, heading, target = planner.compute_errors(vehicle, wps, R)

MetaDrive'da CARLA GlobalRoutePlanner yerine `vehicle.navigation`
ve `current_ref_lanes` zinciri kullanılır.
"""
import numpy as np


class _Waypoint:
    """
    CARLA waypoint sözleşmesini taklit eden hafif sınıf.
    Sadece transform.location.x/y/z ve rotation.yaw alanlarını taşır.
    """
    def __init__(self, x: float, y: float, z: float, yaw_rad: float):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.yaw_rad = float(yaw_rad)

    @property
    def location(self):
        return self

    @property
    def rotation(self):
        return self

    @property
    def yaw(self):
        # CARLA derece bekler — biz radyan tutuyoruz, derece olarak ver
        return float(np.degrees(self.yaw_rad))


class MapPlanner:
    """
    MetaDrive navigation API üzerinden ileri waypoint'ler.
    """

    def __init__(self, env, num_points: int = 12, spacing_m: float = 3.0):
        self.env        = env
        self.num_points = num_points
        self.spacing_m  = spacing_m

    # ── Waypoint listesi ─────────────────────────────────────────────────────
    def get_ahead_waypoints(self, vehicle, route_option=None) -> list:
        """
        Global route — MetaDrive `vehicle.navigation.checkpoints` zinciri
        boyunca, mevcut konumdan spacing_m aralıklı num_points waypoint döndürür.

        CARLA `GlobalRoutePlanner.trace_route()` muadili: MetaDrive zaten
        spawn↔destination arasında en kısa yolu `checkpoints` listesinde tutar.
        Biz bu zinciri lane-lane gezerek, mevcut "current_ref" + tüm sonraki
        "next_ref" segmentlerinde ileri sweep yaparız.
        """
        nav = getattr(vehicle, "navigation", None)
        current_lane = getattr(vehicle, "lane", None)
        if nav is None or current_lane is None:
            return []

        try:
            long_pos, _ = current_lane.local_coordinates(vehicle.position)
        except Exception:
            return []

        # Ego lane'in hangi şerit indeksinde olduğunu sakla
        current_ref = list(getattr(nav, "current_ref_lanes", []) or [])
        try:
            lane_idx = current_ref.index(current_lane)
        except ValueError:
            lane_idx = 0

        # ── Global lane zinciri kur ──────────────────────────────────────
        # MetaDrive navigation.checkpoints = [node0, node1, node2, ...]
        # Aralarındaki kenarlar (road segmentleri) road_network.graph üzerinde
        # bulunur. Her kenarda paralel lane listesi var — biz mümkün olduğunca
        # ego lane_idx'i koruruz (şerit değiştirmeyiz).
        lane_chain = [current_lane]
        try:
            checkpoints = list(nav.checkpoints)
            graph       = self.env.current_map.road_network.graph

            # Mevcut lane'in olduğu road kenarını bul
            cur_idx = getattr(current_lane, "index", None)   # (from, to, lane_id)
            start_pair = None
            if cur_idx is not None and len(cur_idx) >= 2:
                # checkpoints içinde bu kenarın yerini bul
                for i in range(len(checkpoints) - 1):
                    if (checkpoints[i] == cur_idx[0]
                            and checkpoints[i + 1] == cur_idx[1]):
                        start_pair = i
                        break

            if start_pair is None:
                # Eşleşme bulunamadıysa next_ref'e tek-segment fallback
                next_ref = list(getattr(nav, "next_ref_lanes", []) or [])
                if next_ref and lane_idx < len(next_ref):
                    lane_chain.append(next_ref[lane_idx])
            else:
                # checkpoints[i+1..N] zincirinin tüm lane'lerini topla
                for j in range(start_pair + 1, len(checkpoints) - 1):
                    n1, n2 = checkpoints[j], checkpoints[j + 1]
                    parallel_lanes = graph.get(n1, {}).get(n2, [])
                    if not parallel_lanes:
                        break
                    pick = parallel_lanes[min(lane_idx,
                                              len(parallel_lanes) - 1)]
                    lane_chain.append(pick)
        except Exception:
            pass

        # ── Zincir boyunca spacing_m aralıklı waypoint üret ─────────────
        wps = []
        # Mevcut konumu başa koy
        try:
            cur_pos = current_lane.position(long_pos, 0.0)
            cur_h   = current_lane.heading_theta_at(long_pos)
            wps.append(_Waypoint(cur_pos[0], cur_pos[1], 0.0, cur_h))
        except Exception:
            return []

        chain_i = 0
        s = long_pos
        for _ in range(self.num_points):
            s_target = s + self.spacing_m
            # Mevcut lane'in sonunu aştıysa zincirde sonraki lane'e geç
            while chain_i < len(lane_chain) and s_target > lane_chain[chain_i].length - 0.05:
                overflow = s_target - lane_chain[chain_i].length
                chain_i += 1
                if chain_i >= len(lane_chain):
                    chain_i -= 1
                    s_target = lane_chain[chain_i].length - 0.05
                    break
                s_target = overflow

            lane = lane_chain[chain_i]
            try:
                pos     = lane.position(s_target, 0.0)
                heading = lane.heading_theta_at(s_target)
            except Exception:
                break

            wps.append(_Waypoint(pos[0], pos[1], 0.0, heading))
            s = s_target

        return wps[: self.num_points]

    # ── CTE + Heading error ─────────────────────────────────────────────────
    def compute_errors(self, vehicle, waypoints, curvature_radius=9999.0):
        if len(waypoints) < 2:
            return 0.0, 0.0, None

        veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
        veh_yaw = float(vehicle.heading_theta)

        # Eğriliğe göre dinamik lookahead.
        # CARLA tarafındaki orjinal (kısa) mesafelere dönüyoruz. İleriye çok uzun
        # bakmak Stanley kontrolcüsünün virajı çok erken kesip sapıtmasına yol açar.
        if curvature_radius < 15:
            lookahead_idx = 1              # ~3m ileri (keskin virajda tam önünü takip et)
        elif curvature_radius < 50:
            lookahead_idx = 2              # ~6m ileri
        else:
            lookahead_idx = 3              # ~9m ileri (en uzak mesafeyi kısalttık)

        lookahead_idx = min(lookahead_idx, len(waypoints) - 1)
        target = waypoints[lookahead_idx]

        dx = target.x - veh_pos[0]
        dy = target.y - veh_pos[1]

        # Bisiklet/kara-eksen CTE (CARLA ile aynı formül)
        cte = -np.sin(veh_yaw) * dx + np.cos(veh_yaw) * dy

        heading_error = target.yaw_rad - veh_yaw
        heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi

        return float(cte), float(heading_error), target

    # ── Eğrilik yarıçapı ────────────────────────────────────────────────────
    def curvature_radius(self, waypoints: list) -> float:
        if len(waypoints) < 3:
            return 9999.0

        p1 = waypoints[0]
        p2 = waypoints[min(2, len(waypoints) - 1)]
        p3 = waypoints[min(5, len(waypoints) - 1)]

        ax, ay = p1.x, p1.y
        bx, by = p2.x, p2.y
        cx, cy = p3.x, p3.y

        D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(D) < 1e-6:
            return 9999.0

        ux = ((ax**2 + ay**2) * (by - cy) +
              (bx**2 + by**2) * (cy - ay) +
              (cx**2 + cy**2) * (ay - by)) / D
        uy = ((ax**2 + ay**2) * (cx - bx) +
              (bx**2 + by**2) * (ax - cx) +
              (cx**2 + cy**2) * (bx - ax)) / D

        radius = np.sqrt((ax - ux)**2 + (ay - uy)**2)
        return float(np.clip(radius, 1.0, 9999.0))

    # ── Görselleştirme için piksel dönüşüm ──────────────────────────────────
    def waypoints_to_image(self, waypoints: list, vehicle,
                           img_w: int, img_h: int,
                           fov_deg: float = 90.0,
                           cam_x: float = 0.0, cam_z: float = 1.5,
                           cam_pitch_deg: float = 0.0) -> list:
        """
        2D dünya koordinatındaki waypoint'leri kamera düzlemine pinhole
        projeksiyonla yansıtır. Kamera ileri yön = ego yön, z=cam_z.
        """
        veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
        veh_yaw = float(vehicle.heading_theta)

        fov_rad = np.radians(fov_deg)
        f       = img_w / (2.0 * np.tan(fov_rad / 2.0))
        cos_h   = np.cos(-veh_yaw)
        sin_h   = np.sin(-veh_yaw)
        pitch   = np.radians(cam_pitch_deg)

        pixels = []
        for wp in waypoints:
            dx = wp.x - veh_pos[0]
            dy = wp.y - veh_pos[1]
            # Dünya -> araç koordinatı (ileri = x_veh, sol = y_veh)
            x_veh = dx * cos_h - dy * sin_h
            y_veh = dx * sin_h + dy * cos_h
            z_veh = -cam_z       # waypoint zemin seviyesinde, kamera yukarıda

            x_cam = x_veh - cam_x
            if x_cam <= 0.5:
                continue

            # Kamera düzlemi: ileri=Z, sağ=-Y_veh, aşağı=-Z_veh (pinhole)
            # Pixel koordinatları:
            px = int(img_w / 2 + f * (-y_veh / x_cam))
            py = int(img_h / 2 + f * (-z_veh / x_cam))

            if 0 <= px < img_w and 0 <= py < img_h:
                pixels.append((px, py))

        return pixels
