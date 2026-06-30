import numpy as np
import carla


class MapPlanner:
    """
    CARLA haritasından ego-şerit waypoint'lerini alır,
    CTE (cross-track error) ve heading_error hesaplar,
    eğrilik yarıçapını tahmin eder.

    UNet görüntüsüne bağımlılık yok — kaynak doğrudan CARLA Map API.
    """

    def __init__(self, world: carla.World,
                 num_points: int = 10,
                 spacing_m: float = 3.0):
        """
        num_points : İleride kaç waypoint alınacak.
        spacing_m  : Ardışık waypoint'ler arası mesafe (metre).
        """
        self.world      = world
        self.cmap       = world.get_map()
        self.num_points = num_points
        self.spacing_m  = spacing_m

    # ── Waypoint listesi ──────────────────────────────────────────────────────
    def get_ahead_waypoints(self, vehicle: carla.Actor,
                            route_option=None) -> list:
        """
        Aracın bulunduğu şeritten ileriye doğru waypoint listesi döndürür.
        Her eleman bir carla.Waypoint nesnesidir.

        route_option : RoadOption (LEFT/RIGHT/STRAIGHT/None).
                       Kavşak yakınında doğru kolu seçmek için kullanılır.
        """
        current_wp = self.cmap.get_waypoint(
            vehicle.get_location(),
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )
        if current_wp is None:
            return []

        wps = [current_wp]
        wp  = current_wp

        for _ in range(self.num_points - 1):
            nexts = wp.next(self.spacing_m)
            if not nexts:
                break

            if route_option is not None and len(nexts) > 1:
                # Kavşakta doğru kolu seç
                chosen = self._pick_by_option(
                    nexts,
                    route_option,
                    wp,
                )
            else:
                chosen = nexts[0]

            wps.append(chosen)
            wp = chosen

        return wps

    # ── CTE + Heading error ───────────────────────────────────────────────────
    def compute_errors(self, vehicle, waypoints, curvature_radius=9999.0):
        if len(waypoints) < 2:
            return 0.0, 0.0, None

        ego_tf  = vehicle.get_transform()
        ego_yaw = np.radians(ego_tf.rotation.yaw)

        # Eğriliğe göre dinamik lookahead
        # Düz yol  (R > 50m) → uzağa bak (indeks 4, ~20m)
        # Viraj    (R < 50m) → yakına bak (indeks 1, ~5m)
        # Keskin   (R < 15m) → çok yakına bak (indeks 0, ~3m)
        if curvature_radius < 15:
            lookahead_idx = 0
        elif curvature_radius < 50:
            lookahead_idx = 1
        else:
            lookahead_idx = 4

        lookahead_idx = min(lookahead_idx, len(waypoints) - 1)
        target_wp     = waypoints[lookahead_idx]

        target_loc = target_wp.transform.location
        ego_loc    = ego_tf.location

        dx = target_loc.x - ego_loc.x
        dy = target_loc.y - ego_loc.y

        cte           = -np.sin(ego_yaw) * dx + np.cos(ego_yaw) * dy
        wp_yaw        = np.radians(target_wp.transform.rotation.yaw)
        heading_error = wp_yaw - ego_yaw
        heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi

        return float(cte), float(heading_error), target_wp

    # ── Eğrilik yarıçapı ──────────────────────────────────────────────────────
    def curvature_radius(self, waypoints: list) -> float:
        """
        Ardışık 3 waypoint'ten çember geometrisiyle eğrilik yarıçapı (metre).
        Düz yolda 9999 döner.
        """
        if len(waypoints) < 3:
            return 9999.0

        p1 = waypoints[0].transform.location
        p2 = waypoints[min(2, len(waypoints)-1)].transform.location
        p3 = waypoints[min(5, len(waypoints)-1)].transform.location

        ax, ay = p1.x, p1.y
        bx, by = p2.x, p2.y
        cx, cy = p3.x, p3.y

        # Üç nokta üzerinden çember yarıçapı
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

    # ── Görselleştirme için piksel dönüşüm ───────────────────────────────────
    def waypoints_to_image(self, waypoints: list, vehicle: carla.Actor,
                           img_w: int, img_h: int,
                           fov_deg: float = 110.0,
                           cam_x: float = 2.5, cam_z: float = 1.5,
                           cam_pitch_deg: float = -10.0) -> list:
        """
        3D waypoint'leri kamera görüntüsündeki piksel koordinatlarına çevirir.
        Sadece görselleştirme için kullanılır — kontrol hesaplamalarında değil.

        Dönüş: [(px, py), ...] — görüntü dışı noktalar atlanır.
        """
        ego_tf  = vehicle.get_transform()
        fov_rad = np.radians(fov_deg)
        f       = img_w / (2.0 * np.tan(fov_rad / 2.0))

        # Kamera -> araç offset (basit yaklaşım)
        cam_yaw   = np.radians(ego_tf.rotation.yaw)
        cam_pitch = np.radians(cam_pitch_deg)

        pixels = []
        for wp in waypoints:
            loc = wp.transform.location

            # Dünya → araç koordinatı
            dx = loc.x - ego_tf.location.x
            dy = loc.y - ego_tf.location.y
            dz = loc.z - ego_tf.location.z

            # Araç ekseni (yaw dönüşümü)
            x_veh =  np.cos(cam_yaw) * dx + np.sin(cam_yaw) * dy
            y_veh = -np.sin(cam_yaw) * dx + np.cos(cam_yaw) * dy
            z_veh = dz - cam_z

            # Kamera pitch dönüşümü
            x_cam = x_veh - cam_x
            y_cam = y_veh
            z_cam = (np.cos(cam_pitch) * z_veh -
                     np.sin(cam_pitch) * x_cam)
            x_cam = (np.sin(cam_pitch) * z_veh +
                     np.cos(cam_pitch) * x_cam)

            if x_cam <= 0.5:   # kameranın arkası
                continue

            # Projeksiyon
            px = int(img_w / 2 + f * (-y_cam / x_cam))
            py = int(img_h / 2 + f * (-z_cam / x_cam))

            if 0 <= px < img_w and 0 <= py < img_h:
                pixels.append((px, py))

        return pixels

    # ── Yardımcı: kavşakta kol seçimi ────────────────────────────────────────
    @staticmethod
    def _pick_by_option(nexts: list, route_option,
                        current_wp: carla.Waypoint) -> carla.Waypoint:
        """
        Birden fazla devam yolu varsa RoadOption'a en uygun olanı seç.
        Eşleşme bulunamazsa ilk elemanı döndür.
        """
        from agents.navigation.local_planner import RoadOption

        pref = {
            RoadOption.LEFT    : +1,
            RoadOption.RIGHT   : -1,
            RoadOption.STRAIGHT:  0,
        }.get(route_option, None)

        if pref is None or len(nexts) == 1:
            return nexts[0]

        fwd = current_wp.transform.rotation.get_forward_vector()
        fx, fy = float(fwd.x), float(fwd.y)

        def _signed_angle_deg(nx: float, ny: float) -> float:
            # + açı: sola, - açı: sağa
            cross = fx * ny - fy * nx
            dot = fx * nx + fy * ny
            return float(np.degrees(np.arctan2(cross, dot)))

        best, best_score = nexts[0], float('inf')
        for wp in nexts:
            loc = wp.transform.location
            cur = current_wp.transform.location
            vx = float(loc.x - cur.x)
            vy = float(loc.y - cur.y)
            norm = np.hypot(vx, vy)
            if norm < 1e-5:
                continue

            nx, ny = vx / norm, vy / norm
            ang = _signed_angle_deg(nx, ny)

            # U dönüşlerine güçlü ceza
            score = 0.0
            if abs(ang) > 120.0:
                score += 500.0

            if pref > 0:   # LEFT
                score += (0.0 if ang >= 5.0 else 200.0) + abs(abs(ang) - 35.0)
            elif pref < 0:  # RIGHT
                score += (0.0 if ang <= -5.0 else 200.0) + abs(abs(ang) - 35.0)
            else:          # STRAIGHT
                score += abs(ang)

            if score < best_score:
                best, best_score = wp, score
        return best