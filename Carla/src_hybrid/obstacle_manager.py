"""
Obstacle Manager — State Machine + YOLO + Depth + Trafik Işığı + Lane Verification
──────────────────────────────────────────────────────────────────────────────────────
YOLO tespitlerini depth kamerasıyla birleştirip state machine ile
kararlı engel yönetimi sağlar.

State'ler:
    CRUISING  → Engel yok, normal sürüş
    SLOWING   → Engel 8-20m arası, yavaşla
    STOPPED   → Engel <8m veya kırmızı ışık, tam dur
    RESUMING  → Engel uzaklaştı, kademeli hızlan (1.5s)

Lane Verification (HD Map projeksiyonu):
    YOLO tespiti → Depth ile 3D dünya koordinatı hesapla
    → CARLA map.get_waypoint() ile şerit sorgusu
    → Farklı şerit → yoksay (park halindeki araç, karşı şerit vb.)
    → Mesafe bazlı güven: yakın (<6m) → her zaman tepki ver
"""

import carla
import math
import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List


class ObstacleState(Enum):
    CRUISING = "CRUISING"
    SLOWING  = "SLOWING"
    STOPPED  = "STOPPED"
    RESUMING = "RESUMING"


@dataclass
class ObstacleAction:
    """ObstacleManager'ın her frame döndürdüğü aksiyon."""
    throttle_mul : float = 1.0        # 0.0–1.0 arası çarpan
    brake        : float = 0.0        # 0.0–1.0 fren değeri
    state        : ObstacleState = ObstacleState.CRUISING
    closest_m    : float = 999.0      # en yakın engelin mesafesi
    closest_name : str   = ""         # en yakın engelin adı
    traffic_light: str   = "NONE"     # RED / YELLOW / GREEN / NONE
    stuck        : bool  = False      # engel yüzünden tıkandı mı
    right_bypass : bool  = False      # sağdaki engeli geçme modu aktif mi


class ObstacleManager:
    """
    YOLO + Depth Kamera + CARLA Trafik Işığı + Lane Verification → State Machine.

    Her frame `update()` çağrılır, ObstacleAction döner.
    main.py bu action'a göre throttle/brake override yapar.
    """

    # ── Temel mesafe eşikleri (hıza göre artırılır) ──────────────────────────
    BASE_STOP_DISTANCE  = 8.0       # metre — tam dur
    BASE_SLOW_DISTANCE  = 20.0      # metre — yavaşla
    SPEED_STOP_FACTOR   = 0.5       # her m/s için +0.5m dur mesafesi
    SPEED_SLOW_FACTOR   = 0.3       # her m/s için +0.3m yavaşlama mesafesi

    # Hysteresis — ping-pong'u engellemek için geri dönüş eşikleri farklı
    RESUME_DISTANCE  = 15.0     # STOPPED → RESUMING
    CLEAR_DISTANCE   = 25.0     # SLOWING → CRUISING

    # Kademeli hızlanma süresi
    RESUME_DURATION  = 1.5      # saniye

    # Virajda mesafe eşiklerini azaltma çarpanı
    CURVE_DIST_FACTOR = 0.6     # virajda dur/yavaşla mesafesi ×0.6
    CURVE_THRESHOLD   = 50.0    # eğrilik yarıçapı bunun altındaysa "viraj"

    # Ego-lane koridoru (perspektif-farkındalıklı — ön-filtre)
    LANE_HALF_NEAR = 0.15       # yakında: merkez ±15%
    LANE_HALF_FAR  = 0.35       # uzakta: merkez ±35%

    # İlgilendiğimiz COCO sınıfları
    OBSTACLE_IDS = {0, 2, 3, 5, 7}   # person, car, motorcycle, bus, truck

    # False positive filtreleri
    MIN_BBOX_AREA      = 1500    # piksel²
    PERSON_CONF_THRESH = 0.60    # person sınıfı için

    # Karşıdan gelen araç filtresi
    ONCOMING_SPEED_FACTOR = 1.5  # kapanma hızı > speed × 1.5 → karşı yön

    # Lane Verification — mesafe bazlı güven katmanı
    LANE_CHECK_SKIP_DIST  = 6.0   # bu mesafenin altında şerit fark etmez (güvenlik)
    LANE_CHECK_MIN_DIST   = 8.0   # bu mesafenin üstünde kesin şerit kontrolü

    # Kamera parametreleri (pixel→dünya projeksiyonu için)
    CAM_FOV_DEG  = 110.0
    CAM_X        = 2.5       # kameranın aracın önünde mesafesi (m)
    CAM_Z        = 0.7       # kameranın yerden yüksekliği (m)

    # Stuck detection — engel yüzünden tıkanma tespiti
    STUCK_TIMEOUT      = 12.0    # saniye

    # Sağdaki engeli geçme (curbside / park aracı false-stop çözümü)
    RIGHT_BYPASS_TIMEOUT = 3.0   # saniye — sağdaki engel yüzünden bu kadar durunca devam et
    RIGHT_LATERAL_M      = 1.2   # engelin yanal mesafesi (m, sağ +) bunu geçerse "sağdaki/yan engel"

    def __init__(self, yolo_detector, world_map=None):
        self.yolo      = yolo_detector
        self._state    = ObstacleState.CRUISING
        self._resume_timer = 0.0
        self._world_map    = world_map

        # Stuck tracking
        self._obstacle_stopped_timer = 0.0
        self._stopped_by_obstacle    = False

        # Kapanma hızı takibi (karşıdan gelen araç filtresi)
        self._prev_closest_m = 999.0

        # Sağdaki engeli geçme modu (curbside false-stop)
        self._right_bypass = False

        # Kamera intrinsics (bir kere hesapla)
        fov_rad = self.CAM_FOV_DEG * math.pi / 180.0
        self._fx = 640 / (2.0 * math.tan(fov_rad / 2.0))   # varsayılan img_w=640
        self._fy = self._fx   # kare piksel varsayımı

    @property
    def state(self) -> ObstacleState:
        return self._state

    def update(self, img_bgr: np.ndarray,
               depth_meters: Optional[np.ndarray],
               vehicle,
               dt: float,
               speed: float = 0.0,
               curvature: float = 9999.0) -> ObstacleAction:
        """
        Her frame çağrılır.

        Parameters
        ----------
        img_bgr      : BGR görüntü (YOLO için)
        depth_meters : Depth kamera çıktısı (H×W float32, metre cinsinden)
        vehicle      : CARLA vehicle actor (trafik ışığı + lane verification)
        dt           : Zaman adımı (senkron modda sabit)
        speed        : Araç hızı (m/s) — dinamik fren mesafesi için
        curvature    : Eğrilik yarıçapı (m) — virajda mesafe ayarı

        Returns
        -------
        ObstacleAction
        """
        # ── Dinamik mesafe eşikleri ───────────────────────────────────────────
        stop_dist = self.BASE_STOP_DISTANCE + speed * self.SPEED_STOP_FACTOR
        slow_dist = self.BASE_SLOW_DISTANCE + speed * self.SPEED_SLOW_FACTOR

        # Virajda mesafe eşiklerini düşür (yan şerit false positive azaltma)
        if curvature < self.CURVE_THRESHOLD:
            stop_dist *= self.CURVE_DIST_FACTOR
            slow_dist *= self.CURVE_DIST_FACTOR

        # ── Ego waypoint (lane verification için) ────────────────────────────
        ego_wp = None
        ego_transform = None
        if self._world_map is not None:
            try:
                ego_transform = vehicle.get_transform()
                ego_wp = self._world_map.get_waypoint(
                    vehicle.get_location(),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
            except Exception:
                pass

        # ── 1. YOLO tespiti ──────────────────────────────────────────────────
        closest_m      = 999.0
        closest_name   = ""
        closest_lat_m  = 0.0       # en yakın engelin yanal mesafesi (m, + = sağ)
        any_right_seen = False     # bu frame'de sağda ilgili engel var mı

        if self.yolo.ready and img_bgr is not None:
            yolo_result = self.yolo.detect(img_bgr)
            img_h, img_w = img_bgr.shape[:2]

            for det in yolo_result.detections:
                # Sadece ilgili sınıflar
                if det.class_id not in self.OBSTACLE_IDS:
                    continue

                # Perspektif-farkındalıklı ego-lane koridoru (ön-filtre)
                if not self._is_in_ego_lane(det.bbox, img_w, img_h):
                    continue

                # Minimum bbox alanı — duba, koni gibi küçük nesneleri ele
                x1, y1, x2, y2 = det.bbox
                bbox_area = (x2 - x1) * (y2 - y1)
                if bbox_area < self.MIN_BBOX_AREA:
                    continue

                # Person sınıfı için daha yüksek confidence eşiği
                if det.class_id == 0 and det.confidence < self.PERSON_CONF_THRESH:
                    continue

                # Depth kamerasından gerçek mesafe al
                if depth_meters is not None:
                    dist = self._depth_from_bbox(
                        depth_meters, det.bbox, img_h, img_w
                    )
                else:
                    dist = det.distance_m

                if dist <= 0:
                    continue

                # Yanal mesafe (m, + = sağ): kamera ekseninden uzaklık
                cx    = (x1 + x2) / 2.0
                fx    = img_w / (2.0 * math.tan(self.CAM_FOV_DEG * math.pi / 360.0))
                lat_m = (cx - img_w / 2.0) * dist / fx
                if lat_m > self.RIGHT_LATERAL_M:
                    any_right_seen = True
                    # Sağdaki engeli geçme modu aktifse, sağdaki engeli yoksay
                    if self._right_bypass:
                        continue

                if dist >= closest_m:
                    continue

                # ── Lane Verification (mesafe bazlı) ─────────────────────
                # Yakın (<6m): şerit fark etmez — güvenlik alanı
                # Uzak (>8m):  kesin şerit kontrolü yapılır
                # Orta (6-8m): geçiş bölgesi
                if (dist > self.LANE_CHECK_SKIP_DIST
                        and ego_wp is not None
                        and ego_transform is not None
                        and depth_meters is not None):

                    obs_world = self._pixel_to_world(
                        det.bbox, depth_meters,
                        img_w, img_h, ego_transform
                    )

                    if obs_world is not None:
                        if not self._is_same_lane(obs_world, ego_wp):
                            # Mesafe 6-8m arası: soft geçiş
                            if dist < self.LANE_CHECK_MIN_DIST:
                                pass  # geçiş bölgesi — yine de kontrol et
                            else:
                                continue  # farklı şerit — yoksay
                # ─────────────────────────────────────────────────────────

                closest_m      = dist
                closest_name   = det.class_name
                closest_lat_m  = lat_m
        else:
            yolo_result = None

        # ── Karşıdan gelen araç filtresi (kapanma hızı) ─────────────────
        if closest_m < 900 and self._prev_closest_m < 900 and dt > 0:
            closing_speed = (self._prev_closest_m - closest_m) / dt
            if closing_speed > max(speed * self.ONCOMING_SPEED_FACTOR, 5.0):
                closest_m    = 999.0
                closest_name = ""
        self._prev_closest_m = closest_m

        # ── 2. Trafik ışığı kontrolü (CARLA API) ────────────────────────────
        traffic_light = self._check_traffic_light(vehicle)

        # ── Sağdaki engeli geçme (curbside / park aracı false-stop) ──────────
        if self._right_bypass:
            # Sağda ilgili engel kalmadıysa modu kapat (yeniden tetiklenebilir)
            if not any_right_seen:
                self._right_bypass = False
        else:
            # Engel yüzünden duruyoruz + engel sağda + yeterince beklendi → geç
            if (self._state == ObstacleState.STOPPED
                    and self._stopped_by_obstacle
                    and traffic_light != "RED"
                    and closest_lat_m > self.RIGHT_LATERAL_M
                    and self._obstacle_stopped_timer >= self.RIGHT_BYPASS_TIMEOUT):
                self._right_bypass   = True
                closest_m            = 999.0   # bu frame engeli yok say → RESUMING
                closest_name         = ""
                self._prev_closest_m = 999.0

        # ── 3. State machine güncelle ────────────────────────────────────────
        self._update_state(closest_m, traffic_light, dt,
                           stop_dist, slow_dist)

        # ── 4. Stuck detection (sadece engel-kaynaklı STOPPED) ───────────────
        stuck = False
        if self._state == ObstacleState.STOPPED:
            if self._stopped_by_obstacle:
                self._obstacle_stopped_timer += dt
                if self._obstacle_stopped_timer >= self.STUCK_TIMEOUT:
                    stuck = True
        else:
            self._obstacle_stopped_timer = 0.0

        # ── 5. Aksiyon hesapla ───────────────────────────────────────────────
        action = self._compute_action(closest_m, slow_dist)
        action.closest_m     = closest_m
        action.closest_name  = closest_name
        action.traffic_light = traffic_light
        action.state         = self._state
        action.stuck         = stuck
        action.right_bypass  = self._right_bypass

        # YOLO bounding box bilgisini de action'a ekle (görselleştirme için)
        action._yolo_result = yolo_result

        return action

    # ══════════════════════════════════════════════════════════════════════════
    #  LANE VERIFICATION — Pixel → Dünya → Şerit Sorgusu
    # ══════════════════════════════════════════════════════════════════════════

    def _pixel_to_world(self, bbox: tuple, depth_m: np.ndarray,
                        img_w: int, img_h: int,
                        ego_transform: carla.Transform) -> Optional[carla.Location]:
        """
        YOLO bbox alt-ortasını depth ile 3D dünya koordinatına çevir.

        Pipeline:
            pixel (u,v) + depth → kamera frame (X,Y,Z)
            → araç frame (+cam offset) → dünya frame (ego transform)

        Kamera konvansiyonu (CARLA/OpenCV):
            X = sağ, Y = aşağı, Z = ileri
        Araç konvansiyonu (Unreal/CARLA):
            X = ileri, Y = sağ, Z = yukarı
        """
        x1, y1, x2, y2 = bbox
        # Bbox alt-orta noktası (nesnenin yere temas noktası)
        u = (x1 + x2) / 2.0
        v = y2

        # Depth değeri al (o pikselden)
        py = int(np.clip(v, 0, img_h - 1))
        px = int(np.clip(u, 0, img_w - 1))

        # 3×3 bölgeden median al (tek piksel gürültülü olabilir)
        py_s = max(0, py - 1)
        py_e = min(img_h, py + 2)
        px_s = max(0, px - 1)
        px_e = min(img_w, px + 2)
        roi  = depth_m[py_s:py_e, px_s:px_e]
        valid = roi[(roi > 0.5) & (roi < 200.0)]
        if len(valid) == 0:
            return None
        depth = float(np.median(valid))

        if depth < 1.0 or depth > 150.0:
            return None

        # ── Pixel → Kamera frame ─────────────────────────────────────────
        # focal length'i bu frame'in boyutuna uyarla (init'te 640 varsaydık)
        fx = img_w / (2.0 * math.tan(self.CAM_FOV_DEG * math.pi / 360.0))
        fy = fx

        cx_cam = img_w / 2.0
        cy_cam = img_h / 2.0

        # Kamera frame: X=sağ, Y=aşağı, Z=ileri
        X_cam = (u - cx_cam) * depth / fx
        Y_cam = (v - cy_cam) * depth / fy
        Z_cam = depth

        # ── Kamera → Araç frame ──────────────────────────────────────────
        # Kamera pozisyonu: (cam_x, 0, cam_z) relative to vehicle, pitch=0
        # Kamera: (X=sağ, Y=aşağı, Z=ileri) → Araç: (X=ileri, Y=sağ, Z=yukarı)
        X_veh = Z_cam + self.CAM_X     # ileri
        Y_veh = X_cam                  # sağa
        Z_veh = -Y_cam + self.CAM_Z    # yukarı

        # ── Araç → Dünya frame ───────────────────────────────────────────
        yaw_rad = math.radians(ego_transform.rotation.yaw)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        ego_loc = ego_transform.location
        world_x = ego_loc.x + X_veh * cos_yaw - Y_veh * sin_yaw
        world_y = ego_loc.y + X_veh * sin_yaw + Y_veh * cos_yaw
        world_z = ego_loc.z + Z_veh

        return carla.Location(x=world_x, y=world_y, z=world_z)

    def _is_same_lane(self, obs_location: carla.Location,
                      ego_wp: carla.Waypoint) -> bool:
        """
        Engelin dünya koordinatından CARLA waypoint sorgusu yap,
        ego aracın şeridiyle aynı mı kontrol et.

        road_id + lane_id eşleşmesi yapılır.
        lane_id işareti: aynı yöndeki şeritler aynı işaretlidir.
        """
        try:
            obs_wp = self._world_map.get_waypoint(
                obs_location,
                project_to_road=True,
                lane_type=carla.LaneType.Any
            )
            if obs_wp is None:
                return True  # waypoint bulunamadı → güvenli tarafta kal

            # Aynı yol ve aynı şerit
            if (obs_wp.road_id == ego_wp.road_id
                    and obs_wp.lane_id == ego_wp.lane_id):
                return True

            # Aynı yol, farklı şerit — ama lane_id işareti aynıysa
            # aynı yönde yan şerit (yan şerite geçiyor olabilir)
            if obs_wp.road_id == ego_wp.road_id:
                # Aynı yön: lane_id işaretleri aynı
                same_direction = (obs_wp.lane_id * ego_wp.lane_id > 0)
                if not same_direction:
                    return False  # karşı yön → kesinlikle yoksay

                # Aynı yönde yan şerit — bu mesafede tehlikeli olabilir
                # (şerit değiştiren araç). True dönerek tepki verilmesini sağla.
                return True

            # Farklı yol — kavşakta olabilir, güvenli tarafta kal
            return True

        except Exception:
            return True  # hata → güvenli tarafta kal (tepki ver)

    # ══════════════════════════════════════════════════════════════════════════
    #  FİLTRELER
    # ══════════════════════════════════════════════════════════════════════════

    def _is_in_ego_lane(self, bbox: tuple, img_w: int, img_h: int) -> bool:
        """
        Perspektif-farkındalıklı koridor filtresi (ön-filtre).
        Lane verification'dan önce bariz dışarıdaki nesneleri eler.
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        bottom_y = y2

        y_ratio = float(np.clip(bottom_y / img_h, 0.0, 1.0))

        half_width = self.LANE_HALF_FAR - y_ratio * (self.LANE_HALF_FAR - self.LANE_HALF_NEAR)

        center = img_w / 2.0
        left_bound  = center - img_w * half_width
        right_bound = center + img_w * half_width

        return left_bound < cx < right_bound

    # ── Depth Kamerasından Mesafe ─────────────────────────────────────────────

    def _depth_from_bbox(self, depth_m: np.ndarray,
                         bbox: tuple, img_h: int, img_w: int) -> float:
        """
        YOLO bbox'ının alt-orta bölgesindeki depth piksellerinden mesafe al.
        """
        x1, y1, x2, y2 = bbox

        roi_y_start = y1 + int((y2 - y1) * 0.6)
        roi_y_end   = min(y2, img_h - 1)
        roi_x_start = x1 + int((x2 - x1) * 0.2)
        roi_x_end   = x2 - int((x2 - x1) * 0.2)

        roi_y_start = max(0, roi_y_start)
        roi_x_start = max(0, roi_x_start)
        roi_y_end   = min(img_h, roi_y_end)
        roi_x_end   = min(img_w, roi_x_end)

        if roi_y_end <= roi_y_start or roi_x_end <= roi_x_start:
            return -1.0

        roi = depth_m[roi_y_start:roi_y_end, roi_x_start:roi_x_end]

        valid = roi[(roi > 0.5) & (roi < 200.0)]
        if len(valid) < 3:
            return -1.0

        return float(np.median(valid))

    # ── Trafik Işığı ──────────────────────────────────────────────────────────

    @staticmethod
    def _check_traffic_light(vehicle) -> str:
        """CARLA API üzerinden trafik ışığı durumunu sorgula."""
        try:
            if vehicle.is_at_traffic_light():
                light = vehicle.get_traffic_light()
                if light is not None:
                    state = light.get_state()
                    if state == carla.TrafficLightState.Red:
                        return "RED"
                    elif state == carla.TrafficLightState.Yellow:
                        return "YELLOW"
                    elif state == carla.TrafficLightState.Green:
                        return "GREEN"
        except Exception:
            pass
        return "NONE"

    # ── State Machine ─────────────────────────────────────────────────────────

    def _update_state(self, closest_m: float, traffic_light: str,
                      dt: float, stop_dist: float, slow_dist: float) -> None:
        """
        Geçiş kuralları (hysteresis + dinamik mesafe eşikleri ile).
        """
        is_red    = traffic_light == "RED"
        is_yellow = traffic_light == "YELLOW"

        if self._state == ObstacleState.CRUISING:
            if closest_m < stop_dist or is_red:
                self._state = ObstacleState.STOPPED
                self._resume_timer = 0.0
                self._stopped_by_obstacle = (closest_m < stop_dist and not is_red)
            elif closest_m < slow_dist or is_yellow:
                self._state = ObstacleState.SLOWING

        elif self._state == ObstacleState.SLOWING:
            if closest_m < stop_dist or is_red:
                self._state = ObstacleState.STOPPED
                self._resume_timer = 0.0
                self._stopped_by_obstacle = (closest_m < stop_dist and not is_red)
            elif closest_m > self.CLEAR_DISTANCE and not is_yellow and not is_red:
                self._state = ObstacleState.CRUISING

        elif self._state == ObstacleState.STOPPED:
            if is_red:
                self._stopped_by_obstacle = False
            elif closest_m < stop_dist:
                self._stopped_by_obstacle = True

            if closest_m > self.RESUME_DISTANCE and not is_red:
                self._state = ObstacleState.RESUMING
                self._resume_timer = 0.0

        elif self._state == ObstacleState.RESUMING:
            self._resume_timer += dt
            if closest_m < stop_dist or is_red:
                self._state = ObstacleState.STOPPED
                self._resume_timer = 0.0
                self._stopped_by_obstacle = (closest_m < stop_dist and not is_red)
            elif self._resume_timer >= self.RESUME_DURATION:
                self._state = ObstacleState.CRUISING

    # ── Aksiyon Hesaplama ─────────────────────────────────────────────────────

    def _compute_action(self, closest_m: float,
                        slow_dist: float) -> ObstacleAction:
        """State'e göre throttle/brake override hesapla."""
        if self._state == ObstacleState.CRUISING:
            return ObstacleAction(throttle_mul=1.0, brake=0.0)

        elif self._state == ObstacleState.SLOWING:
            factor = np.clip(closest_m / slow_dist, 0.3, 1.0)
            brake_val = 0.05 + (1.0 - factor) * 0.3
            return ObstacleAction(throttle_mul=float(factor),
                                  brake=float(brake_val))

        elif self._state == ObstacleState.STOPPED:
            return ObstacleAction(throttle_mul=0.0, brake=1.0)

        elif self._state == ObstacleState.RESUMING:
            progress = np.clip(
                self._resume_timer / self.RESUME_DURATION, 0.0, 1.0
            )
            return ObstacleAction(
                throttle_mul=float(progress * 0.6),
                brake=0.0
            )

        return ObstacleAction()
