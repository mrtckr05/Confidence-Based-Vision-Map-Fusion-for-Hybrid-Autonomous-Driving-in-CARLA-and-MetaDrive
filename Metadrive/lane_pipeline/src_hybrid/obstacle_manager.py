"""
Obstacle Manager — State Machine + YOLO + Depth + Trafik Işığı + Lane Verification
──────────────────────────────────────────────────────────────────────────────────────
MetaDrive Hibrit Yaklaşım.

CARLA src_hybrid/obstacle_manager.py ile birebir aynı state machine ve mantık.
Lane Verification için CARLA `world_map.get_waypoint()` yerine MetaDrive
`road_network.get_lane_by_position()` türü sorgular kullanılır.

State'ler:
    CRUISING  → Engel yok
    SLOWING   → Engel 8–20m arası
    STOPPED   → Engel <8m veya kırmızı ışık
    RESUMING  → Engel uzaklaştı, kademeli hızlan (1.5s)

API:
    obstacle_mgr = ObstacleManager(yolo, env=env)
    action = obstacle_mgr.update(img_bgr, depth_meters, vehicle, dt,
                                 speed=v, curvature=R, traffic_light="RED")
"""
import math
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Optional


class ObstacleState(Enum):
    CRUISING = "CRUISING"
    SLOWING  = "SLOWING"
    STOPPED  = "STOPPED"
    RESUMING = "RESUMING"


@dataclass
class ObstacleAction:
    throttle_mul : float = 1.0
    brake        : float = 0.0
    state        : ObstacleState = ObstacleState.CRUISING
    closest_m    : float = 999.0
    closest_name : str   = ""
    traffic_light: str   = "NONE"
    stuck        : bool  = False
    right_bypass : bool  = False


class ObstacleManager:
    # ── Mesafe eşikleri ─────────────────────────────────────────────────────
    BASE_STOP_DISTANCE  = 8.0
    BASE_SLOW_DISTANCE  = 20.0
    SPEED_STOP_FACTOR   = 0.5
    SPEED_SLOW_FACTOR   = 0.3

    RESUME_DISTANCE  = 15.0
    CLEAR_DISTANCE   = 25.0

    RESUME_DURATION  = 1.5

    CURVE_DIST_FACTOR = 0.6
    CURVE_THRESHOLD   = 50.0

    # Ego-lane koridoru — MetaDrive 256×256 + 90° FOV için biraz daha geniş
    # (CARLA 640×384 + 110° FOV'da %15/%35 yeterliydi; dar görüntüde ego şerit
    # piksel olarak orantısal aynı genişlikte ama küçük dx/dy oynamasında bile
    # bbox merkezi koridor dışına düşebiliyordu).
    LANE_HALF_NEAR = 0.22
    LANE_HALF_FAR  = 0.45

    OBSTACLE_IDS = {0, 2, 3, 5, 7}       # person, car, motorcycle, bus, truck

    # 256×256 görüntüde 30m'deki bir araba ~25×20 px = 500 px².
    # Daha küçükse çoğunlukla yan-şerit / çok uzak / fps gürültüsü.
    MIN_BBOX_AREA      = 350
    PERSON_CONF_THRESH = 0.50

    ONCOMING_SPEED_FACTOR = 1.5

    # Lane Verification — mesafe bazlı güven katmanı
    LANE_CHECK_SKIP_DIST = 6.0
    LANE_CHECK_MIN_DIST  = 8.0

    # Kamera intrinsics — main.py'den override edilebilir
    CAM_FOV_DEG = 90.0
    CAM_X       = 0.0
    CAM_Z       = 1.5

    STUCK_TIMEOUT = 12.0

    # Sağdaki engeli geçme (curbside / park aracı false-stop çözümü)
    RIGHT_BYPASS_TIMEOUT = 3.0   # saniye — sağdaki engel yüzünden bu kadar durunca devam et
    RIGHT_LATERAL_M      = 1.2   # engelin yanal mesafesi (m, sağ +) bunu geçerse "sağdaki/yan engel"

    def __init__(self, yolo_detector, env=None,
                 cam_fov_deg: float = 90.0,
                 cam_x: float = 0.0, cam_z: float = 1.5):
        self.yolo  = yolo_detector
        self.env   = env
        self.CAM_FOV_DEG = cam_fov_deg
        self.CAM_X       = cam_x
        self.CAM_Z       = cam_z

        self._state = ObstacleState.CRUISING
        self._resume_timer = 0.0

        self._obstacle_stopped_timer = 0.0
        self._stopped_by_obstacle    = False

        self._prev_closest_m = 999.0

        # Sağdaki engeli geçme modu (curbside false-stop)
        self._right_bypass = False

        # YOLO frame skip optimizasyonu
        self._frame_count = 0
        self._yolo_skip_frames = 3
        self._last_yolo_result = None

    @property
    def state(self) -> ObstacleState:
        return self._state

    def update(self, img_bgr: np.ndarray,
               depth_meters: Optional[np.ndarray],
               vehicle,
               dt: float,
               speed: float = 0.0,
               curvature: float = 9999.0,
               traffic_light: str = "NONE") -> ObstacleAction:

        stop_dist = self.BASE_STOP_DISTANCE + speed * self.SPEED_STOP_FACTOR
        slow_dist = self.BASE_SLOW_DISTANCE + speed * self.SPEED_SLOW_FACTOR

        if curvature < self.CURVE_THRESHOLD:
            stop_dist *= self.CURVE_DIST_FACTOR
            slow_dist *= self.CURVE_DIST_FACTOR

        # Ego lane (MetaDrive)
        ego_lane = getattr(vehicle, "lane", None)

        # ── YOLO tespiti ─────────────────────────────────────────────────────
        closest_m      = 999.0
        closest_name   = ""
        closest_lat_m  = 0.0       # en yakın engelin yanal mesafesi (m, + = sağ)
        any_right_seen = False     # bu frame'de sağda ilgili engel var mı

        self._frame_count += 1
        run_yolo = (self._frame_count % self._yolo_skip_frames == 1)

        yolo_result = None
        if self.yolo.ready and img_bgr is not None:
            if run_yolo or self._last_yolo_result is None:
                self._last_yolo_result = self.yolo.detect(img_bgr)
            
            yolo_result = self._last_yolo_result
            
            if yolo_result is not None:
                img_h, img_w = img_bgr.shape[:2]

                for det in yolo_result.detections:
                    if det.class_id not in self.OBSTACLE_IDS:
                        continue
                    if not self._is_in_ego_lane(det.bbox, img_w, img_h):
                        continue

                    x1, y1, x2, y2 = det.bbox
                    if (x2 - x1) * (y2 - y1) < self.MIN_BBOX_AREA:
                        continue
                    if det.class_id == 0 and det.confidence < self.PERSON_CONF_THRESH:
                        continue

                    if depth_meters is not None:
                        dist = self._depth_from_bbox(depth_meters, det.bbox,
                                                     img_h, img_w)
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
                        if self._right_bypass:
                            continue

                    if dist >= closest_m:
                        continue

                    # ── Lane Verification ───────────────────────────────────────
                    if (dist > self.LANE_CHECK_SKIP_DIST
                            and ego_lane is not None
                            and depth_meters is not None):
                        obs_world = self._pixel_to_world(
                            det.bbox, depth_meters, img_w, img_h, vehicle
                        )
                        if obs_world is not None:
                            if not self._is_same_lane(obs_world, ego_lane):
                                if dist < self.LANE_CHECK_MIN_DIST:
                                    pass   # geçiş bölgesi
                                else:
                                    continue

                    closest_m      = dist
                    closest_name   = det.class_name
                    closest_lat_m  = lat_m

        # ── Karşıdan gelen araç filtresi (kapanma hızı) ─────────────────────
        if closest_m < 900 and self._prev_closest_m < 900 and dt > 0:
            closing_speed = (self._prev_closest_m - closest_m) / dt
            if closing_speed > max(speed * self.ONCOMING_SPEED_FACTOR, 5.0):
                closest_m    = 999.0
                closest_name = ""
        self._prev_closest_m = closest_m

        # ── Sağdaki engeli geçme (curbside / park aracı false-stop) ──────────
        if self._right_bypass:
            if not any_right_seen:
                self._right_bypass = False
        else:
            if (self._state == ObstacleState.STOPPED
                    and self._stopped_by_obstacle
                    and traffic_light != "RED"
                    and closest_lat_m > self.RIGHT_LATERAL_M
                    and self._obstacle_stopped_timer >= self.RIGHT_BYPASS_TIMEOUT):
                self._right_bypass   = True
                closest_m            = 999.0   # bu frame engeli yok say → RESUMING
                closest_name         = ""
                self._prev_closest_m = 999.0

        # ── State machine ───────────────────────────────────────────────────
        self._update_state(closest_m, traffic_light, dt, stop_dist, slow_dist)

        # ── Stuck detection ─────────────────────────────────────────────────
        stuck = False
        if self._state == ObstacleState.STOPPED:
            if self._stopped_by_obstacle:
                self._obstacle_stopped_timer += dt
                if self._obstacle_stopped_timer >= self.STUCK_TIMEOUT:
                    stuck = True
        else:
            self._obstacle_stopped_timer = 0.0

        action = self._compute_action(closest_m, slow_dist)
        action.closest_m     = closest_m
        action.closest_name  = closest_name
        action.traffic_light = traffic_light
        action.state         = self._state
        action.stuck         = stuck
        action.right_bypass  = self._right_bypass
        action._yolo_result  = yolo_result
        return action

    # ════════════════════════════════════════════════════════════════════════
    #  LANE VERIFICATION — Pixel → Dünya → Şerit Sorgusu
    # ════════════════════════════════════════════════════════════════════════

    def _pixel_to_world(self, bbox: tuple, depth_m: np.ndarray,
                        img_w: int, img_h: int, vehicle) -> Optional[np.ndarray]:
        """
        YOLO bbox alt-ortasını depth ile 3D dünya koordinatına çevir.
        Sadece XY (zemin) yeterli — lane sorgusu.
        """
        x1, y1, x2, y2 = bbox
        u = (x1 + x2) / 2.0
        v = float(y2)

        py = int(np.clip(v, 0, img_h - 1))
        px = int(np.clip(u, 0, img_w - 1))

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

        fx = img_w / (2.0 * math.tan(self.CAM_FOV_DEG * math.pi / 360.0))
        fy = fx
        cx_cam = img_w / 2.0
        cy_cam = img_h / 2.0

        # Pinhole: kamera frame X=sağ, Y=aşağı, Z=ileri
        X_cam = (u - cx_cam) * depth / fx
        Y_cam = (v - cy_cam) * depth / fy
        Z_cam = depth

        # Kamera → Araç frame (CARLA ile aynı konvansiyon)
        X_veh = Z_cam + self.CAM_X
        Y_veh = X_cam
        # Z_veh = -Y_cam + self.CAM_Z   # zeminde z genelde gereksiz

        # Araç → Dünya (MetaDrive)
        veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
        yaw     = float(vehicle.heading_theta)
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        world_x = veh_pos[0] + X_veh * cos_y - Y_veh * sin_y
        world_y = veh_pos[1] + X_veh * sin_y + Y_veh * cos_y
        return np.array([world_x, world_y], dtype=float)

    def _is_same_lane(self, obs_xy: np.ndarray, ego_lane) -> bool:
        """
        Engel dünya koordinatından MetaDrive lane sorgusu.
        ego_lane ile aynı road_network'teki lane mı?
        """
        if self.env is None:
            return True
        try:
            road_network = self.env.current_map.road_network
            obs_lane, _ = road_network.get_closest_lane_index(obs_xy)
            if obs_lane is None:
                return True
            # ego_lane.index ile karşılaştır
            ego_idx = getattr(ego_lane, "index", None)
            if ego_idx is None:
                return True
            if obs_lane == ego_idx:
                return True
            # Aynı road (ilk iki node), farklı şerit
            if (len(obs_lane) >= 3 and len(ego_idx) >= 3
                    and obs_lane[0] == ego_idx[0]
                    and obs_lane[1] == ego_idx[1]):
                # aynı yönde yan şerit — tepki ver
                return True
            return False
        except Exception:
            return True   # hata → güvenli tarafta kal

    # ── Filtreler ────────────────────────────────────────────────────────────

    def _is_in_ego_lane(self, bbox: tuple, img_w: int, img_h: int) -> bool:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        bottom_y = y2
        y_ratio = float(np.clip(bottom_y / img_h, 0.0, 1.0))
        half_width = self.LANE_HALF_FAR - y_ratio * (self.LANE_HALF_FAR - self.LANE_HALF_NEAR)
        center = img_w / 2.0
        left_bound  = center - img_w * half_width
        right_bound = center + img_w * half_width
        return left_bound < cx < right_bound

    def _depth_from_bbox(self, depth_m: np.ndarray, bbox: tuple,
                         img_h: int, img_w: int) -> float:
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

    # ── State Machine ───────────────────────────────────────────────────────

    def _update_state(self, closest_m: float, traffic_light: str,
                      dt: float, stop_dist: float, slow_dist: float) -> None:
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

    def _compute_action(self, closest_m: float,
                        slow_dist: float) -> ObstacleAction:
        if self._state == ObstacleState.CRUISING:
            return ObstacleAction(throttle_mul=1.0, brake=0.0)

        elif self._state == ObstacleState.SLOWING:
            factor    = float(np.clip(closest_m / slow_dist, 0.3, 1.0))
            brake_val = 0.05 + (1.0 - factor) * 0.3
            return ObstacleAction(throttle_mul=factor, brake=brake_val)

        elif self._state == ObstacleState.STOPPED:
            return ObstacleAction(throttle_mul=0.0, brake=1.0)

        elif self._state == ObstacleState.RESUMING:
            progress = float(np.clip(
                self._resume_timer / self.RESUME_DURATION, 0.0, 1.0
            ))
            return ObstacleAction(throttle_mul=progress * 0.6, brake=0.0)

        return ObstacleAction()
