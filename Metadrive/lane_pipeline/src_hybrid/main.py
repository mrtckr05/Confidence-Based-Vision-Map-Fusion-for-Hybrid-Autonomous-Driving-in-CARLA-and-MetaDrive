"""
Otonom Sürüş — Hibrit Yaklaşım (MetaDrive)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
graduation_proj/src_hybrid (CARLA) yaklaşımının MetaDrive'a taşınmış halidir.
Bitirme tezindeki yaklaşımın iki farklı simülatörde de çalıştığını göstermek
için aynı mimari korunarak yazılmıştır.

Mimari:
  1. MetaDrive navigation → ileri waypoint'ler (CTE_map + heading_map)
  2. UNet (smp ResNet34, lane_pipeline checkpoint) → CTE_vision + confidence
  3. PathFusion         → α-blending (confidence ağırlıklı)
  4. Stanley + PID      → direksiyon + gaz/fren
  5. YOLOv8 + Depth     → engel tespiti & mesafe
  6. ObstacleManager    → state machine (CRUISING/SLOWING/STOPPED/RESUMING)
  7. Traffic light tarama → CARLA `vehicle.get_traffic_light()` muadili

Aksiyon: MetaDrive [steer, throttle] bekler.
  steer  > 0 = SOL  (CARLA'da SAĞ idi → işaret tersine)
  throttle ∈ [-1, 1] (negatif = fren)
"""
import os
import sys
import time
import queue
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.settings           import *
from perception.segmentation    import build_unet
from perception.unet_worker     import UNetWorker
from perception.yolo_detector   import YoloDetector
from path_fusion                import PathFusion
from obstacle_manager           import ObstacleManager, ObstacleState
from planning.map_planner       import MapPlanner
from control.controller         import VehicleController
from utils.visualizer           import Visualizer
from utils.telemetry            import TelemetryLogger

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera   import RGBCamera
from metadrive.component.sensors.depth_camera import DepthCamera
from metadrive.policy.env_input_policy        import EnvInputPolicy


def _to_uint8_bgr(img) -> np.ndarray:
    """
    MetaDrive image observation (CuPy/Torch/NumPy, HWCN) → HWC uint8 **BGR**.

    NOT: MetaDrive perceive() (ve obs["image"]) zaten BGR döndürür
    (base_camera.get_image default mode="bgr"). Kanal çevirisi YOK.
    """
    if hasattr(img, "get"):
        img = img.get()
    elif hasattr(img, "cpu"):
        img = img.cpu().numpy()
    img = np.asarray(img)
    if img.ndim == 4:
        img = img[..., -1]
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        else:
            img = img.clip(0, 255).astype(np.uint8)
    return img


def _depth_to_meters(depth_img,
                     near: float = 1.0, far: float = 1000.0) -> np.ndarray:
    """
    MetaDrive DepthCamera çıktısı Panda3D z-buffer'ından gelir → non-linear,
    [0,1] arasında. Doğru metre çıkarmak için linearize edilmesi şart:

        z_eye = (far * near) / (far - d * (far - near))

    Panda3D PerspectiveLens default near=1.0, far=1000.0 — DepthCamera
    bunları override etmiyor.
    """
    if hasattr(depth_img, "get"):
        depth_img = depth_img.get()
    elif hasattr(depth_img, "cpu"):
        depth_img = depth_img.cpu().numpy()
    d = np.asarray(depth_img)
    if d.ndim == 4:
        d = d[..., -1]
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    d = d.astype(np.float32)
    if d.max() > 1.5:                 # uint8 olarak gelmiş
        d = d / 255.0
    d = np.clip(d, 0.0, 0.9999)       # tam 1.0 → bölme sıfır olur

    meters = (far * near) / (far - d * (far - near))
    return np.clip(meters, near, far)


# ── Trafik Işığı Sorgusu ─────────────────────────────────────────────────────
def _check_traffic_light(env, vehicle, lookahead_m: float = 25.0) -> str:
    """
    MetaDrive'da ego aracın önündeki en yakın trafik ışığının durumunu döner.
    PG haritalarda default olarak trafik ışığı yoktur; varsa
    engine.get_objects() içinde aranır.
    """
    try:
        from metadrive.constants import MetaDriveType
    except Exception:
        return "NONE"

    try:
        objects = env.engine.get_objects(
            lambda o: getattr(o, "metadrive_type", None) == MetaDriveType.TRAFFIC_LIGHT
            if hasattr(o, "metadrive_type") else False
        )
    except Exception:
        objects = {}

    if not objects:
        return "NONE"

    veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
    veh_yaw = float(vehicle.heading_theta)
    cos_h, sin_h = np.cos(-veh_yaw), np.sin(-veh_yaw)

    best_status = "NONE"
    best_dist   = lookahead_m + 1.0

    for obj in objects.values():
        try:
            p = np.asarray(obj.position, dtype=float)[:2]
        except Exception:
            continue
        dx, dy = p[0] - veh_pos[0], p[1] - veh_pos[1]
        # ego frame: ileri = x
        x_veh = dx * cos_h - dy * sin_h
        y_veh = dx * sin_h + dy * cos_h
        if x_veh < 1.0 or x_veh > lookahead_m:
            continue
        if abs(y_veh) > 5.0:        # ego şeritten uzak
            continue
        if x_veh < best_dist:
            status = getattr(obj, "status", None)
            if   status == MetaDriveType.LIGHT_RED    : best_status = "RED"
            elif status == MetaDriveType.LIGHT_YELLOW : best_status = "YELLOW"
            elif status == MetaDriveType.LIGHT_GREEN  : best_status = "GREEN"
            else: best_status = "NONE"
            best_dist = x_veh

    return best_status


def _nav_direction(vehicle) -> str:
    """Navigasyondan gelen kaba hedef yönü etiketi (HUD için)."""
    try:
        nav = vehicle.navigation
        ckpt = nav.checkpoints
        if not ckpt or len(ckpt) < 2:
            return "STRAIGHT"
        target = np.asarray(ckpt[1], dtype=float)[:2]
        veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
        veh_yaw = float(vehicle.heading_theta)
        dx = target[0] - veh_pos[0]
        dy = target[1] - veh_pos[1]
        local_y = -np.sin(veh_yaw) * dx + np.cos(veh_yaw) * dy
        if   local_y > 3.0 : return "LEFT"
        elif local_y < -3.0: return "RIGHT"
        return "STRAIGHT"
    except Exception:
        return "—"


# ═════════════════════════════════════════════════════════════════════════════
def main():
    # ── UNet worker ─────────────────────────────────────────────────────────
    print(f"UNet yukleniyor... ({DEVICE})  checkpoint: {MODEL_PATH}")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Checkpoint bulunamadi: {MODEL_PATH}\n"
            "Once lane_pipeline/train_unet.py ile model egitilmeli."
        )

    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    encoder_name = ckpt.get("encoder_name", ENCODER_NAME)
    model = build_unet(encoder_name=encoder_name, pretrained=False,
                       in_channels=3, classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Model yuklu — encoder={encoder_name}, "
          f"val_iou={ckpt.get('iou', 'n/a')}")

    unet_worker = UNetWorker(model, DEVICE,
                             img_w=IMG_WIDTH, img_h=IMG_HEIGHT,
                             smooth=0.40)
    unet_worker.start()
    print("UNet worker basladi.")

    # ── YOLO ────────────────────────────────────────────────────────────────
    # Birden fazla muhtemel konumu sırayla dene
    candidate_paths = [
        os.path.join(BASE_DIR, "yolov8n.pt"),                  # grad_project/yolov8n.pt
        os.path.join(BASE_DIR, "src_hybrid", "yolov8n.pt"),    # grad_project/src_hybrid/yolov8n.pt
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt"),
        os.path.join(os.path.dirname(BASE_DIR), "graduation_proj", "yolov8n.pt"),
        os.path.join(os.path.expanduser("~"), "OneDrive", "Masaüstü",
                     "graduation_proj", "yolov8n.pt"),
        "yolov8n.pt",                                          # CWD veya ultralytics auto-download
    ]
    yolo_path = None
    for p in candidate_paths:
        print(f"[YOLO-search] kontrol: {p}  →  {'BULUNDU' if os.path.isfile(p) else 'yok'}")
        if os.path.isfile(p):
            yolo_path = p
            break
    if yolo_path is None:
        print("[YOLO-search] Hicbir konumda bulunamadi. ultralytics indirmeyi deneyecek.")
        yolo_path = "yolov8n.pt"
    yolo = YoloDetector(model_path=yolo_path, conf_thresh=0.40)

    # ── PathFusion + Visualizer + Controller ───────────────────────────────
    fusion     = PathFusion()
    controller = VehicleController()
    viz        = Visualizer()

    # ── MetaDrive env ──────────────────────────────────────────────────────
    # use_render=False: MetaDrive'ın kendi Panda3D penceresi açılmıyor.
    # Onun yerine env.render(mode="topdown") ile kuşbakışı numpy array alıyoruz
    # ve OpenCV'de RGB | Mask | TopDown şeklinde tek pencerede birleştiriyoruz.
    env = MetaDriveEnv(config={
        "image_on_cuda"    : False,
        "use_render"       : False,
        "manual_control"   : False,
        "num_scenarios"    : NUM_SCENARIOS,
        "start_seed"       : START_SEED,
        "traffic_density"  : TRAFFIC_DENSITY,
        "traffic_mode"     : TRAFFIC_MODE,
        "accident_prob"    : ACCIDENT_PROB,
        "map"              : MAP_BLOCKS,
        "image_observation": True,
        "sensors": {
            "rgb_camera"  : (RGBCamera,   IMG_WIDTH,  IMG_HEIGHT),
            "depth_camera": (DepthCamera, IMG_WIDTH,  IMG_HEIGHT),
            # Chase kamera — onboard 3D görüntü için (sadece görselleştirme)
            "chase_camera": (RGBCamera,   CHASE_W,    CHASE_H),
        },
        "vehicle_config": {"image_source": "rgb_camera"},
        "agent_policy": EnvInputPolicy,
        # done politikası — kaza/yoldan çıkma reset
        "out_of_road_done"     : True,
        "crash_vehicle_done"   : True,
        "crash_object_done"    : True,
        "on_continuous_line_done": False,   # şerit çizgisi geçişine müsamaha
    })

    obstacle_mgr = ObstacleManager(yolo, env=env,
                                   cam_fov_deg=CAM_FOV_DEG,
                                   cam_x=CAM_POS[0], cam_z=CAM_POS[2])
    planner = MapPlanner(env, num_points=12, spacing_m=3.0)

    # Metrikler
    metrics = {
        "total_cte"          : [],
        "lane_invasions"     : 0,
        "successful_steps"   : 0,
        "episode_count"      : 0,
        "episode_lengths"    : [],
        "term"               : {"crash": 0, "out_of_road": 0,
                                "arrive": 0, "max_step": 0, "other": 0},
    }

    obs, info = env.reset()
    fusion.reset()
    controller.reset()
    episode_step    = 0
    prev_md_steer   = 0.0
    _prev_obs_state = ObstacleState.CRUISING

    # Telemetri logger (tez sonuçları için CSV)
    logger   = TelemetryLogger("telemetry_metadrive.csv")
    sim_time = 0.0

    print("Hibrit otonom surus basladi. Cikis: 'q' tusu.")

    try:
        for step in range(MAX_STEPS):
            episode_step += 1
            dt = TARGET_DT

            # ── RGB + Depth ────────────────────────────────────────────────
            # MetaDrive obs["image"] ZATEN BGR — cv2.imshow ve YOLO için
            # ekstra dönüşüm gerekmez. UNet için aynı BGR'i normalize edip
            # veriyoruz (lane_pipeline training de bu konvansiyonda yapıldı).
            img_bgr = _to_uint8_bgr(obs["image"])
            if img_bgr.shape[:2] != (IMG_HEIGHT, IMG_WIDTH):
                img_bgr = cv2.resize(img_bgr, (IMG_WIDTH, IMG_HEIGHT))

            # Depth doğrudan sensörden al (perceive)
            depth_meters = None
            try:
                dep_cam = env.engine.get_sensor("depth_camera")
                dep_raw = dep_cam.perceive(
                    to_float=True,
                    new_parent_node=env.agent.origin,
                    position=list(CAM_POS),
                    hpr=list(CAM_HPR),
                )
                depth_meters = _depth_to_meters(dep_raw)
                if depth_meters.shape != (IMG_HEIGHT, IMG_WIDTH):
                    depth_meters = cv2.resize(depth_meters,
                                              (IMG_WIDTH, IMG_HEIGHT))
            except Exception:
                pass

            # ── UNet (vision lane) ─────────────────────────────────────────
            # UNet RGB olarak eğitildiği için BGR'i RGB'ye çevirip veriyoruz
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            unet_worker.push_frame(img_rgb)
            unet_result = unet_worker.get_latest()

            # ── Map planner (CTE_map, heading_map, curvature) ─────────────
            vehicle = env.agent
            ahead_wps = planner.get_ahead_waypoints(vehicle)
            curvature = planner.curvature_radius(ahead_wps)
            map_cte, map_heading, _ = planner.compute_errors(
                vehicle, ahead_wps, curvature_radius=curvature
            )

            # ── Trafik ışığı ───────────────────────────────────────────────
            tl_status = _check_traffic_light(env, vehicle, lookahead_m=25.0)

            # ── Kavşak tespiti (PathFusion için) ───────────────────────────
            # MetaDrive'da kavşak = navigation referans şeridi değişiyor +
            # eğrilik küçük. Heuristic: curvature < 25 m → kavşak modu.
            is_intersection = (curvature < 25.0)

            speed = float(np.linalg.norm(vehicle.velocity))

            # ── ObstacleManager (YOLO + Depth + TL + State) ───────────────
            obs_action = obstacle_mgr.update(
                img_bgr, depth_meters, vehicle, dt,
                speed=speed, curvature=curvature, traffic_light=tl_status,
            )

            # ── PathFusion — UNet ↔ Map ───────────────────────────────────
            unet_cte_m   = None
            unet_heading = None
            vision_conf  = 0.0

            if unet_result is not None and unet_result.lane_pixels > 0:
                # CARLA worker mantığı: dinamik px→m dönüşümü
                #   px_per_meter = lane_width_px / lane_width_m
                # MetaDrive sağ-elli dünyada map CTE konvansiyonu (+CTE = target sol)
                # CARLA worker kamera ekseninde (+CTE = lane sağda) verir → işareti çevir.
                lw_px = max(unet_result.lane_width_px, 1)
                px_to_m = LANE_WIDTH_M / lw_px
                unet_cte_m   = float(np.clip(
                    -unet_result.cte_px * px_to_m, -1.8, 1.8
                ))
                unet_heading = map_heading        # CARLA worker'da da map heading kullanılır
                vision_conf  = unet_result.confidence

            fused = fusion.fuse(
                cte_vision        = unet_cte_m,
                heading_vision    = unet_heading,
                cte_map           = map_cte,
                heading_map       = map_heading,
                vision_confidence = vision_conf,
                is_intersection   = is_intersection,
            )

            # ── Kontrol ───────────────────────────────────────────────────
            steer, throttle, brake = controller.get_control(
                fused.cte, fused.heading_error, speed, curvature, dt
            )
            throttle *= obs_action.throttle_mul
            brake     = max(brake, obs_action.brake)

            # UNet off_road güvenlik
            if (unet_result is not None and unet_result.off_road
                    and unet_result.confidence > 0.5):
                throttle *= 0.7
                brake     = max(brake, 0.10)

            # Stanley çıktısı: +steer = SOL (CTE>0 = target sol → delta>0).
            # MetaDrive konvansiyonu da +steer = SOL → negation yok.
            #
            # ÖNEMLİ: CARLA controller'ın ±1.0 çıktısı CARLA'da ~31° tekerleğe
            # karşılık gelir (max_steer_rad=0.55). MetaDrive'da action[0]=1.0
            # direkt 60° tam kilit demek → aşırı agresif → salınım.
            # Lane_pipeline ±0.4 ile sınırlıyor; biz de aynı tavanı uyguluyoruz.
            MD_STEER_MAX   = 0.40
            MD_STEER_ALPHA = 0.40        # düşük geçiş filtresi (salınım azaltıcı)

            raw_steer = float(np.clip(steer * MD_STEER_MAX, -MD_STEER_MAX, MD_STEER_MAX))
            md_steer  = MD_STEER_ALPHA * raw_steer + (1.0 - MD_STEER_ALPHA) * prev_md_steer
            prev_md_steer = md_steer

            md_throttle = float(np.clip(throttle - brake, -1.0, 1.0))
            action = [float(md_steer), md_throttle]

            # ── Stuck re-route (MetaDrive'da yeni rota tetiklemek için
            # current_seed'i değiştirip reset etmek gerek; biz sadece
            # CARLA paritesi için bayrağı tutuyoruz, gerçek re-route opsiyonel)
            if obs_action.stuck:
                print("Engel yuzunden tıkandı — bu episode'da bıraktım.")
                obstacle_mgr._obstacle_stopped_timer = 0.0

            # ── Step ──────────────────────────────────────────────────────
            obs, reward, terminated, truncated, info = env.step(action)

            # ── Telemetri kaydı (her adım) ────────────────────────────────
            sim_time += dt
            _collision = int(bool(info.get("crash_vehicle")
                                  or info.get("crash_object")))
            logger.log(
                t             = sim_time,
                speed         = speed,
                cte_vision    = unet_cte_m,
                cte_fused     = fused.cte,
                alpha         = fused.alpha,
                source        = fused.source,
                obstacle_dist = obs_action.closest_m,
                state         = obs_action.state.value,
                collision     = _collision,
                traffic_light = obs_action.traffic_light,
                right_bypass  = int(obs_action.right_bypass),
                episode       = metrics["episode_count"] + 1,
                out_of_road   = int(bool(info.get("out_of_road"))),
                arrive        = int(bool(info.get("arrive_dest"))),
            )

            # Metrikler
            if vision_conf >= 0.5 and unet_result is not None:
                metrics["total_cte"].append(abs(fused.cte))
                metrics["successful_steps"] += 1
            if info.get("crash_vehicle") or info.get("out_of_road"):
                metrics["lane_invasions"] += 1

            # ── Görselleştirme ────────────────────────────────────────────
            # Ana panel: RGB + YOLO bbox + HUD
            # Yan panel: UNet lane mask (mask_viz)
            rgb_display  = img_bgr.copy()
            mask_display = (unet_result.mask_viz.copy()
                            if (unet_result is not None
                                and unet_result.mask_viz is not None)
                            else np.zeros_like(img_bgr))

            pixel_wps = planner.waypoints_to_image(
                ahead_wps, vehicle,
                img_w=IMG_WIDTH, img_h=IMG_HEIGHT,
                fov_deg=CAM_FOV_DEG, cam_x=CAM_POS[0], cam_z=CAM_POS[2],
                cam_pitch_deg=0.0,
            )

            # YOLO bbox — RGB üzerine, durum rengiyle
            _yolo_res = getattr(obs_action, "_yolo_result", None)
            yolo_count = 0
            relevant_count = 0
            if _yolo_res is not None:
                if obs_action.state == ObstacleState.STOPPED:
                    box_color = (0, 0, 220)        # KIRMIZI
                elif obs_action.state == ObstacleState.SLOWING:
                    box_color = (0, 165, 255)      # TURUNCU
                else:
                    box_color = (0, 220, 0)        # YEŞİL
                for det in _yolo_res.detections:
                    yolo_count += 1
                    is_relevant = det.class_id in obstacle_mgr.OBSTACLE_IDS
                    if is_relevant:
                        relevant_count += 1
                    color = box_color if is_relevant else (160, 160, 160)
                    thick = 2 if is_relevant else 1
                    x1, y1, x2, y2 = det.bbox
                    cv2.rectangle(rgb_display, (x1, y1), (x2, y2), color, thick)
                    label = f"{det.class_name} {det.distance_m:.0f}m"
                    (tw, th), _ = cv2.getTextSize(label,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                    cv2.rectangle(rgb_display,
                                  (x1, max(0, y1 - th - 4)),
                                  (x1 + tw + 4, y1),
                                  color, -1)
                    cv2.putText(rgb_display, label,
                                (x1 + 2, max(10, y1 - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (0, 0, 0), 1, cv2.LINE_AA)

            # ── Durum değişimi konsol log ────────────────────────────────
            if obs_action.state != _prev_obs_state:
                print(f"[OBS] {_prev_obs_state.value} → {obs_action.state.value}  "
                      f"yakın={obs_action.closest_m:.1f}m {obs_action.closest_name}  "
                      f"TL={obs_action.traffic_light}")
                _prev_obs_state = obs_action.state

            # Waypoint çizgisi: hem RGB hem mask üzerine
            for tgt in (rgb_display, mask_display):
                for pt in pixel_wps:
                    cv2.circle(tgt, pt, 3, (0, 255, 255), -1)
                if len(pixel_wps) > 1:
                    for i in range(len(pixel_wps) - 1):
                        cv2.line(tgt, pixel_wps[i], pixel_wps[i + 1],
                                 (0, 200, 255), 1)

            mode_str = ("JUNCTION(MAP)" if is_intersection
                        else f"LANE({fused.source})")
            rgb_display = viz.draw(rgb_display, [], {
                "nav_dir"     : _nav_direction(vehicle),
                "mode"        : mode_str,
                "cte"         : fused.cte,
                "heading"     : fused.heading_error,
                "steer"       : md_steer,
                "throttle"    : md_throttle if md_throttle > 0 else 0.0,
                "brake"       : -md_throttle if md_throttle < 0 else 0.0,
                "speed"       : speed,
                "target_speed": (controller.speed_curve
                                 if curvature < controller.curve_thresh
                                 else controller.speed_straight),
                "curvature"   : curvature,
                "obstacle"    : obs_action.state.value,
                "closest"     : f"{obs_action.closest_m:.0f}m {obs_action.closest_name}",
                "tlight"      : obs_action.traffic_light,
                "conf"        : vision_conf,
                "alpha"       : fused.alpha,
                "off_road"    : (unet_result.off_road if unet_result else False),
                "yolo"        : f"{relevant_count}/{yolo_count}"
                                if yolo else "off",
            })

            # YOLO yoksa kırmızı uyarı bandı
            if not yolo.ready:
                cv2.rectangle(rgb_display, (0, 0),
                              (IMG_WIDTH, 18), (0, 0, 180), -1)
                cv2.putText(rgb_display, "YOLO NOT LOADED",
                            (6, 13), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # ── Onboard chase 3D görüntü — chase_camera.perceive() ──────────
            # perceive() çıktısı ZATEN BGR → ekstra dönüşüm yok.
            try:
                chase_cam = env.engine.get_sensor("chase_camera")
                chase_raw = chase_cam.perceive(
                    to_float        = False,
                    new_parent_node = env.agent.origin,
                    position        = list(CHASE_CAM_POS),
                    hpr             = list(CHASE_CAM_HPR),
                )
                chase_bgr = _to_uint8_bgr(chase_raw)
                if chase_bgr.shape[:2] != (CHASE_H, CHASE_W):
                    chase_bgr = cv2.resize(chase_bgr, (CHASE_W, CHASE_H))
            except Exception as _ce:
                chase_bgr = np.zeros((CHASE_H, CHASE_W, 3), dtype=np.uint8)
                cv2.putText(chase_bgr, f"chase err: {type(_ce).__name__}",
                            (10, CHASE_H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (60, 60, 220), 2, cv2.LINE_AA)

            # ── Sağ paneller (RGB+YOLO ve Mask) display boyutuna resize ─────
            rgb_panel  = cv2.resize(rgb_display,
                                    (RIGHT_PANEL_W, RIGHT_PANEL_H))
            mask_panel = cv2.resize(mask_display,
                                    (RIGHT_PANEL_W, RIGHT_PANEL_H))

            # Panel başlık şeritleri
            def _label(panel, text):
                cv2.rectangle(panel, (0, 0), (panel.shape[1], 22),
                              (0, 0, 0), -1)
                cv2.putText(panel, text, (8, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1, cv2.LINE_AA)
            _label(chase_bgr,  "MetaDrive Onboard (chase)")
            _label(rgb_panel,  "RGB + YOLO")
            _label(mask_panel, "UNet Lane Mask")

            # Sağ kolonu dikey yığ → soldaki chase ile yan yana
            right_col = np.vstack([rgb_panel, mask_panel])
            combined  = np.hstack([chase_bgr, right_col])

            cv2.imshow("Hybrid Autonomous Driving (MetaDrive)", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            # ── Episode bitti mi? ────────────────────────────────────────
            if terminated or truncated:
                if info.get("crash_vehicle") or info.get("crash_object"):
                    reason = "crash"
                elif info.get("out_of_road"):
                    reason = "out_of_road"
                elif info.get("arrive_dest"):
                    reason = "arrive"
                elif info.get("max_step"):
                    reason = "max_step"
                else:
                    reason = "other"
                metrics["term"][reason] += 1
                metrics["episode_lengths"].append(episode_step)
                metrics["episode_count"] += 1
                print(f"  Episode {metrics['episode_count']} bitti "
                      f"@ {episode_step} adım — {reason}")
                obs, info = env.reset()
                fusion.reset()
                controller.reset()
                episode_step    = 0
                prev_md_steer   = 0.0
                _prev_obs_state = ObstacleState.CRUISING

    finally:
        print("Temizleniyor...")
        unet_worker.stop()

        try:
            logger.close()
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass
        cv2.destroyAllWindows()

        print("\n" + "=" * 50)
        print("SONUC METRIKLERI")
        print("=" * 50)
        print(f"Toplam adim           : {MAX_STEPS}")
        print(f"Toplam episode        : {metrics['episode_count']}")
        if metrics["episode_lengths"]:
            print(f"Ort. episode uzunlugu : "
                  f"{np.mean(metrics['episode_lengths']):.1f} adim")
            print(f"Max episode uzunlugu  : "
                  f"{np.max(metrics['episode_lengths'])} adim")
        succ_rate = metrics["successful_steps"] / max(MAX_STEPS, 1) * 100
        print(f"Basarili tespit orani : {succ_rate:.1f}%")
        if metrics["total_cte"]:
            print(f"Ortalama |CTE|        : {np.mean(metrics['total_cte']):.3f} m")
            print(f"Maks |CTE|            : {np.max(metrics['total_cte']):.3f} m")
        print("\nBitis sebepleri:")
        for k, v in metrics["term"].items():
            if v > 0:
                print(f"  {k:15s}: {v}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
