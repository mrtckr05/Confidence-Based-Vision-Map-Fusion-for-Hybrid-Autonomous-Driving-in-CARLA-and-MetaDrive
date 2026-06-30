"""
Otonom Sürüş — Hibrit Yaklaşım
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Mimari:
  1. GRP           → rota (hangi yoldan, nereye)
  2. UNet (3-class) → şerit tespiti → CTE + confidence
  3. CARLA Map      → CTE (fallback + fusion kaynağı)
  4. PathFusion     → α-blending (UNet confidence → ağırlık)
  5. Stanley+PID    → direksiyon + gaz/fren
  6. YOLO           → engel/yaya → dur/yavaşla

Klasik Fusion'daki PathFusion mimarisi + UNet Primary'deki
derin öğrenme perception = en güçlü kombinasyon.

CARLA Senkron Mod: 30 FPS (fixed_delta_seconds=0.0333)
"""

import carla
import time
import cv2
import numpy as np
import torch
import queue
import sys
import os
import random

sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from configs.settings import *
from perception.segmentation    import UNetMultiClass
from perception.unet_worker     import UNetWorker, UNetResult
from perception.yolo_detector   import YoloDetector
from path_fusion                import PathFusion
from obstacle_manager           import ObstacleManager, ObstacleState

from planning.map_planner       import MapPlanner
from control.controller         import VehicleController
from utils.visualizer           import Visualizer
from utils.route_map_visualizer import RouteMapVisualizer
from utils.telemetry            import TelemetryLogger

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner        import RoadOption

# ── Senkron mod ayarları ──────────────────────────────────────────────────────
SYNC_FPS          = 30
FIXED_DELTA       = 1.0 / SYNC_FPS     # 0.0333 saniye

# ── Kavşak sonrası cooldown (PathFusion α=0 → α=normal geçiş) ────────────────
JUNCTION_COOLDOWN_FRAMES = int(SYNC_FPS * 1.5)   # ~1.5 saniye

# ── NPC ayarları ──────────────────────────────────────────────────────────────
NPC_VEHICLES    = 30      # spawn edilecek NPC araç sayısı
NPC_WALKERS     = 15      # spawn edilecek yaya sayısı


# ─────────────────────────────────────────────────────────────────────────────
def get_speed(vehicle: carla.Actor) -> float:
    v = vehicle.get_velocity()
    return float(np.sqrt(v.x**2 + v.y**2 + v.z**2))


def road_option_to_str(opt) -> str:
    return {
        RoadOption.LEFT    : "LEFT",
        RoadOption.RIGHT   : "RIGHT",
        RoadOption.STRAIGHT: "STRAIGHT",
    }.get(opt, "LANE_FOLLOW")


def pick_destination(spawn_points, start, min_dist=100.0):
    candidates = [sp for sp in spawn_points
                  if start.location.distance(sp.location) > min_dist]
    return random.choice(candidates) if candidates else None


def pick_active_option(route, lookahead=20, turn_distance_m=30.0):
    if not route:
        return None, "STOP"

    turn_opts = {RoadOption.LEFT, RoadOption.RIGHT, RoadOption.STRAIGHT}
    base_wp, base_opt = route[0]

    if base_opt in turn_opts:
        return base_opt, road_option_to_str(base_opt)

    for wp, opt in route[1:lookahead]:
        if opt in turn_opts:
            d = base_wp.transform.location.distance(wp.transform.location)
            if d <= turn_distance_m:
                return opt, road_option_to_str(opt)
            break

    return base_opt, road_option_to_str(base_opt)


def align_route_to_vehicle(route, vehicle_loc, search_window=80):
    if not route:
        return route, float('inf')

    window    = route[:max(1, min(search_window, len(route)))]
    best_idx  = 0
    best_dist = float('inf')

    for i, (wp, _) in enumerate(window):
        d = vehicle_loc.distance(wp.transform.location)
        if d < best_dist:
            best_dist = d
            best_idx  = i

    if best_idx > 0:
        del route[:best_idx]

    return route, float(best_dist)


def route_ahead_waypoints(route, num_points=12):
    if not route:
        return []
    return [wp for wp, _ in route[:max(2, num_points)]]


def update_spectator(spectator, vehicle, camera_mode=1):
    """
    Kamera modları:
      1 = Takip (arkadan 7m, 3m yukarı)
      2 = Kuş bakışı (20m yukarı, aşağı bakan)
      3 = Kaput (araç üstünden ileriye bakan)
    """
    ego_tf = vehicle.get_transform()
    fwd    = ego_tf.get_forward_vector()

    if camera_mode == 2:    # Kuş bakışı
        spec_loc = ego_tf.location + carla.Location(z=25.0)
        spec_rot = carla.Rotation(pitch=-90.0, yaw=ego_tf.rotation.yaw, roll=0.0)
    elif camera_mode == 3:  # Kaput (first-person)
        spec_loc = (ego_tf.location
                    + carla.Location(x=fwd.x * 2.0, y=fwd.y * 2.0, z=0.0)
                    + carla.Location(z=1.8))
        spec_rot = carla.Rotation(pitch=-5.0, yaw=ego_tf.rotation.yaw, roll=0.0)
    else:                   # Takip (varsayılan)
        spec_loc = (ego_tf.location
                    - carla.Location(x=fwd.x * 7.0, y=fwd.y * 7.0, z=0.0)
                    + carla.Location(z=3.0))
        spec_rot = carla.Rotation(pitch=-15.0, yaw=ego_tf.rotation.yaw, roll=0.0)

    spectator.set_transform(carla.Transform(spec_loc, spec_rot))


def unet_cte_to_meters(cte_px: float, lane_width_px: int,
                        lane_width_m: float = 3.7) -> float:
    """Piksel cinsinden CTE'yi metreye çevir."""
    px_per_meter = lane_width_px / lane_width_m
    if px_per_meter < 1.0:
        px_per_meter = 260.0 / lane_width_m
    return float(cte_px / px_per_meter)


def depth_raw_to_meters(depth_frame) -> np.ndarray:
    """
    CARLA depth kamerasının ham çıktısını metre cinsine çevirir.
    CARLA depth: RGB kanallarında kodlanmış, max 1000m.
    """
    raw = np.frombuffer(depth_frame.raw_data, dtype=np.uint8)
    raw = raw.reshape(IMG_HEIGHT, IMG_WIDTH, 4)
    # CARLA encoding: depth = (R + G*256 + B*256^2) / (256^3 - 1) * 1000
    r = raw[:, :, 2].astype(np.float32)
    g = raw[:, :, 1].astype(np.float32)
    b = raw[:, :, 0].astype(np.float32)
    depth_m = (r + g * 256.0 + b * 65536.0) / 16777215.0 * 1000.0
    return depth_m


def spawn_npc_vehicles(world, bp_lib, tm, count=30, ego_spawn=None):
    """
    NPC araçlar spawn et ve TrafficManager'a bağla.
    ego_spawn verilirse o nokta NPC için kullanılmaz.
    """
    vehicle_bps = bp_lib.filter('vehicle.*')
    # Bisiklet ve motorsiklet hariç (yavaş + küçük)
    vehicle_bps = [bp for bp in vehicle_bps
                   if int(bp.get_attribute('number_of_wheels')) >= 4]

    spawn_points = world.get_map().get_spawn_points()
    # Ego aracın spawn noktasını çıkar (10m yarıçap)
    if ego_spawn is not None:
        spawn_points = [sp for sp in spawn_points
                        if sp.location.distance(ego_spawn.location) > 10.0]
    random.shuffle(spawn_points)

    npc_list = []
    for i, sp in enumerate(spawn_points[:count]):
        bp = random.choice(vehicle_bps)
        # Renk varyasyonu
        if bp.has_attribute('color'):
            color = random.choice(bp.get_attribute('color').recommended_values)
            bp.set_attribute('color', color)
        try:
            npc = world.spawn_actor(bp, sp)
            npc.set_autopilot(True, tm.get_port())
            npc_list.append(npc)
        except Exception:
            pass

    print(f"🚙 {len(npc_list)} NPC araç spawn edildi.")
    return npc_list


def spawn_npc_walkers(world, bp_lib, count=15):
    """
    NPC yayalar spawn et ve AI controller bağla.
    """
    walker_bps = bp_lib.filter('walker.pedestrian.*')
    spawn_points_w = []

    for _ in range(count * 3):  # fazla dene, bazıları başarısız olabilir
        loc = world.get_random_location_from_navigation()
        if loc is not None:
            spawn_points_w.append(carla.Transform(loc))
        if len(spawn_points_w) >= count:
            break

    walkers = []
    controllers = []
    controller_bp = bp_lib.find('controller.ai.walker')

    for sp in spawn_points_w:
        bp = random.choice(walker_bps)
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
        try:
            walker = world.spawn_actor(bp, sp)
            ctrl   = world.spawn_actor(controller_bp, carla.Transform(), walker)
            walkers.append(walker)
            controllers.append(ctrl)
        except Exception:
            pass

    # Bir tick bekle ki controller'lar aktif olsun
    world.tick()

    for ctrl in controllers:
        try:
            ctrl.start()
            dest = world.get_random_location_from_navigation()
            if dest is not None:
                ctrl.go_to_location(dest)
            ctrl.set_max_speed(1.0 + random.random() * 1.5)  # 1.0-2.5 m/s
        except Exception:
            pass

    print(f"🚶 {len(walkers)} NPC yaya spawn edildi.")
    return walkers, controllers


# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── UNet worker ───────────────────────────────────────────────────────────
    print(f"🧠 UNet yükleniyor... ({DEVICE})  Sınıf: {NUM_CLASSES}")
    model = UNetMultiClass(n_channels=3, n_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    unet_worker = UNetWorker(model, DEVICE,
                             img_w=IMG_WIDTH, img_h=IMG_HEIGHT,
                             smooth=0.80)
    unet_worker.start()
    print("✅ UNet worker başlatıldı.")

    # ── YOLO + ObstacleManager ─────────────────────────────────────────────
    yolo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "yolov8n.pt")
    yolo = YoloDetector(model_path=yolo_path, conf_thresh=0.45)

    # ── PathFusion ────────────────────────────────────────────────────────────
    fusion = PathFusion()

    # ── Telemetri logger (tez sonuçları için CSV) ─────────────────────────────
    logger   = TelemetryLogger("telemetry_carla.csv")
    sim_time = 0.0

    # ── CARLA bağlantısı ──────────────────────────────────────────────────────
    client    = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world     = client.get_world()
    spectator = world.get_spectator()
    bp_lib    = world.get_blueprint_library()

    # ── ObstacleManager (world_map ile — lane verification) ───────────────
    obstacle_mgr = ObstacleManager(yolo, world_map=world.get_map())

    # ── Senkron mod ───────────────────────────────────────────────────────────
    original_settings = world.get_settings()
    sync_settings = world.get_settings()
    sync_settings.synchronous_mode   = True
    sync_settings.fixed_delta_seconds = FIXED_DELTA
    world.apply_settings(sync_settings)
    print(f"⏱️  Senkron mod aktif: {SYNC_FPS} FPS (dt={FIXED_DELTA:.4f}s)")

    actor_list     = []
    prev_command   = None
    junction_timer = 0       # kavşak cooldown sayacı

    controller = VehicleController()
    planner    = None
    viz        = Visualizer()
    route_viz  = RouteMapVisualizer()

    q_rgb   = queue.Queue()
    q_depth = queue.Queue()
    q_chase = queue.Queue()

    try:
        # ── Araç ──────────────────────────────────────────────────────────────
        spawn_points = world.get_map().get_spawn_points()
        if len(spawn_points) < 2:
            raise RuntimeError("Yeterli spawn point yok.")

        start_transform = random.choice(spawn_points)
        vehicle = world.spawn_actor(
            bp_lib.filter('model3')[0], start_transform
        )
        actor_list.append(vehicle)
        print(f"🚗 Araç spawn edildi: {start_transform.location}")

        # ── MapPlanner + Global rota (ÖNCE NPC'den) ─────────────────────────
        planner = MapPlanner(world, num_points=12, spacing_m=3.0)

        print("🗺️  Rota hesaplanıyor...")
        grp         = GlobalRoutePlanner(world.get_map(), sampling_resolution=2.0)
        destination = pick_destination(spawn_points, start_transform, min_dist=100.0)
        if destination is None:
            raise RuntimeError("Varış noktası seçilemedi.")

        route = grp.trace_route(start_transform.location, destination.location)
        if not route:
            raise RuntimeError("Rota üretilemedi.")

        route_static  = list(route)
        route_viz.build(route_static, start_transform.location, destination.location)
        goal_location = destination.location
        print(f"✅ {len(route)} adımlık rota hazır.")

        # ── NPC trafik (rota hesaplandıktan SONRA) ────────────────────────
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)
        tm.global_percentage_speed_difference(10.0)

        npc_vehicles = spawn_npc_vehicles(
            world, bp_lib, tm, NPC_VEHICLES, ego_spawn=start_transform
        )
        npc_walkers, npc_controllers = spawn_npc_walkers(
            world, bp_lib, NPC_WALKERS
        )
        actor_list.extend(npc_vehicles)

        # ── Kameralar (RGB + Depth, aynı pozisyon) ─────────────────────────
        CAM_TRANSFORM = carla.Transform(
            carla.Location(x=2.5, z=0.7),
            carla.Rotation(pitch=0.0)
        )

        # RGB kamera (UNet + görselleştirme)
        rgb_bp = bp_lib.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', str(IMG_WIDTH))
        rgb_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
        rgb_bp.set_attribute('fov', '110')
        rgb_cam = world.spawn_actor(rgb_bp, CAM_TRANSFORM, attach_to=vehicle)
        actor_list.append(rgb_cam)
        rgb_cam.listen(q_rgb.put)

        # Depth kamera (engel mesafesi için — LiDAR simülasyonu)
        depth_bp = bp_lib.find('sensor.camera.depth')
        depth_bp.set_attribute('image_size_x', str(IMG_WIDTH))
        depth_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
        depth_bp.set_attribute('fov', '110')
        depth_cam = world.spawn_actor(depth_bp, CAM_TRANSFORM, attach_to=vehicle)
        actor_list.append(depth_cam)
        depth_cam.listen(q_depth.put)

        # ── Chase kamera (tek-pencere görselleştirme için, MetaDrive paritesi) ─
        chase_bp = bp_lib.find('sensor.camera.rgb')
        chase_bp.set_attribute('image_size_x', '1024')
        chase_bp.set_attribute('image_size_y', '768')
        chase_bp.set_attribute('fov', '90')
        chase_cam = world.spawn_actor(
            chase_bp,
            carla.Transform(carla.Location(x=-7.0, z=3.0),
                            carla.Rotation(pitch=-15.0)),
            attach_to=vehicle)
        actor_list.append(chase_cam)
        chase_cam.listen(q_chase.put)

        # ── Çarpışma sensörü (tez metriği: collision rate) ──────────────────
        collision_flag = {"hit": False}
        col_bp     = bp_lib.find('sensor.other.collision')
        col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=vehicle)
        actor_list.append(col_sensor)
        col_sensor.listen(lambda e: collision_flag.__setitem__("hit", True))

        # ── Sensör ısınma (senkron modda ilk kareler siyah gelebilir) ─────────
        for _ in range(10):
            world.tick()
            try:
                q_rgb.get(timeout=0.5)
            except queue.Empty:
                pass
            try:
                q_depth.get(timeout=0.5)
            except queue.Empty:
                pass

        print("🤖 Otonom sürüş başlatıldı. Çıkmak için 'q'.")
        print("🎥 Kamera: [7] Takip  [8] Kuş bakışı  [9] Kaput  [0] Serbest")

        current_command = "LANE_FOLLOW"
        current_option  = None
        camera_mode     = 1       # 1=takip, 2=kuşbakışı, 3=kaput, 4=serbest

        # ══════════════════════════════════════════════════════════════════════
        #  ANA SÜRÜŞ DÖNGÜSÜ
        # ══════════════════════════════════════════════════════════════════════
        while True:
            # ── Senkron tick ──────────────────────────────────────────────────
            world.tick()
            dt = FIXED_DELTA     # senkron modda dt sabittir

            # ── Spectator (kamera moduna göre) ──────────────────────────────
            if camera_mode != 4:   # 4=serbest → güncelleme
                update_spectator(spectator, vehicle, camera_mode)

            # ── Hedefe varış kontrolü ─────────────────────────────────────────
            veh_loc = vehicle.get_location()
            if veh_loc.distance(goal_location) < 5.0:
                print("🏁 Hedefe ulaşıldı!")
                vehicle.apply_control(carla.VehicleControl(
                    throttle=0.0, brake=1.0))
                break

            # ── GPS rota takibi ───────────────────────────────────────────────
            if route:
                route, near_dist = align_route_to_vehicle(route, veh_loc)

                if near_dist > 20.0:
                    new_route = grp.trace_route(veh_loc, goal_location)
                    if new_route:
                        route = new_route

                current_option, current_command = pick_active_option(route)
            else:
                current_command = "STOP"
                current_option  = None

            if current_command != prev_command:
                controller.reset()
                prev_command = current_command

            # ── Kavşak tespiti + cooldown ─────────────────────────────────────
            is_turn = current_command in ("LEFT", "RIGHT", "STRAIGHT")
            if is_turn:
                junction_timer = JUNCTION_COOLDOWN_FRAMES

            is_intersection = junction_timer > 0
            if junction_timer > 0:
                junction_timer -= 1

            # ── MAP: waypoint + eğrilik + CTE ─────────────────────────────────
            ahead_wps = route_ahead_waypoints(route, num_points=planner.num_points)
            if len(ahead_wps) < 2:
                ahead_wps = planner.get_ahead_waypoints(
                    vehicle, route_option=current_option
                )

            curvature = planner.curvature_radius(ahead_wps)
            map_cte, map_heading, _ = planner.compute_errors(
                vehicle, ahead_wps, curvature_radius=curvature
            )

            # ── RGB kare al ───────────────────────────────────────────────────
            rgb_frame = None
            try:
                rgb_frame = q_rgb.get(timeout=0.1)
                while not q_rgb.empty():
                    rgb_frame = q_rgb.get_nowait()
            except queue.Empty:
                pass

            # ── Depth kare al ─────────────────────────────────────────────────
            depth_frame = None
            try:
                depth_frame = q_depth.get(timeout=0.1)
                while not q_depth.empty():
                    depth_frame = q_depth.get_nowait()
            except queue.Empty:
                pass

            depth_meters = None
            if depth_frame is not None:
                depth_meters = depth_raw_to_meters(depth_frame)

            # ── UNet worker'a kare gönder ─────────────────────────────────────
            img_arr = None
            if rgb_frame is not None:
                img_arr = np.frombuffer(rgb_frame.raw_data, dtype=np.uint8)
                img_arr = np.reshape(img_arr, (IMG_HEIGHT, IMG_WIDTH, 4))
                unet_worker.push_frame(img_arr)

            unet_result = unet_worker.get_latest()

            # ── ObstacleManager (YOLO + Depth + Trafik Işığı + State) ─────────
            speed   = get_speed(vehicle)
            img_bgr = img_arr[:, :, :3] if img_arr is not None else None
            obs_action = obstacle_mgr.update(
                img_bgr, depth_meters, vehicle, dt,
                speed=speed, curvature=curvature
            )

            # Stuck re-route: engel yüzünden tıkanırsa alternatif rota
            if obs_action.stuck:
                print("⚠️  Engel yüzünden tıkandı — yeni rota hesaplanıyor...")
                new_route = grp.trace_route(vehicle.get_location(), goal_location)
                if new_route:
                    route = new_route
                    route_static = list(route)
                    route_viz.build(route_static,
                                    vehicle.get_location(), goal_location)
                obstacle_mgr._obstacle_stopped_timer = 0.0

            # ══════════════════════════════════════════════════════════════════
            #  PathFusion — UNet CTE + Map CTE → Fused CTE
            # ══════════════════════════════════════════════════════════════════
            unet_cte_m    = None
            unet_heading  = None
            vision_conf   = 0.0

            if unet_result is not None and unet_result.lane_pixels > 0:
                # Piksel CTE'yi metreye çevir
                unet_cte_m = unet_cte_to_meters(
                    unet_result.cte_px,
                    unet_result.lane_width_px
                )
                unet_cte_m = float(np.clip(unet_cte_m, -1.8, 1.8))

                # UNet heading bilgisi yok → harita heading kullan
                unet_heading = map_heading
                vision_conf  = unet_result.confidence

            fused = fusion.fuse(
                cte_vision        = unet_cte_m,
                heading_vision    = unet_heading,
                cte_map           = map_cte,
                heading_map       = map_heading,
                vision_confidence = vision_conf,
                is_intersection   = is_intersection,
            )

            # ── Kontrol ───────────────────────────────────────────────────────

            if current_command == "STOP":
                steer, throttle, brake = 0.0, 0.0, 1.0
            else:
                steer, throttle, brake = controller.get_control(
                    fused.cte, fused.heading_error, speed, curvature, dt
                )

                # ObstacleManager state machine override
                throttle *= obs_action.throttle_mul
                brake     = max(brake, obs_action.brake)

                # UNet off_road güvenlik — sadece confidence yüksekse güven
                if (unet_result and unet_result.off_road
                        and unet_result.confidence > 0.5):
                    throttle *= 0.7
                    brake     = max(brake, 0.10)

            vehicle.apply_control(carla.VehicleControl(
                throttle = float(throttle),
                steer    = float(steer),
                brake    = float(brake),
            ))

            # ── Telemetri kaydı (her frame) ───────────────────────────────────
            sim_time += dt
            hit_this_frame = int(collision_flag["hit"])
            collision_flag["hit"] = False
            logger.log(
                t             = sim_time,
                speed         = speed,
                cte_vision    = unet_cte_m,
                cte_fused     = fused.cte,
                alpha         = fused.alpha,
                source        = fused.source,
                obstacle_dist = obs_action.closest_m,
                state         = obs_action.state.value,
                collision     = hit_this_frame,
                traffic_light = obs_action.traffic_light,
                right_bypass  = int(obs_action.right_bypass),
            )

            # ── Konsol çıktı ──────────────────────────────────────────────────
            obs_str = obs_action.state.value
            tl_str  = obs_action.traffic_light
            print(f"[{fused.source:6}] "
                  f"CTE:{fused.cte:+.2f}m  "
                  f"α:{fused.alpha:.2f}  "
                  f"Steer:{steer:+.3f}  "
                  f"Spd:{speed:.1f}  "
                  f"Obs:{obs_str:8}  "
                  f"Near:{obs_action.closest_m:.0f}m({obs_action.closest_name})  "
                  f"TL:{tl_str:6}  "
                  f"Conf:{vision_conf:.2f}")

            # ── Görselleştirme ────────────────────────────────────────────────
            if unet_result is not None and unet_result.mask_viz is not None:
                display_frame = unet_result.mask_viz.copy()
            elif img_arr is not None:
                display_frame = img_arr[:, :, :3].copy()
            else:
                display_frame = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), np.uint8)

            # Waypoint çizgisi
            pixel_wps = planner.waypoints_to_image(
                ahead_wps, vehicle,
                img_w=IMG_WIDTH, img_h=IMG_HEIGHT,
                fov_deg=110.0, cam_x=2.5, cam_z=0.7, cam_pitch_deg=0.0
            )
            for pt in pixel_wps:
                cv2.circle(display_frame, pt, 4, (0, 255, 255), -1)
            if len(pixel_wps) > 1:
                for i in range(len(pixel_wps) - 1):
                    cv2.line(display_frame, pixel_wps[i], pixel_wps[i+1],
                             (0, 200, 255), 1)

            # YOLO bounding box'ları (ObstacleManager'dan)
            _yolo_res = getattr(obs_action, '_yolo_result', None)
            if _yolo_res:
                # Renk: state'e göre
                if obs_action.state == ObstacleState.STOPPED:
                    box_color = (0, 0, 220)     # kırmızı
                elif obs_action.state == ObstacleState.SLOWING:
                    box_color = (0, 165, 255)   # turuncu
                else:
                    box_color = (0, 220, 0)     # yeşil

                for det in _yolo_res.detections:
                    x1, y1, x2, y2 = det.bbox
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2),
                                  box_color, 2)
                    cv2.putText(display_frame,
                                f"{det.class_name} {det.distance_m:.0f}m",
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                box_color, 1)

            # Bilgi paneli
            mode_str = ("JUNCTION(MAP)" if is_intersection
                        else f"LANE({fused.source})")

            display = viz.draw(display_frame, [], {
                "command"     : current_command,
                "mode"        : mode_str,
                "cte"         : fused.cte,
                "heading"     : fused.heading_error,
                "steer"       : steer,
                "throttle"    : throttle,
                "brake"       : brake,
                "speed"       : speed,
                "target_speed": (controller.speed_curve
                                 if curvature < controller.curve_thresh
                                 else controller.speed_straight),
                "curvature"   : curvature,
                "off_road"    : unet_result.off_road if unet_result else False,
                "obstacle"    : obs_action.state.value,
                "closest"     : f"{obs_action.closest_m:.0f}m {obs_action.closest_name}",
                "tlight"      : obs_action.traffic_light,
            })

            # ── Chase kamera karesi (CARLA RGB sensöründen) ───────────────────
            chase_frame = None
            try:
                chase_frame = q_chase.get(timeout=0.02)
                while not q_chase.empty():
                    chase_frame = q_chase.get_nowait()
            except queue.Empty:
                pass
            if chase_frame is not None:
                chase_arr = np.frombuffer(chase_frame.raw_data, dtype=np.uint8)
                chase_arr = chase_arr.reshape(768, 1024, 4)[:, :, :3].copy()
            else:
                chase_arr = np.zeros((768, 1024, 3), np.uint8)

            # ── Tek pencerede birleştir: chase | (UNet mask+HUD / route) ──────
            chase_panel = cv2.resize(chase_arr, (1024, 768))
            disp_panel  = cv2.resize(display, (480, 288))
            route_panel = cv2.resize(
                route_viz.render(vehicle.get_location()), (480, 480))
            for _p, _t in ((chase_panel, "CARLA chase view"),
                           (disp_panel,  "UNet mask + HUD"),
                           (route_panel, "Route map")):
                cv2.rectangle(_p, (0, 0), (_p.shape[1], 20), (0, 0, 0), -1)
                cv2.putText(_p, _t, (6, 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
            combined = np.hstack([chase_panel,
                                  np.vstack([disp_panel, route_panel])])
            cv2.imshow("Autonomous Driving - Hybrid", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('7'):
                camera_mode = 1
                print("🎥 Kamera: Takip")
            elif key == ord('8'):
                camera_mode = 2
                print("🎥 Kamera: Kuş bakışı")
            elif key == ord('9'):
                camera_mode = 3
                print("🎥 Kamera: Kaput")
            elif key == ord('0'):
                camera_mode = 4
                print("🎥 Kamera: Serbest (CARLA mouse ile kontrol)")

    finally:
        print("🧹 Temizleniyor...")
        unet_worker.stop()

        # Telemetri CSV'sini kapat (zaman damgalı dosya adıyla kaydedilir)
        try:
            logger.close()
        except Exception:
            pass

        # Senkron modu geri al
        try:
            world.apply_settings(original_settings)
            print("⏱️  Senkron mod kapatıldı.")
        except Exception:
            pass

        # Yaya controller'larını durdur
        try:
            for ctrl in npc_controllers:
                try:
                    ctrl.stop()
                except Exception:
                    pass
        except NameError:
            pass

        # Tüm aktörleri temizle
        try:
            all_to_destroy = list(actor_list)
            # Yaya controller + walker
            try:
                all_to_destroy.extend(npc_controllers)
                all_to_destroy.extend(npc_walkers)
            except NameError:
                pass

            for a in all_to_destroy:
                try:
                    if a.is_alive:
                        a.destroy()
                except Exception:
                    pass
        except Exception:
            pass

        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
