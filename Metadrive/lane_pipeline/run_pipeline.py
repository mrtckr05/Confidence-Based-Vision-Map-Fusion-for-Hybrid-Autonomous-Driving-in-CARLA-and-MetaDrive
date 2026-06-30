"""
Ana pipeline: MetaDrive'da otonom sürüş.

Akış:
    Kamera → UNet → Maske → Şerit eğrisi → CTE/Heading
                                              ↓
                                    Stanley + PID → CARLA komut
"""
import sys
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.policy.env_input_policy import EnvInputPolicy

from models.unet_smp import build_unet
from utils.lane_postprocess import compute_cte_and_heading, visualize_lanes
from utils.stanley import StanleyController, SpeedController, HybridLateralController
from utils.navigation import get_navigation_target


# ---- Ayarlar ----
CHECKPOINT = "checkpoints/unet_best.pth"
IMG_SIZE = (256, 256)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_SPEED = 8.0          # m/s (~29 km/h)
PIXEL_TO_METER = 0.05       # 1 piksel ≈ 5 cm (yaklaşık, lookahead'e göre)
SHOW_VIZ = True
MAX_STEPS = 5000


def preprocess(img_rgb):
    """Görüntüyü UNet girdisine hazırla"""
    if img_rgb.shape[:2] != IMG_SIZE:
        img_rgb = cv2.resize(img_rgb, IMG_SIZE)
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    x = x.transpose(2, 0, 1)
    return torch.from_numpy(x).float().unsqueeze(0).to(DEVICE)


def main():
    # ---- Model yükle ----
    print(f"Cihaz: {DEVICE}")
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    encoder_name = ckpt.get("encoder_name", "resnet34")
    # Inference'ta pretrained=False yeterli (zaten ağırlık yükleyeceğiz)
    model = build_unet(encoder_name=encoder_name, pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Model yüklendi: {CHECKPOINT} | Encoder: {encoder_name}")
    if "iou" in ckpt:
        print(f"Checkpoint val IoU: {ckpt['iou']:.4f}")

    # ---- Kontrolörler ----
    lateral = HybridLateralController(
        k_lane=0.4,
        k_nav=1.0,          # nav aktif (navigation.py düzeltildi)
        k_soft=2.5,
        max_steer=0.4,
        alpha_filter=0.4,
    )
    speed_ctrl = SpeedController(target_speed=TARGET_SPEED, kp=0.4, ki=0.02, kd=0.05)
    LOOKAHEAD_M = 8.0

    # ---- MetaDrive ----
    env = MetaDriveEnv(config={
        "use_render": SHOW_VIZ,
        "manual_control": False,
        "num_scenarios": 50,
        "start_seed": 1000,
        "traffic_density": 0.05,
        "map": 7,
        "image_observation": True,
        "sensors": {"rgb_camera": (RGBCamera, IMG_SIZE[0], IMG_SIZE[1])},
        "vehicle_config": {"image_source": "rgb_camera"},
        "agent_policy": EnvInputPolicy,  # env.step()'teki aksiyonu araca uygular
    })

    # ---- Metrikler ----
    total_cte = []
    lane_invasions = 0
    successful_steps = 0
    last_steer, last_throttle = 0.0, 0.3
    episode_step = 0          # bu episode'daki adım
    episode_count = 0
    episode_lengths = []
    termination_reasons = {"crash": 0, "out_of_road": 0, "arrive": 0,
                           "max_step": 0, "other": 0}

    obs, info = env.reset()
    lateral.reset()
    speed_ctrl.reset()

    for step in range(MAX_STEPS):
        episode_step += 1
        # Kamera
        img = obs["image"]
        if hasattr(img, "get"):       # CuPy
            img = img.get()
        elif hasattr(img, "cpu"):     # PyTorch tensor
            img = img.cpu().numpy()
        img = img[..., -1]
        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

        # UNet inference
        with torch.no_grad():
            x = preprocess(img)
            logits = model(x)
            mask = torch.sigmoid(logits)[0, 0].cpu().numpy()
            mask = (mask * 255).astype(np.uint8)

        # Şerit analizi
        cte_px, heading_err, conf = compute_cte_and_heading(mask)

        # Navigation hedefi (her zaman var, kavşakta da çalışır)
        nav = get_navigation_target(env, lookahead_m=LOOKAHEAD_M)
        nav_heading = nav["heading_err"] if nav["valid"] else 0.0

        # DEBUG: ilk 5 adımda nav durumunu göster
        if step < 5:
            print(f"[DEBUG step={step}] nav valid={nav['valid']} "
                  f"local_x={nav['local_x']:+.2f}m local_y={nav['local_y']:+.2f}m "
                  f"heading={np.degrees(nav_heading):+.1f}°")

        # Aracın hızı
        velocity = float(np.linalg.norm(env.agent.velocity))

        # Hibrit kontrol komutu
        cte_m = cte_px * PIXEL_TO_METER if cte_px is not None else None
        steer, w_lane, w_nav = lateral.compute_steer(
            lane_cte_m=cte_m,
            lane_heading=heading_err,
            nav_heading=nav_heading,
            lane_conf=conf,
            velocity_ms=velocity,
        )
        throttle = speed_ctrl.compute_throttle(velocity)

        if conf >= 0.5 and cte_px is not None:
            total_cte.append(abs(cte_m))
            successful_steps += 1

        last_steer, last_throttle = steer, throttle

        # MetaDrive aksiyonu: [direksiyon, gaz/fren]
        action = [steer, throttle]
        obs, reward, terminated, truncated, info = env.step(action)

        # Şerit ihlali sayacı
        if info.get("crash_vehicle") or info.get("out_of_road"):
            lane_invasions += 1

        # Görselleştirme
        if SHOW_VIZ and step % 2 == 0:
            viz = visualize_lanes(img, mask)
            txt1 = f"v={velocity:.1f} steer={steer:+.2f} CTE={cte_px or 0:.0f}px"
            txt2 = f"w_lane={w_lane:.2f} w_nav={w_nav:.2f} nav_h={np.degrees(nav_heading):+.0f}d"
            cv2.putText(viz, txt1, (5, 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1)
            cv2.putText(viz, txt2, (5, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 255), 1)
            mask_color = cv2.applyColorMap(mask, cv2.COLORMAP_HOT)
            combined = np.hstack([viz, mask_color])
            cv2.imshow("Lane Pipeline (Hybrid)", combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if terminated or truncated:
            # Bitiş sebebini tespit et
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
            termination_reasons[reason] += 1
            episode_lengths.append(episode_step)
            episode_count += 1
            print(f"  Episode {episode_count} bitti @ {episode_step} adım — {reason}")

            obs, info = env.reset()
            lateral.reset()
            speed_ctrl.reset()
            episode_step = 0

    # ---- Sonuç ----
    env.close()
    cv2.destroyAllWindows()

    print("\n" + "=" * 50)
    print("SONUÇ METRİKLERİ")
    print("=" * 50)
    print(f"Toplam adım           : {MAX_STEPS}")
    print(f"Toplam episode        : {episode_count}")
    if episode_lengths:
        print(f"Ort. episode uzunluğu : {np.mean(episode_lengths):.1f} adım")
        print(f"Max episode uzunluğu  : {np.max(episode_lengths)} adım")
    print(f"Başarılı tespit oranı : {successful_steps/MAX_STEPS*100:.1f}%")
    if total_cte:
        print(f"Ortalama |CTE|        : {np.mean(total_cte):.3f} m")
        print(f"Maks |CTE|            : {np.max(total_cte):.3f} m")
    print(f"\nBitiş sebepleri:")
    for k, v in termination_reasons.items():
        if v > 0:
            print(f"  {k:15s}: {v}")


if __name__ == "__main__":
    main()