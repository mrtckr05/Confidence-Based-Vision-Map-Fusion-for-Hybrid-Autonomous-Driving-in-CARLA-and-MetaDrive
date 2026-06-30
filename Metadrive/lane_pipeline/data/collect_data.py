"""
MetaDrive'dan RGB + 3-sınıflı semantik maske toplar.

YAKLAŞIM: MetaDrive'ın hazır SemanticCamera'sını kullanıyoruz.
Şerit çizgileri ve yol yüzeyi simülatörde zaten ayrı semantik sınıflar
olarak etiketli — bu sayede 3-class maske (bg=0, road=1, lane=2)
piksel-mükemmel olur. CARLA src_hybrid ile aynı mimari.

İki kamera aynı anda çalışır:
- rgb_camera      → UNet'in girdisi
- semantic_camera → 3-sınıflı maske (otomatik etiket)
"""
import os
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.policy.idm_policy import IDMPolicy

try:
    from metadrive.constants import Semantics
    LANE_COLOR = np.array(Semantics.LANE_LINE.color, dtype=np.uint8)  # (255,255,255)
    ROAD_COLOR = np.array(Semantics.ROAD.color, dtype=np.uint8)      # (128,64,128)
except Exception:
    # Eski sürüm fallback
    LANE_COLOR = np.array([255, 255, 255], dtype=np.uint8)
    ROAD_COLOR = np.array([128, 64, 128], dtype=np.uint8)


# ---- Ayarlar ----
OUTPUT_DIR = Path("dataset")
NUM_FRAMES = 5000
IMG_SIZE = (256, 256)
SAVE_EVERY = 3


def extract_3class_mask(semantic_img, tol=30):
    """Semantik görüntüden 3-sınıflı maske üretir.
       0 = background, 1 = road, 2 = lane line
    """
    mask = np.zeros(semantic_img.shape[:2], dtype=np.uint8)
    # Road pikselleri (class 1)
    road_diff = np.abs(semantic_img.astype(int) - ROAD_COLOR.astype(int)).sum(axis=-1)
    mask[road_diff < tol] = 1
    # Lane line pikselleri (class 2) — road'un üzerine yazar (öncelikli)
    lane_diff = np.abs(semantic_img.astype(int) - LANE_COLOR.astype(int)).sum(axis=-1)
    mask[lane_diff < tol] = 2
    return mask  # H×W, değerler {0, 1, 2}


def to_numpy_uint8(img):
    """CuPy / Torch / Numpy → numpy uint8."""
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


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "images").mkdir(exist_ok=True)
    (OUTPUT_DIR / "masks").mkdir(exist_ok=True)
    (OUTPUT_DIR / "debug").mkdir(exist_ok=True)

    env = MetaDriveEnv(config={
        "use_render": False,
        "num_scenarios": 100,
        "start_seed": 0,
        "traffic_density": 0.05,
        "map": 7,
        "image_observation": True,
        "sensors": {
            "rgb_camera":      (RGBCamera,      IMG_SIZE[0], IMG_SIZE[1]),
            "semantic_camera": (SemanticCamera, IMG_SIZE[0], IMG_SIZE[1]),
        },
        "vehicle_config": {"image_source": "rgb_camera"},
        "agent_policy": IDMPolicy,
    })

    saved = 0
    pbar = tqdm(total=NUM_FRAMES, desc="Veri toplanıyor")

    while saved < NUM_FRAMES:
        obs, _ = env.reset()
        step = 0
        done = False

        while not done and saved < NUM_FRAMES:
            obs, reward, terminated, truncated, info = env.step([0.0, 0.0])
            done = terminated or truncated
            step += 1

            if step % SAVE_EVERY != 0:
                continue

            # RGB - obs üzerinden
            rgb = to_numpy_uint8(obs["image"])

            # Semantik - kameradan doğrudan al (RGB ile aynı pozdan)
            try:
                sem_cam = env.engine.get_sensor("semantic_camera")
                sem = sem_cam.perceive(
                    to_float=False,
                    new_parent_node=env.agent.origin,
                    position=[0.0, 0.8, 1.5],
                    hpr=[0, 0, 0],
                )
                sem = to_numpy_uint8(sem)
            except Exception as e:
                if saved == 0:
                    print(f"\nUYARI: semantic_camera.perceive hatası: {e}")
                    print("Sensör çıktısı obs içinden alınmaya çalışılıyor...")
                # Fallback: bazı sürümlerde semantic da obs içinde olabilir
                sem = None

            if sem is None:
                continue

            mask = extract_3class_mask(sem)

            # Boş frame'leri atla — en az 200 lane pikseli olsun
            if (mask == 2).sum() < 200:
                continue

            # MetaDrive obs["image"] zaten BGR döndürdüğü için doğrudan kaydediyoruz
            cv2.imwrite(str(OUTPUT_DIR / "images" / f"{saved:06d}.png"), rgb)
            cv2.imwrite(str(OUTPUT_DIR / "masks" / f"{saved:06d}.png"), mask)

            # İlk 15 örnekte üçlü debug görseli kaydet
            if saved < 15:
                sem_bgr = cv2.cvtColor(sem, cv2.COLOR_RGB2BGR)
                # 3-class mask'i görselleştir: 0=siyah, 1=gri, 2=beyaz
                mask_vis = np.zeros((*mask.shape, 3), dtype=np.uint8)
                mask_vis[mask == 1] = (80, 80, 80)
                mask_vis[mask == 2] = (255, 255, 255)
                # rgb (zaten BGR) | sem_bgr (BGR) | mask_vis (BGR)
                debug = np.hstack([rgb, sem_bgr, mask_vis])
                cv2.imwrite(str(OUTPUT_DIR / "debug" / f"{saved:06d}.png"), debug)

            saved += 1

            pbar.update(1)

    pbar.close()
    env.close()
    print(f"\nToplam {saved} örnek kaydedildi → {OUTPUT_DIR}/")
    print(f"İlk 15 örnek RGB|Semantic|Mask: {OUTPUT_DIR}/debug/")


if __name__ == "__main__":
    main()