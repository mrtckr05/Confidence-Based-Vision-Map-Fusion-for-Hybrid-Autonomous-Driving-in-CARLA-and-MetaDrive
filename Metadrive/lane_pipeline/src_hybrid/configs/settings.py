"""
src_hybrid (MetaDrive) — Genel ayarlar.
graduation_proj/src_hybrid (CARLA) ile aynı ruh:
    - Görüntü boyutu
    - Pretrained UNet checkpoint yolu
    - Eğitim/inference normalize parametreleri
"""
import os
import torch

# Projenin kök dizini (grad_project)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- UNet (ResNet34 + ImageNet pretrained smp.Unet) ---
# lane_pipeline içinde eğitilmiş 3-sınıflı model (CARLA paritesi).
MODEL_PATH   = os.path.join(BASE_DIR, "lane_pipeline", "checkpoints", "unet_best.pth")
ENCODER_NAME = "resnet34"          # checkpoint içinde de saklanır
NUM_CLASSES  = 3                   # 0=bg, 1=road, 2=lane (CARLA ile aynı)

# --- RENK PALETİ (3 sınıf, CARLA ile aynı) ---
LABEL_COLORS = {
    0: (0, 0, 0),        # Arka Plan
    1: (80, 80, 80),     # Yol
    2: (255, 255, 255),  # Şerit Çizgisi
}

# --- Görüntü boyutu ---
IMG_WIDTH  = 256
IMG_HEIGHT = 256

# --- Cihaz ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- ImageNet normalize (smp.Unet encoder bunlarla eğitildi) ---
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# --- MetaDrive sahnesi ---
TARGET_FPS         = 20.0          # MetaDrive default
TARGET_DT          = 1.0 / TARGET_FPS
MAX_STEPS          = 5000
NUM_SCENARIOS      = 50
START_SEED         = 1000
MAP_BLOCKS         = 7             # PG map block sayısı
TRAFFIC_DENSITY    = 0.15          # NPC araç yoğunluğu
TRAFFIC_MODE       = "hybrid"      # Trigger | Respawn | hybrid (trafik ışığı için)
ACCIDENT_PROB      = 0.0           # statik engel olasılığı

# --- Kamera ---
CAM_FOV_DEG        = 90.0          # MetaDrive RGBCamera default ~90
CAM_POS            = (0.0, 0.8, 1.5)   # (x, y, z) — araç eksenli
CAM_HPR            = (0.0, 0.0, 0.0)

# --- Yan kontrol ölçeği ---
# CARLA'da 1 px ≈ lane_width_m / lane_width_px geliyor.
# MetaDrive 256×256 + 90° FOV için 1 px ≈ ~3.5 cm yere yakın.
PIXEL_TO_METER     = 0.04          # ~4 cm/px (lookahead ~0.6H)
LANE_WIDTH_M       = 3.5           # MetaDrive default lane width

# --- Görselleştirme: chase + sağ panel düzeni ---
# Layout (tek pencere):
#   ┌──────────────────┬──────────────┐
#   │   MetaDrive      │  RGB+YOLO    │
#   │   chase 3D       ├──────────────┤
#   │                  │  UNet Mask   │
#   └──────────────────┴──────────────┘
CHASE_W            = 1280
CHASE_H            = 960
RIGHT_PANEL_W      = 640
RIGHT_PANEL_H      = 480           # iki panel × 480 = 960 = CHASE_H
                                   # toplam pencere: 1920 × 960

# Chase kamera ego aracın gerisinde, biraz yukarıda (Panda3D agent frame'inde):
# Panda y = ileri, x = sağ, z = yukarı  → -y = arka
CHASE_CAM_POS      = (0.0, -7.0, 3.0)
CHASE_CAM_HPR      = (0.0, -10.0, 0.0)    # heading=0 (ileri bak), pitch=-10°
