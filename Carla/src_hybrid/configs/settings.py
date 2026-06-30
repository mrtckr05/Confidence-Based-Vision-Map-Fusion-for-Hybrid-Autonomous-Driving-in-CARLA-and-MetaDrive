import torch
import os

# Projenin kök dizinini (graduation_proj) dosyanın konumuna göre dinamik olarak buluyoruz
# src_hybrid/configs/settings.py  →  ../../  =  graduation_proj/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- 3-SINIFLI UNET AYARLARI ---
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'unet_3class_v1.pth')

IMG_WIDTH  = 640
IMG_HEIGHT = 384
NUM_CLASSES = 3       # 0: Arka Plan, 1: Yol, 2: Şerit Çizgisi
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- RENK PALETİ (3 sınıf için) ---
LABEL_COLORS = {
    0: (0, 0, 0),        # Arka Plan
    1: (128, 64, 128),   # Yol
    2: (50, 234, 157),   # Şerit Çizgisi
}
