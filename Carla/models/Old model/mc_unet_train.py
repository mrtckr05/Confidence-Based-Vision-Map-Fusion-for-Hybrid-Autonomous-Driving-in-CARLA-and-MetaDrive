import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm  # İlerleme çubuğu için (pip install tqdm)

# --- AYARLAR ---
DATA_DIR = r"C:\\carla projem\\mc_semSegm_data"  # Verilerin olduğu yer
RGB_DIR = os.path.join(DATA_DIR, 'rgb')
MASK_DIR = os.path.join(DATA_DIR, 'mask_id')

IMG_HEIGHT = 160
IMG_WIDTH = 320
NUM_CLASSES = 29     # CARLA'daki toplam sınıf sayısı
BATCH_SIZE = 32       # Bilgisayarın kasarsa bunu 4 yap
LEARNING_RATE = 1e-4
EPOCHS = 20          # Sabrına göre artırabilirsin (20-30 ideal)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. VERİ SETİ SINIFI (DATASET)
# ==========================================
class CarlaMultiClassDataset(Dataset):
    def __init__(self, rgb_dir, mask_dir):
        self.rgb_dir = rgb_dir
        self.mask_dir = mask_dir
        self.images = os.listdir(rgb_dir)
        
        # Sadece eşleşen maskesi olan resimleri al (Hata önleyici)
        self.images = [f for f in self.images if os.path.exists(os.path.join(mask_dir, f))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        
        # 1. RGB Resmi Yükle
        rgb_path = os.path.join(self.rgb_dir, img_name)
        img = cv2.imread(rgb_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Normalize et (0-1 arası) ve Tensor yap (C, H, W)
        img = img / 255.0
        img = np.transpose(img, (2, 0, 1))
        img_tensor = torch.tensor(img, dtype=torch.float32)
        
        # 2. Maskeyi Yükle (DİKKAT: mask_id klasöründen!)
        mask_path = os.path.join(self.mask_dir, img_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED) # Gri tonlamalı oku
        mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
        
        # DİKKAT: CrossEntropyLoss için maske "Long" (Tam sayı) olmalı
        # Ve boyutları (H, W) olmalı. (Channel boyutu eklenmez!)
        mask_tensor = torch.tensor(mask, dtype=torch.long)
        
        return img_tensor, mask_tensor

# ==========================================
# 2. U-NET MODELİ (MULTI-CLASS İÇİN GÜNCELLENDİ)
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class UNetMultiClass(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(UNetMultiClass, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.d1 = DoubleConv(n_channels, 32); self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(32, 64); self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(64, 128); self.p3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2); self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2); self.u1 = DoubleConv(64, 32)
        
        # SON KATMAN: Çıktı sayısı sınıf sayısı (29) kadar olmalı!
        self.out = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        c1 = self.d1(x); p1 = self.p1(c1)
        c2 = self.d2(p1); p2 = self.p2(c2)
        c3 = self.d3(p2); p3 = self.p3(c3)
        bn = self.bottleneck(p3)
        up_3 = self.up3(bn); merge3 = torch.cat([up_3, c3], dim=1); x = self.u3(merge3)
        up_2 = self.up2(x); merge2 = torch.cat([up_2, c2], dim=1); x = self.u2(merge2)
        up_1 = self.up1(x); merge1 = torch.cat([up_1, c1], dim=1); x = self.u1(merge1)
        return self.out(x)

# ==========================================
# 3. EĞİTİM DÖNGÜSÜ
# ==========================================
def train():
    print(f"🚀 Eğitim Başlıyor... Cihaz: {DEVICE}")
    print(f"📂 Veri Yolu: {DATA_DIR}")
    
    # Dataset ve DataLoader
    dataset = CarlaMultiClassDataset(RGB_DIR, MASK_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"📊 Toplam Resim Sayısı: {len(dataset)}")
    
    # Model
    model = UNetMultiClass(n_channels=3, n_classes=NUM_CLASSES).to(DEVICE)
    
    # Loss ve Optimizer
    # CrossEntropyLoss: Multi-class sınıflandırma için standarttır.
    criterion = nn.CrossEntropyLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for images, masks in loop:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE) # (Batch, Height, Width) formatında LongTensor
            
            # 1. Tahmin
            outputs = model(images) # (Batch, 29, Height, Width)
            
            # 2. Hata Hesabı
            loss = criterion(outputs, masks)
            
            # 3. Geri Yayılım
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_loss = epoch_loss / len(loader)
        print(f"📉 Epoch {epoch+1} Bitti. Ortalama Kayıp (Loss): {avg_loss:.4f}")
        
        # Her 5 epochta bir kaydet
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"unet_multiclass_epoch{epoch+1}.pth")

    # Final Kayıt
    torch.save(model.state_dict(), "unet_multiclass_final.pth")
    print("✅ Eğitim Tamamlandı! Model 'unet_multiclass_final.pth' olarak kaydedildi.")

if __name__ == "__main__":
    train()