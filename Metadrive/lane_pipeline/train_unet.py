"""
UNet eğitim scripti (3-sınıflı: bg=0, road=1, lane=2).

Veri: dataset/images/ + dataset/masks/
Çıktı: checkpoints/unet_best.pth
"""
import os
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from models.unet_smp import build_unet


# ---- Hyperparameters ----
DATA_DIR = Path("dataset")
CHECKPOINT_DIR = Path("checkpoints")
IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 15                  # Pretrained sayesinde daha az yeter
ENCODER_LR = 1e-4            # Pretrained encoder düşük LR ister
DECODER_LR = 1e-3            # Decoder yüksek LR (sıfırdan)
ENCODER_NAME = "resnet34"
PRETRAINED = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL_SPLIT = 0.1


class LaneDataset(Dataset):
    def __init__(self, img_dir, mask_dir, file_list, augment=False):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.files = file_list
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        
        # Windows Türkçe karakter (Masaüstü) / Unicode uyumlu dosya okuma
        img_path = str(self.img_dir / fname)
        img_array = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        mask_path = str(self.mask_dir / fname)
        mask_array = np.fromfile(mask_path, dtype=np.uint8)
        mask = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)

        if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                              interpolation=cv2.INTER_NEAREST)

        # Augmentation
        if self.augment:
            # Yatay flip
            if np.random.rand() < 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            # Parlaklık jitter
            if np.random.rand() < 0.5:
                factor = np.random.uniform(0.7, 1.3)
                img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        # Normalize
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        # 3-class mask: değerler {0, 1, 2} — long tensor (CrossEntropyLoss bekler)
        mask = mask.astype(np.int64)

        return torch.from_numpy(img).float(), torch.from_numpy(mask).long()


class DiceCELoss(nn.Module):
    """CrossEntropy + multi-class Dice — 3 sınıflı segmentasyon için"""
    def __init__(self, num_classes=3, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def dice_loss(self, logits, target, eps=1e-6):
        probs = torch.softmax(logits, dim=1)                      # [B, C, H, W]
        target_oh = F.one_hot(target, self.num_classes)            # [B, H, W, C]
        target_oh = target_oh.permute(0, 3, 1, 2).float()         # [B, C, H, W]
        inter = (probs * target_oh).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + target_oh.sum(dim=(2, 3))
        dice = (2 * inter + eps) / (union + eps)
        return 1 - dice.mean()

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice_weight * self.dice_loss(logits, target)


def iou_score(logits, target, num_classes=3, eps=1e-6):
    pred = logits.argmax(dim=1)           # [B, H, W]
    ious = []
    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)
        inter = (p & t).float().sum()
        union = (p | t).float().sum()
        ious.append(((inter + eps) / (union + eps)).item())
    return float(np.mean(ious))           # mean IoU


def main():
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    # Veri listesi
    img_files = sorted(os.listdir(DATA_DIR / "images"))
    np.random.seed(42)
    np.random.shuffle(img_files)
    n_val = int(len(img_files) * VAL_SPLIT)
    val_files = img_files[:n_val]
    train_files = img_files[n_val:]

    train_ds = LaneDataset(DATA_DIR / "images", DATA_DIR / "masks",
                            train_files, augment=True)
    val_ds = LaneDataset(DATA_DIR / "images", DATA_DIR / "masks",
                          val_files, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True)

    print(f"Eğitim: {len(train_ds)} | Doğrulama: {len(val_ds)}")
    print(f"Cihaz: {DEVICE}")
    print(f"Encoder: {ENCODER_NAME} | Pretrained: {PRETRAINED}")

    model = build_unet(
        encoder_name=ENCODER_NAME,
        pretrained=PRETRAINED,
        in_channels=3,
        classes=3,
    ).to(DEVICE)

    criterion = DiceCELoss(num_classes=3)

    # Encoder ve decoder için farklı LR (transfer learning best practice)
    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR},
        {"params": model.decoder.parameters(), "lr": DECODER_LR},
        {"params": model.segmentation_head.parameters(), "lr": DECODER_LR},
    ], weight_decay=1e-4)

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_iou = 0.0

    for epoch in range(EPOCHS):
        # ---- Eğitim ----
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [train]")
        for img, mask in pbar:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            logits = model(img)
            loss = criterion(logits, mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss /= len(train_loader)

        # ---- Doğrulama ----
        model.eval()
        val_iou = 0.0
        val_loss = 0.0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                logits = model(img)
                val_loss += criterion(logits, mask).item()
                val_iou += iou_score(logits, mask)
        val_iou /= len(val_loader)
        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_IoU={val_iou:.4f}")

        # En iyi modeli kaydet
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({
                "model": model.state_dict(),
                "encoder_name": ENCODER_NAME,
                "num_classes": 3,
                "epoch": epoch,
                "iou": val_iou,
            }, CHECKPOINT_DIR / "unet_best.pth")
            print(f"  ✓ Yeni best: IoU={val_iou:.4f} kaydedildi")

    # Son modeli de kaydet
    torch.save({
        "model": model.state_dict(),
        "encoder_name": ENCODER_NAME,
        "num_classes": 3,
    }, CHECKPOINT_DIR / "unet_last.pth")
    print(f"\nEğitim bitti. En iyi IoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
