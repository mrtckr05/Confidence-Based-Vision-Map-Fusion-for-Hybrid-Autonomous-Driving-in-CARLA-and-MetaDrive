import torch
import torch.nn as nn
import numpy as np
import cv2
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from configs.settings import *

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
        self.d1 = DoubleConv(n_channels, 32); self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(32, 64); self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(64, 128); self.p3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2); self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2); self.u1 = DoubleConv(64, 32)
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

def colorize_mask(mask_id):
    height, width = mask_id.shape
    color_image = np.zeros((height, width, 3), dtype=np.uint8)
    for label_id, color in LABEL_COLORS.items():
        color_image[mask_id == label_id] = color
    return color_image

def predict_mask(model, img_array):
    img = img_array[:, :, :3]
    img = cv2.resize(img, (640, 384))
    img = img / 255.0
    img = img.transpose((2, 0, 1))
    img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(img_tensor)
        # Sınıf haritası: 0(Arka Plan), 1(Yol), 2(Şerit)
        pred_map = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    
    # Ekranda gözle görmek için Renkli Maske
    mask_viz = np.zeros((384, 640, 3), dtype=np.uint8)
    mask_viz[pred_map == 1] = (150, 150, 150) # Yol -> Gri
    mask_viz[pred_map == 2] = (255, 255, 255) # Şerit -> Beyaz
    
    # Artık binary maske yerine ham haritayı (pred_map) döndürüyoruz
    return pred_map, mask_viz