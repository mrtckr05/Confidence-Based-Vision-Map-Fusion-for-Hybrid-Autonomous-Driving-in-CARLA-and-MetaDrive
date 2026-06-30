# MetaDrive Şerit Tespiti + Otonom Sürüş Pipeline

## Proje Yapısı
```
lane_pipeline/
├── models/
│   ├── unet.py              # Sıfırdan UNet (yedek/karşılaştırma için)
│   └── unet_smp.py          # Pretrained UNet (resnet34 + ImageNet) — KULLANILAN
├── data/
│   └── collect_data.py      # MetaDrive'dan veri + maske toplama
├── utils/
│   ├── lane_postprocess.py  # Maskeden şerit eğrisi çıkarma
│   └── stanley.py           # Stanley controller + PID hız
├── train_unet.py            # UNet eğitim scripti (smp tabanlı)
├── run_pipeline.py          # MetaDrive'da otonom sürüş
└── requirements.txt
```

## Model
- **Encoder**: ResNet34, ImageNet pretrained
- **Decoder**: UNet, sıfırdan eğitilir
- **Toplam parametre**: ~24M
- **Eğitim süresi**: GPU'da ~15 dk (15 epoch)
- **Beklenen val IoU**: 0.85-0.90

## Kurulum
```bash
pip install -r requirements.txt
```
İlk çalıştırmada `resnet34` ImageNet ağırlıkları (~85MB) otomatik indirilir.

## Kullanım Sırası
1. `python data/collect_data.py` → veri topla (~5000 görüntü, 15-20 dk)
2. `python train_unet.py` → UNet eğit (GPU ile ~15 dk)
3. `python run_pipeline.py` → otonom sürüşü test et

## Hyperparameter Notları
- Encoder LR: 1e-4 (pretrained → düşük)
- Decoder LR: 1e-3 (sıfırdan → yüksek)
- Bu farklılık transfer learning'in temel kuralı

## Sıfırdan Eğitim İstersen
`train_unet.py` içinde `PRETRAINED = False` yap, EPOCHS'u 30'a çıkar.
Ablation çalışması için faydalı.

## Notlar
- Tüm görüntüler 256x256'ya resize edilir
- ImageNet normalize değerleri kullanılır (encoder gereği)
- Stanley parametreleri MetaDrive default aracına göre ayarlandı
- Şerit kaybolursa son geçerli komut korunur (failsafe)
