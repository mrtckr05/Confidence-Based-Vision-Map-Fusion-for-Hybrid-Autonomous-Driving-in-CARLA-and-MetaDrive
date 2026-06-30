# Graduation Project — Hibrit Otonom Sürüş (CARLA)

Bu depo, bitirme tezi kapsamında geliştirilen **hibrit otonom sürüş** sisteminin
CARLA simülatörü tarafını içerir. Sistem; UNet tabanlı şerit/yol algısını,
güven-tabanlı yörünge füzyonunu (PathFusion), YOLOv8 + Depth kamera ile engel
yönetimini ve CARLA Map API üzerinden harita planlamasını birleştirir.

## Yaklaşım

```
RGB Kamera → UNet (3-class) → CTE + Confidence ──→ PathFusion (α blend)
                                                         ↓
CARLA Map → GRP → Waypoints → MapPlanner ──────→ PathFusion → Stanley + PID
                                                         ↓
RGB Kamera ──→ YOLOv8 → Araç/Yaya tespiti ──┐          ↓
Depth Kamera → Mesafe (metre) ───────────────┤→ ObstacleManager → throttle/brake
CARLA API  ──→ Trafik ışığı durumu ──────────┘     (State Machine)
```

- **3-sınıflı UNet** (Arkaplan / Yol / Şerit Çizgisi) → şerit ve asfalt algısı
- **PathFusion**: vision (UNet) ve map (MapPlanner) CTE'lerini güven skoruna göre
  α ile harmanlar; düşük güvende saf harita moduna geçer
- **ObstacleManager**: CRUISING / SLOWING / STOPPED / RESUMING durum makinesi,
  hıza bağlı dinamik mesafe eşikleri, karşıdan gelen araç filtresi
- **Stanley + PID** kontrolcü, CARLA senkron modda 30 FPS

Mimarinin ayrıntıları için [`src_hybrid/APPROACH.md`](src_hybrid/APPROACH.md).

## Depo Yapısı

```
graduation_proj/
├── README.md
├── requirements.txt
├── .gitignore
├── src_hybrid/          ← Ana yaklaşım (CARLA hibrit pipeline)
│   ├── APPROACH.md
│   ├── main.py
│   ├── path_fusion.py
│   ├── obstacle_manager.py
│   ├── perception/      ← segmentation, unet_worker, yolo_detector
│   ├── planning/        ← map_planner
│   ├── control/         ← controller (Stanley + PID)
│   └── utils/           ← visualizer, route_map_visualizer
├── models/
│   ├── unet_3class_v1.pth          ← güncel 3-sınıf UNet ağırlığı
│   ├── unet_multiclass_final.pth   ← çok-sınıflı model ağırlığı
│   └── Old Model/                  ← ilk semantic segmentation modeli (kod)
└── thesis/             ← tez dokümanları, LaTeX kaynağı, literatür
```

## Kurulum

```bash
pip install -r requirements.txt
```

> `carla` paketi, sisteminizde kurulu CARLA simülatör sürümüyle **birebir aynı**
> olmalıdır (ör. `pip install carla==0.9.15`). YOLOv8 ağırlıkları ilk çalıştırmada
> otomatik indirilir.

## Çalıştırma

1. CARLA simülatörünü başlatın (`CarlaUE4`).
2. Ana hibrit pipeline'ı çalıştırın:

```bash
cd src_hybrid
python main.py
```

### Kamera Tuşları

| Tuş | Mod |
|-----|-----|
| `7` | Takip kamerası (varsayılan) |
| `8` | Kuş bakışı |
| `9` | Kaput (first-person) |
| `0` | Serbest spectator |
| `q` | Çıkış |

## Modeller

`models/` altında tezde kullanılan UNet ağırlıkları yer alır. Ara epoch
checkpoint'leri (`unet_multiclass_epoch*.pth`) ve veri setleri depo boyutu
nedeniyle `.gitignore` ile dışlanmıştır. `Old Model/`, projenin erken
aşamasındaki semantic segmentation yaklaşımının eğitim/sürüş kodlarını içerir.

## Tez

`thesis/` klasörü, bitirme tezinin LaTeX kaynağını (`thesis/latex/`), literatür
taraması PDF'lerini ve rapor dokümanlarını barındırır.
