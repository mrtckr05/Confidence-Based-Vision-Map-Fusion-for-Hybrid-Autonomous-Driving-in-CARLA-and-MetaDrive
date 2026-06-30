# Yaklaşım 5 — Hibrit: UNet + PathFusion + YOLO + Depth  *(MetaDrive)*

Bu klasör, `graduation_proj/src_hybrid` (CARLA tabanlı) yaklaşımının
**MetaDrive** simülatörüne aynı mimaride taşınmış halidir. Bitirme tezinde
**yaklaşımın simülatörden bağımsız olarak genelleştirilebildiğini** göstermek
amacıyla iki ortamda da paralel olarak çalıştırılır.

## Genel Bakış
- **3-Sınıflı UNet (Arkaplan, Yol, Şerit Çizgisi)** → Şerit tespitinin yanında Yol yüzeyini (asfalt) de algılar.
- **3 Kaynaklı CTE** (UNet vision · Map · Fusion)
- **PathFusion** confidence-based α blending (CARLA hibritle birebir mantık)
- **YOLOv8 + Depth Kamera** → engel mesafesi (YOLO performans için 3 karede 1 çalışır)
- **Trafik ışığı** → MetaDrive `BaseTrafficLight` durumu
- **ObstacleManager** state machine: CRUISING / SLOWING / STOPPED / RESUMING

## Mimari
```
RGB Kamera → 3-Class UNet → Şerit Çizgisi + Yol Alanı → CTE_px + Confidence ──┐
                                                                            │
MetaDrive nav → ileri waypointler → MapPlanner ─────────────────────────────┤→ PathFusion → Stanley + PID
                                                                            │
RGB Kamera ──→ YOLOv8 (1/3 frame) → bbox ──────────────────────────────────┐│
Depth Kamera → Mesafe (metre) ─────────────────────────────────────────────┤│
Traffic Light tarama (env.engine) ─────────────────────────────────────────┤│
                                                                            ↓
                                                                ObstacleManager → throttle/brake override
```

## CARLA ↔ MetaDrive Mimari Farkları (Kritik Keşifler)
İki simülatörün yol yapıları algoritmanın işleyişini dramatik şekilde etkiler:

### 1. Yol Topolojisi (3+3 Şerit) ve Sarı Çizgi Filtresi
- **CARLA:** Genelde 2+2 şerit ve emniyet şeridi bulunurdu.
- **MetaDrive (3+3 Şerit):** Araç 3 gidiş 3 geliş olan geniş yollarda ilerler. Araç en sol şeritte (3. şeritte) ilerlediğinde, solunda karşı şeridi ayıran **Sarı Çizgi** bulunur. Eğer CARLA'daki "Sarı Çizgi Filtresi" kullanılırsa, araç kendi sol çizgisini tamamen silmiş (kör etmiş) olur. Kayan pencereler sol çizgi bulamadığı için virajlarda açılır ve **karşı şeridin beyaz çizgilerine kilitlenerek (taşarak)** devasa bir sapmaya (CTE) neden olur.
- **Çözüm:** MetaDrive'da **Sarı Çizgi Filtresi kaldırılmıştır**. Böylece araç en sol şeritteyken sarı çizgiyi normal bir sınır olarak kabul eder, ona tutunur ve karşı şeride taşma (spill-over) sorunu çözülür.

### 2. Off-Road (Arazi) Güvenlik Mekanizması
- **Sorun:** UNet, uzun virajlarda dışarı taştığında sadece çizgi piksellerini (veya bariyerleri) şerit zannedip güven skorunu yüksek tutabiliyordu (Bu, aracın asfaltsız alana/siyah araziye dalmasına neden oluyordu).
- **Çözüm:** 3-Sınıflı UNet'in "Yol Yüzeyi" (Asfalt) maskesi kullanılarak `off_road` tespiti yapıldı. Eğer araç yeterli oranda asfalt göremiyorsa `confidence *= 0.1` cezası uygulanarak güven skoru sıfırlanır. **PathFusion anında MAP moduna (α=0) geçer** ve araç virajı harita(MapPlanner) kusursuzluğuyla döner.

### 3. EMA ve Tepki Süresi (Ghosting)
- Çizgilerdeki titremeyi engellemek için kullanılan EMA (Exponential Moving Average) sabiti `smooth=0.80` seviyesinden `0.40`'a çekildi. Böylece sistemin eski karelere bağımlılığı azaltıldı ve dinamik/hızlı virajlarda çizgilerin "geriden gelme" (ghosting) problemi çözüldü.

## PathFusion (CARLA hibritle aynı)
```
CONF_FLOOR=0.15  → α=ALPHA_MIN=0.15
CONF_CEIL =0.80  → α=ALPHA_MAX=0.85
confidence < 0.05 → α = 0.0 (veya off-road cezası)
kavşakta          → α = 0.0
ALPHA_SMOOTH=0.5

Etiketleme: α>0.60 → VISION | α<0.05 → MAP | diğer → FUSION
```

## ObstacleManager
### YOLO Performans İyileştirmesi
- YOLOv8 algoritması yüksek CPU/GPU yükü oluşturduğu için **3 karede 1 (`_yolo_skip_frames = 3`)** çalıştırılacak şekilde optimize edildi. Aradaki boş karelerde bir önceki hedefin (Bounding Box ve Uzaklık) bilgileri önbellekten kullanılmaya devam eder.

### Dinamik Mesafe Eşikleri
```
stop_dist = 8m  + speed × 0.5
slow_dist = 20m + speed × 0.3
viraj (R<50m): eşikler × 0.6
```
### State Machine
```
CRUISING ─→ SLOWING ─→ STOPPED ─→ RESUMING ─→ CRUISING
              │           ↑           │
              └──────────┴───────────┘
```

## Kontrolcü
- **Stanley** `k=0.5`, `ks=2.0`, `max_steer=0.55 rad`
- **PID hız** `Kp=0.30`, `Ki=0.02`, `Kd=0.05`
- Hedef hız: düz ~9.5 m/s, viraj ~4.5 m/s (MetaDrive aracı daha hafif)

## Dosya Yapısı
```
src_hybrid/                        (grad_project, MetaDrive)
├── APPROACH.md
├── main.py                        ← MetaDrive entegrasyonu + ana döngü
├── path_fusion.py                 ← Confidence-based α blending
├── obstacle_manager.py            ← State machine + lane verification + Frame Skipping
├── configs/
│   └── settings.py                ← lane_pipeline/checkpoints/unet_best.pth, 256×256
├── perception/
│   ├── segmentation.py            ← smp.Unet (ResNet34) wrapper
│   ├── unet_worker.py             ← 3-Class UNet, Sağ öncelikli CTE, Off-road Penalty
│   └── yolo_detector.py           ← COCO pretrained YOLOv8
├── planning/
│   └── map_planner.py             ← MetaDrive navigation → waypointler + CTE/heading
├── control/
│   └── controller.py              ← Stanley + PID
└── utils/
    └── visualizer.py              ← HUD (obstacle, TL, CTE, alpha)
```

## Tezdeki Konum
- CARLA bulguları : `graduation_proj/src_hybrid` çıktısı
- MetaDrive bulguları : *bu klasör*
- Karşılaştırma: Topolojik farklara uyum sağlama hızı, FPS performans artışları (YOLO skip frames), Model Domain Adaptation farkları, `PathFusion α dağılımı`.
