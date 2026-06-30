# Yaklaşım 5 — Hibrit: UNet + PathFusion + YOLO + Depth (ÖNERİLEN)

## Genel Bakış
Bu yaklaşım, **3-sınıflı UNet** perception'ı, **PathFusion** (confidence-based α blending),
**YOLO + Depth kamera** engel yönetimi ve **CARLA API** trafik ışığı kontrolünü birleştirir.
CARLA senkron modunda 30 FPS'te çalışır.

## Mimari
```
RGB Kamera → UNet (3-class) → CTE + Confidence ──→ PathFusion (α blend)
                                                         ↓
CARLA Map → GRP → Waypoints → MapPlanner ──────→ PathFusion → Stanley + PID
                                                         ↓
RGB Kamera ──→ YOLOv8 → Araç/Yaya tespiti ──┐          ↓
Depth Kamera → Mesafe (metre) ───────────────┤→ ObstacleManager → throttle/brake override
CARLA API  ──→ Trafik ışığı durumu ──────────┘     (State Machine)
```

## CARLA Senkron Mod
- `synchronous_mode = True`, `fixed_delta_seconds = 0.0333` (30 FPS)
- Her frame `world.tick()` ile ilerler, `dt` sabittir

## PathFusion — Confidence-Based Blending
```
CONF_FLOOR = 0.15  →  α = ALPHA_MIN = 0.15
CONF_CEIL  = 0.80  →  α = ALPHA_MAX = 0.85
confidence < 0.05  →  α = 0.0 (hard cutoff)
kavşakta           →  α = 0.0 (saf Map)
ALPHA_SMOOTH = 0.5 (EMA)

Etiketleme: α > 0.60 → VISION | α < 0.05 → MAP | diğer → FUSION
```

## UNet Ön-İşleme & Confidence
- BGRA → BGR → **RGB** dönüşümü (eğitimle uyumlu)
- `EXPECTED_LANE_PIXELS = 1200`
- İki şerit bulunursa confidence ×1.2, hiçbiri bulunamazsa ×0.3

### Sağ Çizgi Öncelikli CTE
```
CTE = sağ_şerit_çizgisi - şerit_genişliği/2
```
Neden sol+sağ ortalaması değil: Sol "çizgi" sarı bölge çizgisi olabilir → araç orta çizgiye kayar → karşıdan gelene çarpar.

### Sarı Çizgi Renk Filtresi
```
RGB görüntüde: R>150 & G>150 & B<100 = SARI piksel
→ lane mask'tan siliniyor
→ UNet sadece BEYAZ şerit çizgilerini görüyor
→ Sarı bölge çizgisi CTE hesabını etkilemiyor
```

## ObstacleManager — State Machine
```
CRUISING ──→ SLOWING ──→ STOPPED ──→ RESUMING ──→ CRUISING
   │            │            ↑           │
   └────────────┴── STOPPED ←┴───────────┘
```

### Dinamik Mesafe Eşikleri (hıza bağlı)
```
stop_dist = 8m + speed × 0.5    (0 m/s → 8m,  10 m/s → 13m)
slow_dist = 20m + speed × 0.3   (0 m/s → 20m, 10 m/s → 23m)
```
Virajda (eğrilik < 50m): eşikler ×0.6 azaltılır (yan şerit false positive)

### Stuck Detection
- Engel yüzünden STOPPED > 12s → re-route tetiklenir
- Kırmızı ışık kaynaklı STOPPED → timer çalışmaz (re-route olmaz)

### Ego-Lane Koridoru (perspektif-farkındalıklı)
```
Yakın nesne (ekranın altı):  merkez ±15% = dar koridor
Uzak nesne  (ekranın üstü):  merkez ±35% = geniş koridor
Çok yakın (<4m) + yandan (>%25 offset) = yandaki araç → yoksay
```

### Karşıdan Gelen Araç Filtresi (Kapanma Hızı)
```
closing_speed = (önceki_mesafe - şimdiki_mesafe) / dt
eğer closing_speed > max(speed × 1.5, 5.0 m/s) → karşıdan gelen → yoksay

Durağan engel:    closing_speed ≈ bizim hız    → normal engel ✓
Aynı yön araç:    closing_speed ≈ 0            → normal engel ✓
Karşıdan gelen:   closing_speed ≈ bizim + onun  → yoksay ✗
```

### Lane Verification (HD Map Projeksiyonu)
Gerçek dünya karşılığı: LiDAR noktası → 3D konum → HD Map şerit sorgusu.
Biz: Depth piksel → 3D dünya koordinatı → CARLA map.get_waypoint() → şerit karşılaştırma.
`
Pipeline:
  pixel (u,v) + depth → kamera frame (pinhole model)
  → araç frame (cam offset: x=2.5, z=0.7)
  → dünya frame (ego transform, yaw rotasyonu)
  → map.get_waypoint(world_pos) → road_id + lane_id
  → ego waypoint ile karşılaştır

Mesafe bazlı güven katmanı:
  < 6m  : şerit FARK ETMEZ → güvenlik alanı (cut-in koruması)
  > 8m  : kesin şerit kontrolü → farklı şerit = yoksay
  6-8m  : geçiş bölgesi

Karşı yön tespiti: lane_id işaretleri farklı → kesin yoksay
Aynı yön yan şerit: tepki ver (şerit değiştiriyor olabilir)
`

### Mesafe Ölçümü: Depth Kamera (LiDAR Simülasyonu)
- CARLA `sensor.camera.depth` → RGB kanallarında kodlanmış derinlik
- `depth = (R + G×256 + B×256²) / (256³-1) × 1000m`
- YOLO bbox'ının **alt-orta** bölgesindeki median depth → gerçek mesafe

### Trafik Işığı: CARLA API
```python
vehicle.is_at_traffic_light() → light.get_state()
RED → STOPPED  |  YELLOW → SLOWING  |  GREEN → etkilemez
```

## Kamera Modları
| Tuş | Mod | Açıklama |
|-----|-----|----------|
| `7` | Takip | Arkadan 7m, 3m yukarı (varsayılan) |
| `8` | Kuş bakışı | 25m yukarıdan aşağı bakan |
| `9` | Kaput | Araç üstünden ileriye bakan (first-person) |
| `0` | Serbest | Spectator güncelleme durur, CARLA mouse ile gez |
| `q` | Çıkış | Programı sonlandır |

## NPC Trafik
- **30 NPC araç**: TrafficManager autopilot, senkron mod, %10 yavaş
- **15 NPC yaya**: AI controller, rastgele yürüyüş, 1.0-2.5 m/s
- Ego aracın spawn noktası NPC'lerden korunur (10m yarıçap)

## Dosya Yapısı
```
src_hybrid/
├── APPROACH.md
├── main.py                     ← Senkron 30FPS + tüm entegrasyon + kamera modları
├── path_fusion.py              ← Confidence-based α blending
├── obstacle_manager.py         ← State machine + dinamik mesafe + stuck detect
├── yolov8n.pt                  ← YOLO ağırlıkları
├── configs/
│   └── settings.py             ← 3-class: unet_3class_v1.pth, NUM_CLASSES=3
├── planning/
│   └── map_planner.py
├── perception/
│   ├── segmentation.py         ← UNet model tanımı
│   ├── unet_worker.py          ← Sağ çizgi öncelikli CTE, BGR→RGB, confidence
│   └── yolo_detector.py        ← COCO pretrained, bbox mesafe (fallback)
├── control/
│   └── controller.py           ← Stanley k=0.5/ks=2.0 + PID
└── utils/
    ├── visualizer.py           ← Engel state + trafik ışığı + en yakın engel
    └── route_map_visualizer.py
```

## Sensörler
| Sensör | Pozisyon | Çözünürlük | FOV | Amaç |
|--------|----------|------------|-----|------|
| RGB Kamera | x=2.5, z=0.7 | 640×384 | 110° | UNet + YOLO + görselleştirme |
| Depth Kamera | x=2.5, z=0.7 | 640×384 | 110° | Engel mesafesi (LiDAR sim.) |

## Bağımlılıklar
- `agents/navigation/` (CARLA agents — proje kökünden)
- `models/unet_3class_v1.pth` (3-sınıf UNet ağırlıkları)
- `ultralytics` (YOLOv8)
- `torch`, `torchvision`, `cv2`, `carla`
