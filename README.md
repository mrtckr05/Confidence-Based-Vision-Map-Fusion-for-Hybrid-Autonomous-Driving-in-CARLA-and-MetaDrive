# Confidence-Based Vision–Map Fusion for Hybrid Autonomous Driving in CARLA and MetaDrive

A **hybrid autonomous-driving architecture** that combines deep-learning perception with a
deterministic, rule-based control core. Its central idea is **PathFusion**: in every frame the system
decides *how much to trust the camera versus the High-Definition map*, based on the perception
confidence. The same core is deployed in two simulators — **CARLA** (primary) and **MetaDrive**
(generalization).

- **Author:** Şerif Mert Çeker (Student No. 210304011)
- **Supervisor:** Prof. Dr. Rıfat Yazıcı
- **Fenerbahçe University — Faculty of Engineering, Computer Engineering, 2026**

This repository has two self-contained parts: **`Carla/`** and **`Metadrive/`**.

---

## Demo videos

- **CARLA — Test 1:** https://youtu.be/t7V-4i3qYpw
- **MetaDrive — Generalization Test 1:** https://youtu.be/im5kaNIcQjw

---

## Key results

| Metric | CARLA (27 runs) | MetaDrive (24 episodes) |
|---|---|---|
| Collision-free | 17 / 27 (63%) | 13 / 24 (54%) |
| Mean \|CTE\| (m) | 0.531 | 0.708 |
| Mean PathFusion α | 0.06 (map-dominant) | 0.48 (vision-dominant) |
| Steering source — Vision / Fusion / Map (%) | 0 / 21 / 79 | 41 / 46 / 13 |
| Loop rate (FPS) | 30 | 20 |

Headline finding: **the same fusion rule, with no code change, adapts how much it relies on vision to
the quality of the perception model** — map-dominant in CARLA, vision-dominant in MetaDrive.

---

## Repository structure

```
.
├── README.md
├── .gitignore
│
├── Carla/                                  # CARLA deployment (primary)
│   ├── README.md
│   ├── requirements.txt
│   ├── models/
│   │   ├── unet_3class_v1.pth               # 3-class UNet — USED at runtime
│   │   ├── unet_multiclass_final.pth        # older multiclass model (not used at runtime)
│   │   └── Old model/                       # earlier training / data-collection scripts
│   │       ├── mc_unet_train.py
│   │       ├── mc_sem_data_collector.py
│   │       └── mc_semseg_driving.py
│   └── src_hybrid/
│       ├── main.py                          # entry point
│       ├── path_fusion.py                   # PathFusion (confidence → α blending)
│       ├── obstacle_manager.py              # state machine + false-brake filters
│       ├── APPROACH.md
│       ├── configs/settings.py
│       ├── perception/                      # segmentation.py, unet_worker.py, yolo_detector.py
│       ├── planning/map_planner.py
│       ├── control/controller.py            # Stanley + PID
│       ├── utils/                           # visualizer.py, route_map_visualizer.py, telemetry.py
│       ├── csv/                             # telemetry logs (results data)
│       └── figures/                         # generated result figures (.png)
│
└── Metadrive/
    └── lane_pipeline/                       # MetaDrive deployment (generalization)
        ├── README.md
        ├── requirements.txt
        ├── train_unet.py                    # UNet training
        ├── run_pipeline.py                  # standalone lane pipeline
        ├── checkpoints/unet_best.pth        # ResNet-34 UNet — USED at runtime
        ├── data/                            # collect_data.py, fix_colors.py
        ├── models/                          # unet.py, unet_smp.py
        ├── utils/                           # navigation.py, stanley.py, lane_postprocess.py
        └── src_hybrid/
            ├── main.py                      # entry point
            ├── path_fusion.py
            ├── obstacle_manager.py
            ├── APPROACH.md
            ├── configs/settings.py
            ├── perception/                  # segmentation.py, unet_worker.py, yolo_detector.py
            ├── planning/map_planner.py
            ├── control/controller.py
            └── utils/                       # visualizer.py, telemetry.py
```

---

## Architecture (one synchronous loop)

```
Cameras + HD Map ─► Perception (UNet lanes · YOLOv8 + Depth obstacles)
                 ─► Decision  (PathFusion α-blend · ObstacleManager state machine)
                 ─► Control   (Stanley steering + PID speed) ─► Vehicle
```

Only a thin sensor/actuation layer is simulator-specific; the core algorithms are reused unchanged
across the two deployments.

---

## Requirements

- **Python 3.8–3.10** (for CARLA PythonAPI compatibility)
- A CUDA GPU is recommended for real-time perception.

```bash
# CARLA part
pip install -r Carla/requirements.txt

# MetaDrive part
pip install -r Metadrive/lane_pipeline/requirements.txt
```

> **Important — the CARLA `agents` module.** `Carla/src_hybrid/main.py` imports
> `from agents.navigation.global_route_planner import GlobalRoutePlanner`. This `agents` module is
> **CARLA's own PythonAPI code** and is **not included** in this repository. Make it importable in
> one of two ways:
> 1. Add CARLA's PythonAPI to your path: `PYTHONPATH=<CARLA>/PythonAPI/carla`, **or**
> 2. Copy `<CARLA>/PythonAPI/carla/agents` into the `Carla/` folder (next to `src_hybrid/`).
>
> The `carla` pip package must match your installed CARLA server version (e.g. `pip install carla==0.9.15`).

---

## How to run

### CARLA (primary)
1. Start the CARLA server (`CarlaUE4.exe` / `./CarlaUE4.sh`).
2. Make the `agents` module importable (see the note above).
3. Run:
   ```bash
   cd Carla/src_hybrid
   python main.py
   ```
   A single window shows the chase view plus the perception/HUD overlays. Press `q` to quit.

### MetaDrive (generalization)
MetaDrive opens its own window — no separate server needed.
```bash
cd Metadrive/lane_pipeline/src_hybrid
python main.py
```

The trained weights (`unet_3class_v1.pth`, `unet_best.pth`) are included, so both parts run once the
simulators and dependencies are installed.

---

## Method in brief

- **Perception** — a 3-class UNet (background / road / lane line) for lanes; YOLOv8 for vehicles and
  pedestrians; a depth camera (LiDAR proxy) for obstacle distance.
- **PathFusion** — `δ = α·δ_vision + (1 − α)·δ_map`, where `α` comes from the UNet confidence. Low
  confidence or an intersection forces `α = 0` (map-only); an off-road check collapses `α` on curves;
  an EMA smooths it.
- **ObstacleManager** — a CRUISING / SLOWING / STOPPED / RESUMING state machine with speed-dependent
  distances and four false-brake filters (perspective corridor, closing-speed, 3D HD-map lane check,
  right-side timeout bypass).
- **Control** — Stanley for steering, PID for speed.

Per-part details are in each folder's `README.md` and `APPROACH.md`.

---

## Notes

- CARLA (and its `agents` module) and MetaDrive are © their respective projects. This repository holds
  the graduation-project code built on top of those simulators.
- Telemetry CSVs and result figures are included for transparency and reproducibility of the reported
  metrics.
