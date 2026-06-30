"""
telemetry.py  --  drop-in per-frame logger for the hybrid pipeline.

Her koşu, dosya adına ZAMAN DAMGASI ekleyerek AYRI bir CSV yazar; böylece
önceki koşuların CSV'leri silinmez. Örn:
    TelemetryLogger("telemetry_carla.csv")
    ->  telemetry_carla_20260607_143512.csv

Copy this file into BOTH:
    graduation_proj/src_hybrid/utils/telemetry.py   (CARLA)
    grad_project/src_hybrid/utils/telemetry.py       (MetaDrive)

Integration in main.py (both simulators use the same idea):

    from utils.telemetry import TelemetryLogger
    logger = TelemetryLogger("telemetry_carla.csv")   # or telemetry_metadrive.csv
    ...
    # inside the main loop, after fusion + obstacle manager have run:
    logger.log(
        t=sim_time, speed=speed,
        cte_vision=cte_vision, cte_fused=fusion_result.cte,
        alpha=fusion_result.alpha, source=fusion_result.source,
        obstacle_dist=nearest_obstacle_dist, state=obstacle_manager.state,
        collision=int(collision_happened),
    )
    ...
    logger.close()

Birden çok koşuyu topluca çizmek için plot_results.py'ye birden çok CSV verebilirsin.
"""
import csv
import os
import datetime


class TelemetryLogger:
    FIELDS = ["t", "speed", "cte_vision", "cte_fused", "alpha",
              "source", "obstacle_dist", "state", "collision",
              "traffic_light", "right_bypass", "episode",
              "out_of_road", "arrive"]

    def __init__(self, path="telemetry.csv"):
        # Dosya adına zaman damgası ekle -> eski CSV'ler korunur.
        stem, ext = os.path.splitext(path)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = f"{stem}_{ts}{ext or '.csv'}"
        self._closed = False
        self._f = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(self.FIELDS)
        print(f"[telemetry] yaziliyor -> {self.path}")

    def log(self, **kw):
        self._w.writerow(["" if kw.get(k) is None else kw.get(k, "")
                          for k in self.FIELDS])

    def close(self):
        if self._closed:
            return
        self._f.close()
        self._closed = True
        print(f"[telemetry] kaydedildi -> {self.path}")
