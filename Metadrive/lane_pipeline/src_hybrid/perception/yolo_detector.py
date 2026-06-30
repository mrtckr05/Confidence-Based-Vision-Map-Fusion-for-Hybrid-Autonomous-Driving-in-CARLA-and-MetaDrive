"""
YOLO Engel Dedektörü — MetaDrive Hibrit
─────────────────────────────────────────
YOLOv8 (COCO pretrained) ile araç, yaya, trafik ışığı tespiti.

CARLA src_hybrid'deki YoloDetector ile aynı çıktı sözleşmesi — sadece
fallback mesafe tahmini için referans yükseklikler MetaDrive görüntü
boyutuna (256×256) göre kalibre edildi.
"""
from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class Detection:
    class_id   : int
    class_name : str
    confidence : float
    bbox       : tuple
    distance_m : float = -1.0


@dataclass
class YoloResult:
    detections   : List[Detection]
    should_stop  : bool  = False
    should_slow  : bool  = False
    throttle_mul : float = 1.0


class YoloDetector:
    VEHICLE_IDS      = {2, 3, 5, 7}
    PEDESTRIAN_IDS   = {0}
    TRAFFIC_LIGHT_ID = 9

    def __init__(self, model_path: str = "yolov8n.pt",
                 conf_thresh: float = 0.40,
                 stop_distance_m: float = 8.0,
                 slow_distance_m: float = 20.0):
        self.conf_thresh     = conf_thresh
        self.stop_distance_m = stop_distance_m
        self.slow_distance_m = slow_distance_m
        self._model = None
        self._ready = False

        import os
        abs_path = os.path.abspath(model_path)
        exists   = os.path.isfile(abs_path)
        print(f"[YOLO] model_path = {abs_path}")
        print(f"[YOLO] dosya var? = {exists}")

        try:
            from ultralytics import YOLO
        except ImportError:
            print("[YOLO] HATA: 'ultralytics' yuklu degil.")
            print("[YOLO] Cozum: pip install ultralytics")
            return

        # ultralytics YOLO() ağırlık dosyasını şöyle arar:
        # 1) Verilen path → dosya varsa direkt yükle
        # 2) Yoksa internetten indirmeyi dener (network gerekir)
        # Eğer path verdiysek ve yoksa, açıkça uyaralım.
        if not exists:
            # ultralytics yine de "yolov8n.pt" gibi standart ismi otomatik indirebilir
            print(f"[YOLO] UYARI: '{abs_path}' bulunamadi.")
            print(f"[YOLO] ultralytics internetten indirmeyi deneyecek...")

        try:
            self._model = YOLO(model_path if exists else "yolov8n.pt")
            self._ready = True
            print(f"[YOLO] hazir.")
        except Exception as e:
            print(f"[YOLO] HATA: yuklenemedi -> {type(e).__name__}: {e}")
            print(f"[YOLO] Cozum: yolov8n.pt dosyasini su konuma kopyala:")
            print(f"        {abs_path}")

    @property
    def ready(self) -> bool:
        return self._ready

    def detect(self, img_bgr: np.ndarray) -> YoloResult:
        if not self._ready or self._model is None:
            return YoloResult(detections=[])

        results = self._model(img_bgr, conf=self.conf_thresh,
                              verbose=False)[0]

        detections   = []
        should_stop  = False
        should_slow  = False
        throttle_mul = 1.0

        img_h, img_w = img_bgr.shape[:2]

        for box in results.boxes:
            cid  = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox_h = y2 - y1
            dist_m = self._estimate_distance(cid, bbox_h, img_h)

            name = results.names[cid]
            detections.append(Detection(
                class_id=cid, class_name=name, confidence=conf,
                bbox=(x1, y1, x2, y2), distance_m=dist_m,
            ))

            cx = (x1 + x2) / 2
            if not (img_w * 0.25 < cx < img_w * 0.75):
                continue

            if cid in self.VEHICLE_IDS or cid in self.PEDESTRIAN_IDS:
                if dist_m > 0:
                    if dist_m < self.stop_distance_m:
                        should_stop  = True
                        throttle_mul = 0.0
                    elif dist_m < self.slow_distance_m:
                        should_slow  = True
                        throttle_mul = min(throttle_mul,
                                           dist_m / self.slow_distance_m)

        return YoloResult(
            detections=detections,
            should_stop=should_stop,
            should_slow=should_slow,
            throttle_mul=throttle_mul,
        )

    @staticmethod
    def _estimate_distance(class_id: int, bbox_h: int, img_h: int) -> float:
        """
        Bbox yüksekliğinden kaba mesafe tahmini (256×256 MetaDrive görüntüsü).
        Depth kamera varsa ObstacleManager bunun yerine median depth kullanır.
        """
        if bbox_h <= 0:
            return -1.0

        ref_heights = {
            2 : (40,  10.0),   # car
            3 : (30,  10.0),
            0 : (30,  10.0),   # person
            5 : (50,  10.0),
            7 : (45,  10.0),
        }
        ref_h, ref_d = ref_heights.get(class_id, (35, 10.0))
        dist = ref_d * ref_h / bbox_h
        return float(np.clip(dist, 1.0, 100.0))
