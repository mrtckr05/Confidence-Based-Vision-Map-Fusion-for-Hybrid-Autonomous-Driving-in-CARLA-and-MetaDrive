"""
YOLO Engel Dedektörü
─────────────────────
YOLOv8 ile araç, yaya ve trafik ışığı tespiti.
Henüz entegre edilmedi — placeholder.

Kullanım (hazır olduğunda):
    detector = YoloDetector()
    result   = detector.detect(img_bgr)
    if result.should_stop:
        brake = 1.0
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class Detection:
    class_id   : int
    class_name : str
    confidence : float
    bbox       : tuple          # (x1, y1, x2, y2)
    distance_m : float = -1.0   # tahmini mesafe


@dataclass
class YoloResult:
    detections   : List[Detection]
    should_stop  : bool  = False    # kırmızı ışık veya çok yakın engel
    should_slow  : bool  = False    # uzak engel veya sarı ışık
    throttle_mul : float = 1.0      # 0.0 - 1.0


class YoloDetector:
    """
    YOLOv8 pretrained model ile nesne tespiti.
    Model yüklenene kadar boş sonuç döndürür.
    """

    # COCO sınıf ID'leri
    VEHICLE_IDS     = {2, 3, 5, 7}   # car, motorcycle, bus, truck
    PEDESTRIAN_IDS  = {0}             # person
    TRAFFIC_LIGHT_ID= 9

    def __init__(self, model_path: str = "yolov8n.pt",
                 conf_thresh: float = 0.45,
                 stop_distance_m: float = 8.0,
                 slow_distance_m: float = 20.0):
        self.conf_thresh      = conf_thresh
        self.stop_distance_m  = stop_distance_m
        self.slow_distance_m  = slow_distance_m
        self._model           = None
        self._ready           = False

        try:
            from ultralytics import YOLO
            self._model = YOLO(model_path)
            self._ready = True
            print(f"✅ YOLO hazir: {model_path}")
        except ImportError:
            print("⚠️  ultralytics yuklu degil. "
                  "pip install ultralytics ile yukleyin.")
        except Exception as e:
            print(f"⚠️  YOLO yuklenemedi: {e}")

    @property
    def ready(self) -> bool:
        return self._ready

    def detect(self, img_bgr: np.ndarray) -> YoloResult:
        """
        img_bgr : BGR görüntü (H x W x 3).
        Dönüş   : YoloResult
        """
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

            # Tahmini mesafe: bbox yüksekliği ile kaba tahmin
            # (Gerçek araçta kamera kalibrasyonu gerekir)
            bbox_h     = y2 - y1
            dist_m     = self._estimate_distance(cid, bbox_h, img_h)

            name = results.names[cid]
            det  = Detection(
                class_id   = cid,
                class_name = name,
                confidence = conf,
                bbox       = (x1, y1, x2, y2),
                distance_m = dist_m,
            )
            detections.append(det)

            # Sadece ön ROI'deki nesnelere bak
            # (bbox merkezi görüntünün orta %50'sindeyse)
            cx = (x1 + x2) / 2
            if not (img_w * 0.25 < cx < img_w * 0.75):
                continue

            # Araç veya yaya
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
            detections   = detections,
            should_stop  = should_stop,
            should_slow  = should_slow,
            throttle_mul = throttle_mul,
        )

    @staticmethod
    def _estimate_distance(class_id: int, bbox_h: int,
                           img_h: int) -> float:
        """
        Bbox yüksekliğinden kaba mesafe tahmini.
        Gerçek referans yükseklikleri (piksel @ 10m, 640x384):
          Araç    : ~80px
          Yaya    : ~60px
        """
        if bbox_h <= 0:
            return -1.0

        ref_heights = {
            # class_id: (referans_yükseklik_px, referans_mesafe_m)
            2 : (80,  10.0),   # car
            3 : (60,  10.0),   # motorcycle
            0 : (60,  10.0),   # person
            5 : (100, 10.0),   # bus
            7 : (90,  10.0),   # truck
        }
        ref_h, ref_d = ref_heights.get(class_id, (70, 10.0))
        # d ∝ 1/bbox_h
        dist = ref_d * ref_h / bbox_h
        return float(np.clip(dist, 1.0, 100.0))
