"""
UNet Arka Plan Worker — Hibrit Yaklaşım (MetaDrive)
────────────────────────────────────────────────────
graduation_proj/src_hybrid/perception/unet_worker.py'nin BİREBİR aynısı.
3-sınıflı UNet kullanır (CARLA paritesi):
    0 = Arka Plan
    1 = Yol (Road)
    2 = Şerit Çizgisi (Lane Line)

Çıktı sözleşmesi CARLA worker'la aynı: lane_pixels, cte_px, confidence,
left_fit, right_fit, mask_viz, off_road, lane_width_px.
"""

import threading
import numpy as np
import torch
import cv2
import warnings
from dataclasses import dataclass
from typing import Optional


@dataclass
class UNetResult:
    lane_pixels   : int   = 0
    cte_px        : float = 0.0
    confidence    : float = 0.0
    left_fit      : Optional[np.ndarray] = None
    right_fit     : Optional[np.ndarray] = None
    mask_viz      : Optional[np.ndarray] = None
    off_road      : bool  = False
    lane_width_px : int   = 100


class UNetWorker:
    ROAD_ID         = 1
    LANE_ID         = 2
    MIN_LANE_PIXELS = 80
    MIN_ROAD_RATIO  = 0.15         # CARLA worker ile aynı
    ROI_TOP         = 0.50         # CARLA ile aynı: üst yarı yoksayılır

    EXPECTED_LANE_PIXELS = 800     # 256×256 ROI için kalibre

    # ImageNet normalize (smp encoder bunlarla eğitildi)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model, device,
                 img_w: int = 256, img_h: int = 256,
                 smooth: float = 0.80):
        self.model  = model
        self.device = device
        self.img_w  = img_w
        self.img_h  = img_h
        self.smooth = smooth

        self._input_lock    = threading.Lock()
        self._output_lock   = threading.Lock()
        self._latest_frame  : Optional[np.ndarray] = None
        self._latest_result : Optional[UNetResult]  = None
        self._new_frame     = threading.Event()
        self._running       = False
        self._thread        : Optional[threading.Thread] = None

        self._prev_left_fit  : Optional[np.ndarray] = None
        self._prev_right_fit : Optional[np.ndarray] = None
        # CARLA'da 260 (640px görüntü) → MetaDrive 256'da ~%40
        self._lane_width_px  = int(img_w * 0.40)

    # ── Public ────────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._new_frame.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def push_frame(self, img_rgb: np.ndarray):
        with self._input_lock:
            self._latest_frame = img_rgb
        self._new_frame.set()

    def get_latest(self) -> Optional[UNetResult]:
        with self._output_lock:
            return self._latest_result

    # ── Worker ────────────────────────────────────────────────────────────────

    def _run(self):
        while self._running:
            self._new_frame.wait()
            self._new_frame.clear()
            if not self._running:
                break
            with self._input_lock:
                frame = self._latest_frame
                self._latest_frame = None
            if frame is None:
                continue
            try:
                result = self._infer(frame)
            except Exception as e:
                print(f"[UNetWorker] Hata: {e}")
                continue
            with self._output_lock:
                self._latest_result = result

    def _infer(self, img_rgb: np.ndarray) -> UNetResult:
        if img_rgb.shape[:2] != (self.img_h, self.img_w):
            img_rgb = cv2.resize(img_rgb, (self.img_w, self.img_h))

        inp = img_rgb.astype(np.float32) / 255.0
        inp = (inp - self.MEAN) / self.STD
        inp = inp.transpose(2, 0, 1)
        tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output   = self.model(tensor)
            pred_map = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        del tensor, output

        # ── Görsel (CARLA worker ile aynı: road=gri, lane=beyaz) ──────────
        mask_viz = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)
        mask_viz[pred_map == self.ROAD_ID] = (80, 80, 80)
        mask_viz[pred_map == self.LANE_ID] = (255, 255, 255)

        # ── ROI (CARLA worker'la aynı: üst %50 yoksayılır) ───────────────
        roi_top = int(self.img_h * self.ROI_TOP)

        lane_mask = np.zeros_like(pred_map, dtype=np.uint8)
        lane_mask[roi_top:, :] = (
            pred_map[roi_top:, :] == self.LANE_ID
        ).astype(np.uint8) * 255

        # ── Off-road kontrolü (CARLA ile aynı: road piksel oranı) ─────────
        road_pixels = int(np.sum(
            (pred_map[roi_top:, :] == self.ROAD_ID) |
            (pred_map[roi_top:, :] == self.LANE_ID)
        ))
        roi_area   = (self.img_h - roi_top) * self.img_w
        road_ratio = road_pixels / max(roi_area, 1)
        off_road   = road_ratio < self.MIN_ROAD_RATIO

        lane_pixels = int(np.sum(lane_mask > 0))

        # ── Confidence (lane piksel sayısına göre) ───────────────────────
        confidence = float(np.clip(
            lane_pixels / self.EXPECTED_LANE_PIXELS, 0.0, 1.0
        ))

        # ── Off-road cezası ──────────────────────────────────────────────
        # Eğer yeterli yol (asfalt) pikseli yoksa, gördüğü şeritlere güvenme!
        if off_road:
            confidence *= 0.1

        # ── Sliding-window polinom fit (CARLA worker mantığı) ────────────
        left_fit, right_fit = self._fit_lanes(lane_mask, self.img_w // 2)

        # CARLA ile aynı confidence düzeltmesi
        if left_fit is not None and right_fit is not None:
            confidence = min(1.0, confidence * 1.2)
        elif left_fit is None and right_fit is None:
            confidence *= 0.3

        # EMA
        left_fit  = self._ema(self._prev_left_fit,  left_fit)
        right_fit = self._ema(self._prev_right_fit, right_fit)
        self._prev_left_fit  = left_fit
        self._prev_right_fit = right_fit

        # Şerit genişliği güncelle — sıkı bant (yanlış genişlik öğrenmemek için)
        # Adayı sadece mevcut tahminin ±25%'i içindeyse kabul et.
        if left_fit is not None and right_fit is not None:
            mid_y  = int(self.img_h * 0.70)
            lx     = float(np.polyval(left_fit,  mid_y))
            rx     = float(np.polyval(right_fit, mid_y))
            w_cand = rx - lx
            cur    = self._lane_width_px
            if (cur * 0.75) < w_cand < (cur * 1.25):
                self._lane_width_px = int(0.85 * cur + 0.15 * w_cand)

        cte_px   = self._compute_cte(left_fit, right_fit,
                                     self.img_w, self.img_h)
        mask_viz = self._draw_lanes(mask_viz, left_fit, right_fit, roi_top)

        return UNetResult(
            lane_pixels   = lane_pixels,
            cte_px        = cte_px,
            confidence    = confidence,
            left_fit      = left_fit,
            right_fit     = right_fit,
            mask_viz      = mask_viz,
            off_road      = off_road,
            lane_width_px = self._lane_width_px,
        )

    # ── Anchored sliding window (sağ pencere SOL'a kilitli) ──────────────
    # CARLA worker'da sol/sağ pencereler bağımsız hareket eder. MetaDrive'da
    # yolun dış kenarında çimen/asfalt geçişi UNet tarafından lane gibi
    # algılanabiliyor → sağ pencere oraya kayıyor. Çözüm:
    #   1) Sol pencereyi normal sliding-window ile tara
    #   2) Sol bulunduktan sonra sağ pencereyi `left_x + lane_width_px`
    #      civarına kilitle (geniş kaymasına izin verme)
    #   3) Sağ pencere lock'lu durumda yakındaki gerçek sağ kenar çizgisini
    #      bulur, yolun dış kenarı bu pencereye giremez.
    def _fit_lanes(self, lane_mask, center_x):
        h, w       = lane_mask.shape
        n_windows  = 9
        win_h      = h // n_windows
        margin     = max(20, int(w * 0.12))   # CARLA: 80px @ 640w

        left_x  = center_x - int(w * 0.23)
        right_x = center_x + int(w * 0.23)
        left_pts  = []
        right_pts = []

        # Sağ pencerenin maksimum lateral toleransı (%30 lane genişliği)
        rx_lock_margin = max(15, int(self._lane_width_px * 0.30))

        for i in range(n_windows - 1, -1, -1):
            y_low  = i * win_h
            y_high = (i + 1) * win_h
            mid_y  = (y_low + y_high) // 2

            # --- SOL pencere (serbest sliding) ----------------------------
            xl1 = max(0, left_x - margin)
            xl2 = min(w, left_x + margin)
            win_l = lane_mask[y_low:y_high, xl1:xl2]
            left_found = False
            if win_l.sum() > 50:
                cols = np.where(win_l > 0)[1]
                if len(cols) > 0:
                    left_x = int(np.mean(cols)) + xl1
                    left_pts.append((mid_y, left_x))
                    left_found = True

            # --- SAĞ pencere: SOL'a kilitli ile serbest arasında karar ---
            if left_found:
                # Sol bulundu → sağ aday "left_x + lane_width_px" civarında
                # olmalı. Lock pencere bu beklenti etrafında dar margin.
                rx_expected = left_x + self._lane_width_px
                xr1 = max(0, rx_expected - rx_lock_margin)
                xr2 = min(w, rx_expected + rx_lock_margin)
            else:
                # Sol bulunamadıysa serbest sağ pencere kullan
                xr1 = max(0, right_x - margin)
                xr2 = min(w, right_x + margin)

            win_r = lane_mask[y_low:y_high, xr1:xr2]
            if win_r.sum() > 50:
                cols = np.where(win_r > 0)[1]
                if len(cols) > 0:
                    right_x = int(np.mean(cols)) + xr1
                    right_pts.append((mid_y, right_x))

        left_fit  = self._polyfit(
            np.array([p[0] for p in left_pts]),
            np.array([p[1] for p in left_pts])
        ) if len(left_pts) >= 4 else None

        right_fit = self._polyfit(
            np.array([p[0] for p in right_pts]),
            np.array([p[1] for p in right_pts])
        ) if len(right_pts) >= 4 else None

        return left_fit, right_fit

    # ── CTE: çift-çizgi tutarlılık + sağ-çizgi fallback ─────────────────────
    # CARLA'da sağ-çizgi öncelikli mantığı vardı (sol "çizgi" karşı yön sarı
    # çizgisi olabilirdi). MetaDrive'da sliding-window inset'i sayesinde merkez
    # refüjü görmüyoruz; yerine SAĞ tarafta YOL KENAR ÇİZGİSİ problemi var
    # (rightmost lane'de UNet hem ego-lane sağ kenarını hem yolun dış kenarını
    # tespit ediyor). Bu yüzden:
    #   • Her iki çizgi varsa VE aralarındaki mesafe lane_width × [0.7, 1.4]
    #     içindeyse → ORTALAMA (en sağlam)
    #   • Aralık makul değilse → SOL çizgi + yarım lane (yol kenarı outlier
    #     muhtemelen sağda; sola güvenmek MetaDrive'da güvenli)
    #   • Sadece biri varsa → o + yarım lane
    def _compute_cte(self, left_fit, right_fit, img_w, img_h) -> float:
        center = img_w / 2.0
        ref_y  = int(img_h * 0.70)
        lx = np.polyval(left_fit,  ref_y) if left_fit  is not None else None
        rx = np.polyval(right_fit, ref_y) if right_fit is not None else None

        if lx is not None and rx is not None:
            width = float(rx - lx)
            lw_min = self._lane_width_px * 0.70
            lw_max = self._lane_width_px * 1.40
            if lw_min < width < lw_max:
                lane_center = (lx + rx) / 2.0       # tutarlı → ortalama
            else:
                # rx muhtemelen yol kenarı / başka outlier → lx'e güven
                lane_center = lx + self._lane_width_px / 2.0
        elif rx is not None:
            lane_center = rx - self._lane_width_px / 2.0
        elif lx is not None:
            lane_center = lx + self._lane_width_px / 2.0
        else:
            return 0.0

        return float(lane_center - center)

    def _draw_lanes(self, frame, left_fit, right_fit, roi_top):
        h, w   = frame.shape[:2]
        y_vals = np.linspace(roi_top, h - 1, 60, dtype=int)
        left_pts  = []
        right_pts = []

        for y in y_vals:
            if left_fit is not None:
                x = int(np.clip(np.polyval(left_fit,  y), 0, w - 1))
                left_pts.append((x, y))
            if right_fit is not None:
                x = int(np.clip(np.polyval(right_fit, y), 0, w - 1))
                right_pts.append((x, y))

        if len(left_pts) > 1 and len(right_pts) > 1:
            fill    = np.array(left_pts + list(reversed(right_pts)), np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [fill], (0, 180, 0))
            frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        if len(left_pts) > 1:
            cv2.polylines(frame, [np.array(left_pts)],  False, (0, 0, 220), 2)
        if len(right_pts) > 1:
            cv2.polylines(frame, [np.array(right_pts)], False, (220, 0, 0), 2)

        return frame

    @staticmethod
    def _polyfit(ys, xs, min_pts: int = 4):
        if len(ys) < min_pts:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.polyfit(ys, xs, deg=2)
        except (np.linalg.LinAlgError, ValueError):
            return None

    def _ema(self, old, new):
        if new is None:
            return old
        if old is None:
            return new.copy()
        return self.smooth * old + (1.0 - self.smooth) * new
