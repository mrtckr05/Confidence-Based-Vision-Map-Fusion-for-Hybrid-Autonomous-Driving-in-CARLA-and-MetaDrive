"""
UNet Arka Plan Worker — Hibrit Yaklaşım
────────────────────────────────────────
RGB kamera görüntüsünden şerit tespiti yapar.
Ana döngüyü bloklamaz (ayrı thread).

3-sınıflı UNet kullanır:
    0 = Arka Plan
    1 = Yol (Road + Ground)
    2 = Şerit Çizgisi (RoadLine)

Çıktı (UNetResult):
    lane_pixels   : Toplam şerit pikseli sayısı
    cte_px        : Piksel cinsinden CTE (+ sağda, - solda)
    confidence    : Şerit tespiti güven skoru (0.0–1.0)
    left_fit      : Sol şerit polinomu veya None
    right_fit     : Sağ şerit polinomu veya None
    mask_viz      : Renklendirilmiş görsel
    off_road      : Yeterli yol pikseli yok
    lane_width_px : Son güvenilir şerit genişliği
"""

import threading
import numpy as np
import torch
import cv2
from dataclasses import dataclass
from typing import Optional


@dataclass
class UNetResult:
    lane_pixels   : int   = 0
    cte_px        : float = 0.0
    confidence    : float = 0.0      # PathFusion için güven skoru
    left_fit      : Optional[np.ndarray] = None
    right_fit     : Optional[np.ndarray] = None
    mask_viz      : Optional[np.ndarray] = None
    off_road      : bool  = False
    lane_width_px : int   = 260


class UNetWorker:
    ROAD_ID         = 1
    LANE_ID         = 2
    MIN_LANE_PIXELS = 200
    MIN_ROAD_RATIO  = 0.15
    ROI_TOP         = 0.50    # üst %50 yoksayılır

    # Confidence hesabı için beklenen şerit pikseli miktarı.
    # Yaklaşık iki şerit çizgisinin ROI'deki toplam piksel alanı.
    EXPECTED_LANE_PIXELS = 1200

    def __init__(self, model, device,
                 img_w: int = 640, img_h: int = 384,
                 smooth: float = 0.60):
        self.model   = model
        self.device  = device
        self.img_w   = img_w
        self.img_h   = img_h
        self.smooth  = smooth

        self._input_lock    = threading.Lock()
        self._output_lock   = threading.Lock()
        self._latest_frame  : Optional[np.ndarray] = None
        self._latest_result : Optional[UNetResult]  = None
        self._new_frame     = threading.Event()
        self._running       = False
        self._thread        : Optional[threading.Thread] = None

        self._prev_left_fit  : Optional[np.ndarray] = None
        self._prev_right_fit : Optional[np.ndarray] = None
        self._lane_width_px  = 260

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

    def push_frame(self, img_bgra: np.ndarray):
        with self._input_lock:
            self._latest_frame = img_bgra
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

    def _infer(self, img_array: np.ndarray) -> UNetResult:
        # Ön işleme
        img    = img_array[:, :, :3]                       # BGRA → BGR
        img    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # BGR → RGB (eğitimle uyumlu)
        img    = cv2.resize(img, (self.img_w, self.img_h))
        inp    = img.astype(np.float32) / 255.0
        inp    = inp.transpose(2, 0, 1)
        tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output   = self.model(tensor)
            pred_map = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        del tensor, output

        # Görsel
        mask_viz = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)
        mask_viz[pred_map == self.ROAD_ID] = (80,  80,  80)
        mask_viz[pred_map == self.LANE_ID] = (255, 255, 255)

        # ROI
        roi_top = int(self.img_h * self.ROI_TOP)

        lane_mask = np.zeros_like(pred_map, dtype=np.uint8)
        lane_mask[roi_top:, :] = (
            pred_map[roi_top:, :] == self.LANE_ID
        ).astype(np.uint8) * 255

        # ── Sarı çizgi filtresi ──────────────────────────────────────────
        # Orijinal RGB'den sarı pikselleri tespit et ve lane mask'tan çıkar.
        # Sarı bölge çizgisi: R>150, G>150, B<100 (RGB formatında)
        r_ch = img[:, :, 0]
        g_ch = img[:, :, 1]
        b_ch = img[:, :, 2]
        yellow_mask = (r_ch > 150) & (g_ch > 150) & (b_ch < 100)
        lane_mask[yellow_mask] = 0
        # ─────────────────────────────────────────────────────────────────

        road_pixels = int(np.sum(
            (pred_map[roi_top:, :] == self.ROAD_ID) |
            (pred_map[roi_top:, :] == self.LANE_ID)
        ))
        roi_area   = (self.img_h - roi_top) * self.img_w
        road_ratio = road_pixels / max(roi_area, 1)
        off_road   = road_ratio < self.MIN_ROAD_RATIO

        lane_pixels = int(np.sum(lane_mask > 0))

        # Confidence: şerit pikseli sayısına göre 0.0–1.0 arası
        confidence = float(np.clip(
            lane_pixels / self.EXPECTED_LANE_PIXELS, 0.0, 1.0
        ))

        # Polinom fit
        left_fit, right_fit = self._fit_lanes(lane_mask, self.img_w // 2)

        # İki şerit de bulunduysa confidence artır
        if left_fit is not None and right_fit is not None:
            confidence = min(1.0, confidence * 1.2)
        elif left_fit is None and right_fit is None:
            confidence *= 0.3

        # EMA
        left_fit  = self._ema(self._prev_left_fit,  left_fit)
        right_fit = self._ema(self._prev_right_fit, right_fit)
        self._prev_left_fit  = left_fit
        self._prev_right_fit = right_fit

        # Şerit genişliği güncelle
        if left_fit is not None and right_fit is not None:
            mid_y  = int(self.img_h * 0.70)
            lx     = np.polyval(left_fit,  mid_y)
            rx     = np.polyval(right_fit, mid_y)
            w_cand = rx - lx
            if 150 < w_cand < 380:  # Makul şerit genişliği aralığı
                self._lane_width_px = int(
                    0.8 * self._lane_width_px + 0.2 * w_cand
                )

        cte_px = self._compute_cte(left_fit, right_fit,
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

    # ── Yardımcı ──────────────────────────────────────────────────────────────

    def _fit_lanes(self, lane_mask, center_x):
        h, w       = lane_mask.shape
        n_windows  = 9
        win_h      = h // n_windows
        margin     = 80

        left_x  = center_x - 150
        right_x = center_x + 150
        left_pts  = []
        right_pts = []

        for i in range(n_windows - 1, -1, -1):
            y_low  = i * win_h
            y_high = (i + 1) * win_h
            mid_y  = (y_low + y_high) // 2

            # Sol pencere
            xl1 = max(0, left_x - margin)
            xl2 = min(w, left_x + margin)
            win_l = lane_mask[y_low:y_high, xl1:xl2]
            if win_l.sum() > 50:
                cols   = np.where(win_l > 0)[1]
                left_x = int(np.mean(cols)) + xl1
                left_pts.append((mid_y, left_x))

            # Sağ pencere
            xr1 = max(0, right_x - margin)
            xr2 = min(w, right_x + margin)
            win_r = lane_mask[y_low:y_high, xr1:xr2]
            if win_r.sum() > 50:
                cols    = np.where(win_r > 0)[1]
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

    def _compute_cte(self, left_fit, right_fit, img_w, img_h) -> float:
        """
        Sağ şerit çizgisi öncelikli CTE hesabı.

        Neden sol+sağ ortalaması kullanmıyoruz:
          Sol "şerit çizgisi" aslında karşı yönün sarı bölge çizgisi olabilir.
          İkisinin ortası → araç orta çizgiye kayar → karşıdan gelene çarpar.

        Sağ çizgi her zaman kendi şeridimizin sağ sınırıdır.
        Şerit merkezi = sağ çizgi - yarım şerit genişliği.
        """
        center = img_w / 2.0
        ref_y  = int(img_h * 0.70)

        lx = np.polyval(left_fit,  ref_y) if left_fit  is not None else None
        rx = np.polyval(right_fit, ref_y) if right_fit is not None else None

        if rx is not None:
            # Sağ çizgi öncelikli — sarı çizgi sorununu çözer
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

        if len(left_pts)  > 1:
            cv2.polylines(frame, [np.array(left_pts)],  False, (0, 0, 220), 2)
        if len(right_pts) > 1:
            cv2.polylines(frame, [np.array(right_pts)], False, (220, 0, 0), 2)

        return frame

    @staticmethod
    def _polyfit(ys, xs, min_pts: int = 40):
        if len(ys) < min_pts:
            return None
        try:
            return np.polyfit(ys, xs, deg=2)
        except np.linalg.LinAlgError:
            return None

    def _ema(self, old, new):
        if new is None:
            return old
        if old is None:
            return new.copy() if new is not None else None
        return self.smooth * old + (1.0 - self.smooth) * new
