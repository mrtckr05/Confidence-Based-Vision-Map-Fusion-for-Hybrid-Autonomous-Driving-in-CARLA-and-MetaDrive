"""
Path Fusion — Hibrit Yaklaşım
──────────────────────────────
UNet vision ve harita kaynaklı CTE/heading'i confidence ağırlıklı birleştirir.

Mimari:
    fused_cte     = α · cte_vision + (1-α) · cte_map
    fused_heading = α · heading_vision + (1-α) · heading_map

α (alpha) hesabı:
    confidence yüksek → α ~ 0.85 (UNet vision baskın)
    confidence düşük  → α ~ 0.15 (harita baskın)
    kavşakta          → α = 0.0  (saf harita)

Bu yapı gerçek otonom sistemlerdeki vision + map prior fusion mimarisinin
basitleştirilmiş bir uygulamasıdır.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class FusionResult:
    cte           : float    # metre
    heading_error : float    # radyan
    alpha         : float    # vision ağırlığı (0-1)
    source        : str      # "VISION", "FUSION", "MAP"


class PathFusion:
    """
    Confidence-based weighted fusion.
    UNet vision + map girdileri yumuşak şekilde karıştırır.
    """

    # Confidence'a göre alpha haritalama
    ALPHA_MIN = 0.15      # vision çok belirsizken bile küçük katkı
    ALPHA_MAX = 0.85      # vision net olduğunda harita prior'ı tamamen kaybetme
    CONF_FLOOR = 0.15     # bunun altı → alpha 0'a yakın
    CONF_CEIL  = 0.80     # bunun üstü → alpha max

    # Yumuşatma — alpha'nın frame frame zıplamasını engeller
    ALPHA_SMOOTH = 0.5    # 0=anlık, 1=hiç değişme

    # CTE limitleri (metre cinsinden makul aralık)
    CTE_CLIP_M = 1.8

    def __init__(self):
        self._prev_alpha = 0.0
        self._prev_cte   = 0.0
        self._cte_lowpass = 0.0
        self.CTE_LOWPASS = 0.6   # 0=anlık, 1=hiç güncelleme

    def reset(self):
        self._prev_alpha = 0.0
        self._prev_cte   = 0.0
        self._cte_lowpass = 0.0

    def compute_alpha(self, vision_confidence: float,
                      is_intersection: bool) -> float:
        """
        Vision confidence + bağlam → alpha.
        Kavşakta vision'a güvenme.
        """
        if is_intersection:
            return 0.0

        if vision_confidence < self.CONF_FLOOR:
            raw_alpha = self.ALPHA_MIN
        elif vision_confidence > self.CONF_CEIL:
            raw_alpha = self.ALPHA_MAX
        else:
            # Lineer interpolasyon
            t = ((vision_confidence - self.CONF_FLOOR) /
                 (self.CONF_CEIL - self.CONF_FLOOR))
            raw_alpha = self.ALPHA_MIN + t * (self.ALPHA_MAX - self.ALPHA_MIN)

        # EMA yumuşatma
        smoothed = (self.ALPHA_SMOOTH * self._prev_alpha +
                    (1 - self.ALPHA_SMOOTH) * raw_alpha)
        self._prev_alpha = smoothed
        return smoothed

    def fuse(self,
             cte_vision     : float,
             heading_vision : float,
             cte_map        : float,
             heading_map    : float,
             vision_confidence: float,
             is_intersection: bool = False) -> FusionResult:
        """
        Tüm girdileri birleştirir.

        cte_vision/heading_vision: None olabilir (vision tespit edemediğinde)
        """
        # Vision yoksa direkt harita
        if cte_vision is None or vision_confidence < 0.05:
            alpha = 0.0
        else:
            alpha = self.compute_alpha(vision_confidence, is_intersection)

        # Vision değerleri None ise harita değerini kullan
        cte_v     = cte_vision     if cte_vision     is not None else cte_map
        heading_v = heading_vision if heading_vision is not None else heading_map

        # Weighted blend
        fused_cte     = alpha * cte_v     + (1 - alpha) * cte_map
        fused_heading = alpha * heading_v + (1 - alpha) * heading_map

        # CTE limit
        fused_cte = float(np.clip(fused_cte, -self.CTE_CLIP_M, self.CTE_CLIP_M))

        # Low-pass filter — gürültüyü temizle
        fused_cte = (self.CTE_LOWPASS * self._cte_lowpass +
                     (1 - self.CTE_LOWPASS) * fused_cte)
        self._cte_lowpass = fused_cte
        self._prev_cte    = fused_cte

        # Etiket
        if alpha > 0.6:
            source = "VISION"
        elif alpha < 0.05:
            source = "MAP"
        else:
            source = "FUSION"

        return FusionResult(
            cte           = fused_cte,
            heading_error = fused_heading,
            alpha         = alpha,
            source        = source,
        )
