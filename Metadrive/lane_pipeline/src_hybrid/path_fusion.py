"""
Path Fusion — Hibrit Yaklaşım (MetaDrive)
──────────────────────────────────────────
UNet vision ve harita (MetaDrive navigation) kaynaklı CTE/heading'i
confidence ağırlıklı birleştirir.

CARLA src_hybrid/path_fusion.py ile birebir mantık — sadece "kavşak"
kavramı MetaDrive tarafında "yakında lane değişimi / navigation lookahead
güvensiz" olarak ele alınır (main.py belirler, modüle bool olarak gelir).

    fused_cte     = α · cte_vision + (1-α) · cte_map
    fused_heading = α · heading_vision + (1-α) · heading_map

α (alpha) hesabı:
    confidence yüksek → α ~ 0.85 (UNet vision baskın)
    confidence düşük  → α ~ 0.15 (harita baskın)
    kavşakta          → α = 0.0  (saf harita)
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class FusionResult:
    cte           : float
    heading_error : float
    alpha         : float
    source        : str          # "VISION" | "FUSION" | "MAP"


class PathFusion:
    ALPHA_MIN  = 0.15
    ALPHA_MAX  = 0.85
    CONF_FLOOR = 0.15
    CONF_CEIL  = 0.80

    ALPHA_SMOOTH = 0.5
    CTE_CLIP_M   = 1.8

    def __init__(self):
        self._prev_alpha  = 0.0
        self._prev_cte    = 0.0
        self._cte_lowpass = 0.0
        self.CTE_LOWPASS  = 0.6

    def reset(self):
        self._prev_alpha  = 0.0
        self._prev_cte    = 0.0
        self._cte_lowpass = 0.0

    def compute_alpha(self, vision_confidence: float,
                      is_intersection: bool) -> float:
        if is_intersection:
            return 0.0

        if vision_confidence < self.CONF_FLOOR:
            raw_alpha = self.ALPHA_MIN
        elif vision_confidence > self.CONF_CEIL:
            raw_alpha = self.ALPHA_MAX
        else:
            t = ((vision_confidence - self.CONF_FLOOR) /
                 (self.CONF_CEIL - self.CONF_FLOOR))
            raw_alpha = self.ALPHA_MIN + t * (self.ALPHA_MAX - self.ALPHA_MIN)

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

        if cte_vision is None or vision_confidence < 0.05:
            alpha = 0.0
        else:
            alpha = self.compute_alpha(vision_confidence, is_intersection)

        cte_v     = cte_vision     if cte_vision     is not None else cte_map
        heading_v = heading_vision if heading_vision is not None else heading_map

        fused_cte     = alpha * cte_v     + (1 - alpha) * cte_map
        fused_heading = alpha * heading_v + (1 - alpha) * heading_map

        fused_cte = float(np.clip(fused_cte, -self.CTE_CLIP_M, self.CTE_CLIP_M))

        fused_cte = (self.CTE_LOWPASS * self._cte_lowpass +
                     (1 - self.CTE_LOWPASS) * fused_cte)
        self._cte_lowpass = fused_cte
        self._prev_cte    = fused_cte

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
