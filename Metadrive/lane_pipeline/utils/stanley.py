"""
Stanley Controller - şerit takibi için lateral kontrol.

Formül:
    delta = heading_error + arctan(k * cte / (k_soft + v))

- heading_error: şerit teğeti ile araç ekseni arasındaki açı (rad)
- cte: cross track error (metre)
- v: hız (m/s)
- k: kazanç (tipik 0.5 - 2.5)
- k_soft: düşük hızda patlamayı önler
"""
import numpy as np


class HybridLateralController:
    """
    UNet şerit tespiti + MetaDrive navigation fusion.

    Mantık:
        - Şerit güveni yüksek + heading küçük → şerit takip ağırlıklı
        - Şerit güveni düşük (kavşak vb.)    → navigation ağırlıklı
        - İkisi büyük çelişiyorsa            → navigation güvenilir, ona ağırlık ver
    """

    def __init__(self, k_lane=0.4, k_nav=1.2, k_soft=2.5, max_steer=0.4,
                 alpha_filter=0.4):
        self.k_lane = k_lane          # şerit kontrolör kazancı
        self.k_nav = k_nav            # navigation kazancı (heading bazlı)
        self.k_soft = k_soft
        self.max_steer = max_steer
        self.alpha = alpha_filter
        self.last_steer = 0.0

    def compute_steer(self, lane_cte_m, lane_heading, nav_heading,
                       lane_conf, velocity_ms):
        """
        Yeni mantık (additive, ortalama değil):
          - Şerit güveni varsa: Stanley = lane heading + CTE düzeltmesi (TAM çalış)
          - Şerit kayıpsa: nav heading kullan (kavşak fallback)
          - Şerit varken nav'ı SADECE küçük bir bias olarak ekle (yüksek kazançla
            şerit kontrolünü ezmesin)
        """
        v_safe = max(velocity_ms, 0.1)

        # --- Şerit kontrol terimi (mevcut Stanley) ---
        if lane_cte_m is not None and lane_heading is not None and lane_conf > 0.3:
            cte_term = np.arctan2(self.k_lane * lane_cte_m, self.k_soft + v_safe)
            lane_steer_rad = lane_heading + cte_term
            lane_available = True
        else:
            lane_steer_rad = 0.0
            lane_available = False

        # --- Karar ---
        if lane_available:
            # Şerit güvenilir → şu an gördüğümüze sürüyoruz
            # Nav sadece çok küçük bias olarak (uzun vadeli yön bilgisi)
            NAV_BIAS_GAIN = 0.15
            steer_rad = lane_steer_rad + NAV_BIAS_GAIN * nav_heading
            w_lane, w_nav = 0.85, 0.15
        else:
            # Şerit kayıp (kavşak, oklüzyon vb.) → nav devraya
            steer_rad = self.k_nav * nav_heading
            w_lane, w_nav = 0.0, 1.0

        # MetaDrive konvansiyonu (steer > 0 = sol)
        steer_norm = -steer_rad / (np.pi / 4)
        steer_norm = float(np.clip(steer_norm, -self.max_steer, self.max_steer))

        steer_filtered = self.alpha * steer_norm + (1 - self.alpha) * self.last_steer
        self.last_steer = steer_filtered
        return steer_filtered, w_lane, w_nav

    def reset(self):
        self.last_steer = 0.0


class StanleyController:
    def __init__(self, k=1.0, k_soft=1.0, max_steer=0.7):
        """
        Args:
            k: CTE kazancı. Yüksek = agresif düzeltme.
            k_soft: yumuşatma sabiti (m/s).
            max_steer: maksimum direksiyon [-1, 1] normalize edilmiş.
        """
        self.k = k
        self.k_soft = k_soft
        self.max_steer = max_steer
        self.last_steer = 0.0

    def compute_steer(self, cte_meters, heading_error_rad, velocity_ms):
        """
        Direksiyon komutu hesapla.

        Returns:
            steer: [-max_steer, max_steer] aralığında.
        """
        # Düşük hızda patlamayı önle
        v_safe = max(velocity_ms, 0.1)

        # Stanley denklemi
        cte_term = np.arctan2(self.k * cte_meters, self.k_soft + v_safe)
        steer_rad = heading_error_rad + cte_term

        # Radyandan normalize değere (MetaDrive [-1, 1] bekler,
        # max ~40 derece direksiyona karşılık gelir)
        # NOT: MetaDrive konvansiyonu → steer > 0 = SOL dönüş.
        # Bizim CTE > 0 = şerit merkezi sağda → araç SAĞA dönmeli → işaret tersine.
        steer_norm = -steer_rad / (np.pi / 4)

        # Sınırla
        steer_norm = np.clip(steer_norm, -self.max_steer, self.max_steer)

        # Düşük geçiş filtresi (titremeyi azaltır)
        # alpha küçüldükçe daha yumuşak ama gecikmeli
        alpha = 0.4
        steer_filtered = alpha * steer_norm + (1 - alpha) * self.last_steer
        self.last_steer = steer_filtered

        return float(steer_filtered)

    def reset(self):
        self.last_steer = 0.0


class SpeedController:
    """Basit PID hız kontrolü"""
    def __init__(self, target_speed=8.0, kp=0.5, ki=0.01, kd=0.1):
        self.target = target_speed
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.prev_err = 0.0

    def compute_throttle(self, current_speed, dt=0.05):
        err = self.target - current_speed
        self.integral += err * dt
        self.integral = np.clip(self.integral, -10, 10)  # anti-windup
        derivative = (err - self.prev_err) / dt
        self.prev_err = err

        out = self.kp * err + self.ki * self.integral + self.kd * derivative
        return float(np.clip(out, -1.0, 1.0))

    def reset(self):
        self.integral = 0.0
        self.prev_err = 0.0