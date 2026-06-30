"""
Kontrolcü — MetaDrive Hibrit
─────────────────────────────
Yanal       : Stanley (CTE + heading_error → steer)
Boylamasına : PID  (hız hatası → throttle/brake)

CARLA src_hybrid/control/controller.py ile birebir mantık.
Tek fark: MetaDrive aksiyon konvansiyonu [steer, throttle] şeklindedir
ve steer > 0 = SOL dönüş. CARLA'da steer > 0 = SAĞ dönüş.
MetaDrive policy katmanında main.py işareti tersine çevirir, böylece
kontrol matematiği identic kalır (CTE > 0 = lane center sağda → araç sağa
dönmeli).

Aksiyon paketi: VehicleController.get_control(...) → (steer, throttle, brake)
main.py MetaDrive'a [-steer, throttle - brake] olarak iletir.
"""
import numpy as np


class StanleyController:
    def __init__(self, k: float = 0.6, ks: float = 1.5,
                 max_steer_rad: float = 0.70):
        self.k         = k
        self.ks        = ks
        self.max_steer = max_steer_rad

    def compute(self, cte: float, heading_error: float,
                speed_mps: float) -> float:
        stanley_term = np.arctan2(self.k * cte, speed_mps + self.ks)
        steer_rad    = heading_error + stanley_term
        steer_rad    = (steer_rad + np.pi) % (2 * np.pi) - np.pi
        return float(np.clip(steer_rad / self.max_steer, -1.0, 1.0))


class PIDLongitudinal:
    def __init__(self, Kp=0.30, Ki=0.02, Kd=0.05):
        self.Kp = Kp; self.Ki = Ki; self.Kd = Kd
        self._integral   = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral   = 0.0
        self._prev_error = 0.0

    def step(self, error: float, dt: float) -> float:
        self._integral  += error * dt
        self._integral   = float(np.clip(self._integral, -5.0, 5.0))
        derivative       = (error - self._prev_error) / max(dt, 1e-6)
        out              = (self.Kp * error +
                            self.Ki * self._integral +
                            self.Kd * derivative)
        self._prev_error = error
        return float(np.clip(out, -1.0, 1.0))


class VehicleController:
    def __init__(self):
        self.stanley  = StanleyController(k=0.5, ks=2.0, max_steer_rad=0.55)
        self.long_pid = PIDLongitudinal(Kp=0.30, Ki=0.02, Kd=0.05)

        # MetaDrive default aracı daha hafiftir — biraz daha düşük hız hedefi
        self.speed_straight = 9.5    # m/s düz (~34 km/h)
        self.speed_curve    = 4.5    # m/s viraj (~16 km/h)
        self.curve_thresh   = 20.0   # m — bu altı viraj sayılır

    def reset(self):
        self.long_pid.reset()

    def get_control(self, cte: float, heading_error: float,
                    speed_mps: float, curvature_radius: float,
                    dt: float) -> tuple:
        steer = self.stanley.compute(cte, heading_error, speed_mps)

        # Hedef hız (eğriliğe göre)
        if curvature_radius < self.curve_thresh:
            target_v = self.speed_curve
        else:
            sf       = 1.0 - abs(steer) * 0.4
            target_v = (self.speed_straight * sf +
                        self.speed_curve * (1.0 - sf))

        pid_out = self.long_pid.step(target_v - speed_mps, dt)

        if pid_out >= 0:
            throttle = float(np.clip(pid_out, 0.0, 0.75))
            brake    = 0.0
        else:
            throttle = 0.0
            brake    = float(np.clip(-pid_out * 0.6, 0.0, 1.0))

        return steer, throttle, brake
