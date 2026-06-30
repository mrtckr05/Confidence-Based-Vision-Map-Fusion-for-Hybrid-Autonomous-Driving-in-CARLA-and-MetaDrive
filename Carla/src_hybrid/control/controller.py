"""
Kontrolcü
──────────
Yanal  : Stanley (CTE + heading_error → steer)
Boylamasına: PID  (hız hatası → throttle/brake)

CTE kaynağı dışarıdan gelir (UNet veya MAP),
kontrolcü kaynağı bilmez.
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
        self._integral = 0.0; self._prev_error = 0.0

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

        self.speed_straight = 11.1    # m/s düz yol 11.1 m/s (40 km/h) 7.5 m/s (27 km/h) old
        self.speed_curve    = 5.5    # m/s viraj 5.5 m/s (20 km/h) 3.0 m/s (11 km/h) old
        self.curve_thresh   = 20.0   # metre — bu altı keskin viraj

    def reset(self):
        self.long_pid.reset()

    def get_control(self, cte: float, heading_error: float,
                    speed_mps: float, curvature_radius: float,
                    dt: float) -> tuple:
        """
        Dönüş: (steer, throttle, brake)
        """
        steer = self.stanley.compute(cte, heading_error, speed_mps)

        # Hedef hız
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
