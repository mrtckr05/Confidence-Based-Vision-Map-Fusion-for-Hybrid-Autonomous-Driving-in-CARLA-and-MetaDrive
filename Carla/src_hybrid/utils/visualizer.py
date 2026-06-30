import cv2
import numpy as np


class Visualizer:
    """
    Kamera görüntüsü veya segmentasyon maskesi üzerine:
      - CARLA haritasından gelen waypoint'leri nokta + çizgi olarak çizer
      - Bilgi metinlerini düzenli sütun halinde gösterir
      - Durum ikonları (mod, uyarı) ekler
    """

    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    LINE_H     = 28    # satır yüksekliği (piksel)
    MARGIN     = 18    # sol kenar boşluğu

    def draw(self, frame: np.ndarray,
             pixel_waypoints: list,
             info: dict) -> np.ndarray:
        """
        frame            : Görüntü (BGR, HxWx3).
        pixel_waypoints  : MapPlanner.waypoints_to_image() çıktısı [(px,py),...].
        info             : Ekrana yazılacak bilgiler dict'i.
        """
        out = frame.copy()

        # ── Waypoint çizgisi ──────────────────────────────────────────────────
        if len(pixel_waypoints) > 1:
            for i in range(len(pixel_waypoints) - 1):
                cv2.line(out,
                         pixel_waypoints[i],
                         pixel_waypoints[i + 1],
                         (0, 220, 255), 2)
        for pt in pixel_waypoints:
            cv2.circle(out, pt, 5, (0, 255, 80), -1)

        # ── Bilgi metinleri ───────────────────────────────────────────────────
        y = self.LINE_H + 8
        for label, value, color in self._build_rows(info):
            text = f"{label}: {value}"
            # Yarı saydam arka plan şeridi
            (tw, th), _ = cv2.getTextSize(text, self.FONT, 0.60, 1)
            cv2.rectangle(out,
                          (self.MARGIN - 4, y - th - 4),
                          (self.MARGIN + tw + 4, y + 4),
                          (0, 0, 0), -1)
            cv2.putText(out, text,
                        (self.MARGIN, y),
                        self.FONT, 0.60, color, 2)
            y += self.LINE_H

        return out

    # ── Satır listesi ─────────────────────────────────────────────────────────
    @staticmethod
    def _build_rows(info: dict):
        """
        Her eleman: (label, value_str, bgr_color)
        info anahtarları: command, mode, steer, throttle, brake,
                          speed, target_speed, curvature, cte, heading,
                          off_road, obstacle, closest, tlight
        """
        GREEN  = (80,  220,  80)
        YELLOW = (0,   220, 220)
        RED    = (60,   60, 220)
        WHITE  = (200, 200, 200)
        CYAN   = (220, 200,   0)

        cmd  = info.get("command", "—")
        mode = info.get("mode",    "—")

        mode_color = RED if "JUNCTION" in mode else GREEN

        # Obstacle state renklendirme
        obs_state = info.get("obstacle", "CRUISING")
        if obs_state == "STOPPED":
            obs_color = RED
        elif obs_state == "SLOWING":
            obs_color = YELLOW
        elif obs_state == "RESUMING":
            obs_color = CYAN
        else:
            obs_color = GREEN

        # Trafik ışığı renklendirme
        tlight = info.get("tlight", "NONE")
        if tlight == "RED":
            tl_color = RED
        elif tlight == "YELLOW":
            tl_color = YELLOW
        elif tlight == "GREEN":
            tl_color = GREEN
        else:
            tl_color = WHITE

        rows = [
            ("GPS",       cmd,                                        CYAN),
            ("Mode",      mode,                                  mode_color),
            ("CTE",       f"{info.get('cte', 0.0):+.2f} m",         YELLOW),
            ("Heading",   f"{np.degrees(info.get('heading', 0.0)):+.1f} deg", YELLOW),
            ("Steer",     f"{info.get('steer', 0.0):+.3f}",          YELLOW),
            ("Throttle",  f"{info.get('throttle', 0.0):.2f}",        WHITE),
            ("Brake",     f"{info.get('brake', 0.0):.2f}",           WHITE),
            ("Speed",     f"{info.get('speed', 0.0):.1f} m/s",       WHITE),
            ("Target",    f"{info.get('target_speed', 0.0):.1f} m/s",WHITE),
            ("Curvature", f"{info.get('curvature', 9999.0):.0f} m",  WHITE),
            ("Obstacle",  obs_state,                             obs_color),
            ("Nearest",   info.get("closest", "—"),                   WHITE),
            ("Light",     tlight,                                tl_color),
        ]

        if info.get("off_road"):
            rows.append(("! OFF-ROAD", "", RED))

        return rows