"""
Visualizer — MetaDrive Hibrit HUD
──────────────────────────────────
CARLA src_hybrid/utils/visualizer.py ile aynı satır listesi ve renkler.
Sadece "GPS komutu" (LEFT/RIGHT/STRAIGHT) MetaDrive'da yoktur — yerine
navigation hedef yön açısı gösterilir.
"""
import cv2
import numpy as np


class Visualizer:
    FONT   = cv2.FONT_HERSHEY_SIMPLEX
    LINE_H = 22
    MARGIN = 12

    def draw(self, frame: np.ndarray,
             pixel_waypoints: list,
             info: dict) -> np.ndarray:
        out = frame.copy()

        # Waypoint çizgisi
        if len(pixel_waypoints) > 1:
            for i in range(len(pixel_waypoints) - 1):
                cv2.line(out, pixel_waypoints[i], pixel_waypoints[i + 1],
                         (0, 220, 255), 2)
        for pt in pixel_waypoints:
            cv2.circle(out, pt, 4, (0, 255, 80), -1)

        # Bilgi panel
        y = self.LINE_H + 6
        for label, value, color in self._build_rows(info):
            text = f"{label}: {value}"
            (tw, th), _ = cv2.getTextSize(text, self.FONT, 0.50, 1)
            cv2.rectangle(out,
                          (self.MARGIN - 3, y - th - 3),
                          (self.MARGIN + tw + 3, y + 3),
                          (0, 0, 0), -1)
            cv2.putText(out, text,
                        (self.MARGIN, y),
                        self.FONT, 0.50, color, 1, cv2.LINE_AA)
            y += self.LINE_H

        return out

    @staticmethod
    def _build_rows(info: dict):
        GREEN  = (80,  220,  80)
        YELLOW = (0,   220, 220)
        RED    = (60,   60, 220)
        WHITE  = (200, 200, 200)
        CYAN   = (220, 200,   0)

        mode = info.get("mode", "—")
        mode_color = RED if "JUNCTION" in mode else GREEN

        obs_state = info.get("obstacle", "CRUISING")
        if   obs_state == "STOPPED" : obs_color = RED
        elif obs_state == "SLOWING" : obs_color = YELLOW
        elif obs_state == "RESUMING": obs_color = CYAN
        else                        : obs_color = GREEN

        tlight = info.get("tlight", "NONE")
        if   tlight == "RED"    : tl_color = RED
        elif tlight == "YELLOW" : tl_color = YELLOW
        elif tlight == "GREEN"  : tl_color = GREEN
        else                    : tl_color = WHITE

        rows = [
            ("Nav",       info.get("nav_dir", "—"),                       CYAN),
            ("Mode",      mode,                                       mode_color),
            ("CTE",       f"{info.get('cte', 0.0):+.2f} m",              YELLOW),
            ("Heading",   f"{np.degrees(info.get('heading', 0.0)):+.1f} deg", YELLOW),
            ("Steer",     f"{info.get('steer', 0.0):+.3f}",               YELLOW),
            ("Throttle",  f"{info.get('throttle', 0.0):.2f}",              WHITE),
            ("Brake",     f"{info.get('brake', 0.0):.2f}",                 WHITE),
            ("Speed",     f"{info.get('speed', 0.0):.1f} m/s",             WHITE),
            ("Target",    f"{info.get('target_speed', 0.0):.1f} m/s",      WHITE),
            ("Curvature", f"{info.get('curvature', 9999.0):.0f} m",        WHITE),
            ("Obstacle",  obs_state,                                   obs_color),
            ("Nearest",   info.get("closest", "—"),                        WHITE),
            ("Light",     tlight,                                       tl_color),
            ("Conf",      f"{info.get('conf', 0.0):.2f}",                  WHITE),
            ("Alpha",     f"{info.get('alpha', 0.0):.2f}",                 WHITE),
            ("YOLO",      info.get("yolo", "—"),                            WHITE),
        ]

        if info.get("off_road"):
            rows.append(("! OFF-ROAD", "", RED))

        return rows
