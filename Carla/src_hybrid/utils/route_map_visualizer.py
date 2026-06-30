import cv2
import numpy as np


class RouteMapVisualizer:
    """Render a small bird's-eye route window using GlobalRoutePlanner output."""

    def __init__(self,
                 window_name: str = "Mini Route Map",
                 width: int = 420,
                 height: int = 420,
                 margin: int = 24):
        self.window_name = window_name
        self.width = width
        self.height = height
        self.margin = margin

        self._base = np.zeros((height, width, 3), dtype=np.uint8)
        self._scale = 1.0
        self._min_x = 0.0
        self._min_y = 0.0
        self._points_px = []
        self._start_px = (0, 0)
        self._goal_px = (0, 0)

    def build(self, route_trace: list, start_location, goal_location) -> None:
        """Build static route canvas from (waypoint, RoadOption) trace."""
        world_points = []
        for wp, _ in route_trace:
            loc = wp.transform.location
            world_points.append((float(loc.x), float(loc.y)))

        if len(world_points) < 2:
            self._base = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            return

        xs = [p[0] for p in world_points]
        ys = [p[1] for p in world_points]
        self._min_x, max_x = min(xs), max(xs)
        self._min_y, max_y = min(ys), max(ys)

        span_x = max(max_x - self._min_x, 1.0)
        span_y = max(max_y - self._min_y, 1.0)
        usable_w = max(1, self.width - 2 * self.margin)
        usable_h = max(1, self.height - 2 * self.margin)
        self._scale = min(usable_w / span_x, usable_h / span_y)

        self._base = np.full((self.height, self.width, 3), (28, 28, 28), dtype=np.uint8)
        self._draw_grid(self._base)

        self._points_px = [self._world_to_pixel(x, y) for x, y in world_points]
        if len(self._points_px) > 1:
            cv2.polylines(
                self._base,
                [np.array(self._points_px, dtype=np.int32)],
                False,
                (0, 220, 255),
                2,
                lineType=cv2.LINE_AA,
            )

        self._start_px = self._world_to_pixel(start_location.x, start_location.y)
        self._goal_px = self._world_to_pixel(goal_location.x, goal_location.y)

        cv2.circle(self._base, self._start_px, 5, (0, 200, 0), -1)
        cv2.circle(self._base, self._goal_px, 6, (0, 0, 220), -1)

        cv2.putText(self._base, "S: Start", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
        cv2.putText(self._base, "G: Goal", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)

    def render(self, vehicle_location):
        """Return a frame with static route and current ego marker."""
        out = self._base.copy()
        if out.size == 0:
            return out

        ego_px = self._world_to_pixel(vehicle_location.x, vehicle_location.y)
        cv2.circle(out, ego_px, 5, (255, 255, 255), -1)
        cv2.circle(out, ego_px, 8, (255, 255, 255), 1)
        cv2.putText(out, "EGO", (ego_px[0] + 6, ego_px[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        return out

    def _world_to_pixel(self, x: float, y: float):
        px = int((x - self._min_x) * self._scale) + self.margin
        py = int((y - self._min_y) * self._scale) + self.margin
        py = self.height - py

        px = int(np.clip(px, 0, self.width - 1))
        py = int(np.clip(py, 0, self.height - 1))
        return px, py

    def _draw_grid(self, frame: np.ndarray) -> None:
        step = 42
        for x in range(0, self.width, step):
            cv2.line(frame, (x, 0), (x, self.height), (40, 40, 40), 1)
        for y in range(0, self.height, step):
            cv2.line(frame, (0, y), (self.width, y), (40, 40, 40), 1)
