from __future__ import annotations
from collections import deque
import math
import cv2
import numpy as np


def generate_road_frames(n_frames: int = 20, w: int = 640, h: int = 420) -> list[np.ndarray]:
    """Generate synthetic forward-facing highway frames with dashed markings and gentle steering sway."""
    frames: list[np.ndarray] = []
    horizon_y = int(h * 0.56)
    vp_y = horizon_y - 10
    rng = np.random.default_rng(7)

    for t in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Sky gradient
        for y in range(horizon_y):
            k = y / float(horizon_y)
            frame[y, :] = (int(225 - 60 * k), int(185 - 40 * k), int(125 + 30 * k))

        # Desert shoulders
        frame[horizon_y:, :] = (118, 152, 178)

        # Gentle lateral offset (simulates slight steering drift)
        sway = int(28 * math.sin(2.0 * math.pi * t / n_frames))
        vp_x = w // 2 + int(sway * 0.45)

        left_bot = (115 + sway, h)
        right_bot = (w - 115 + sway, h)
        left_top = (vp_x - 30, horizon_y)
        right_top = (vp_x + 30, horizon_y)

        # Asphalt road trapezoid
        road_poly = np.array([left_top, right_top, right_bot, left_bot], dtype=np.int32)
        cv2.fillConvexPoly(frame, road_poly, (66, 68, 72))

        # Solid outer lane lines
        cv2.line(frame, (left_bot[0] + 18, h), (left_top[0] + 4, horizon_y), (242, 242, 242), 6)
        cv2.line(frame, (right_bot[0] - 18, h), (right_top[0] - 4, horizon_y), (242, 242, 242), 6)

        # Dashed inner lane guide (scrolling toward camera)
        phase = (t * 0.14) % 1.0
        for s_idx in range(6):
            p0 = (s_idx + phase) / 6.0
            p1 = min(p0 + 0.08, 1.0)
            if p0 >= 0.99:
                continue
            y0 = int(horizon_y + (p0 ** 1.5) * (h - horizon_y))
            y1 = int(horizon_y + (p1 ** 1.5) * (h - horizon_y))
            # Shift slightly right of lane center? Keep dashed edge markers for visual realism
            xl0 = int(left_top[0] + 4 + ((left_bot[0] + 18) - (left_top[0] + 4)) * (p0 ** 1.5))
            xl1 = int(left_top[0] + 4 + ((left_bot[0] + 18) - (left_top[0] + 4)) * (p1 ** 1.5))
            cv2.line(frame, (xl0 + 28, y0), (xl1 + 28, y1), (0, 215, 255), max(1, int(1 + 3 * p0)))

            # Center dashed line (excluded from outer ROI fit by slope/position)
            xm0 = int(vp_x + (sway * (p0 ** 1.5)))
            xm1 = int(vp_x + (sway * (p1 ** 1.5)))
            # Subtle dashed highway lane divider near bottom-left/right offset
            if s_idx % 2 == 0:
                cv2.line(frame, (xm0, y0), (xm1, y1), (200, 200, 200), 1)

        # Light sensor noise
        noise = rng.integers(-6, 7, size=(h - horizon_y, w, 3), dtype=np.int16)
        frame[horizon_y:] = np.clip(frame[horizon_y:].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frames.append(frame)

    return frames


class HoughLaneDetector:
    """Canny + HoughLinesP detector with length-weighted x=a*y+b fitting and temporal smoothing."""

    def __init__(self, history_len: int = 5):
        self.left_hist: deque[tuple[float, float]] = deque(maxlen=history_len)
        self.right_hist: deque[tuple[float, float]] = deque(maxlen=history_len)

    @staticmethod
    def _fit_weighted_xy(segments: list[tuple[int, int, int, int]]) -> tuple[float, float] | None:
        if not segments:
            return None
        ys, xs, ws = [], [], []
        for x1, y1, x2, y2 in segments:
            length = math.hypot(x2 - x1, y2 - y1)
            ys.extend([y1, y2])
            xs.extend([x1, x2])
            ws.extend([length, length])
        a, b = np.polyfit(np.array(ys, dtype=np.float64), np.array(xs, dtype=np.float64), 1, w=np.array(ws))
        return float(a), float(b)

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 55, 165)

        # Focus strictly on road trapezoid
        mask = np.zeros_like(edges)
        roi_poly = np.array(
            [
                (int(w * 0.08), h),
                (int(w * 0.42), int(h * 0.58)),
                (int(w * 0.58), int(h * 0.58)),
                (int(w * 0.92), h),
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(mask, roi_poly, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=28,
            minLineLength=26,
            maxLineGap=28,
        )

        left_segs: list[tuple[int, int, int, int]] = []
        right_segs: list[tuple[int, int, int, int]] = []
        if lines is not None:
            for line in lines.reshape(-1, 4):
                x1, y1, x2, y2 = (int(v) for v in line)
                dy = y2 - y1
                dx = x2 - x1
                if abs(dy) < 12:
                    continue
                slope_xy = dx / float(dy)
                if not (0.25 <= abs(slope_xy) <= 2.4):
                    continue
                cx = 0.5 * (x1 + x2)
                if slope_xy < 0 and cx < w * 0.52:
                    left_segs.append((x1, y1, x2, y2))
                elif slope_xy > 0 and cx > w * 0.48:
                    right_segs.append((x1, y1, x2, y2))

        l_fit = self._fit_weighted_xy(left_segs)
        r_fit = self._fit_weighted_xy(right_segs)
        if l_fit is not None:
            self.left_hist.append(l_fit)
        if r_fit is not None:
            self.right_hist.append(r_fit)

        vis = frame_bgr.copy()
        offset_m = 0.0
        if self.left_hist and self.right_hist:
            la = sum(p[0] for p in self.left_hist) / len(self.left_hist)
            lb = sum(p[1] for p in self.left_hist) / len(self.left_hist)
            ra = sum(p[0] for p in self.right_hist) / len(self.right_hist)
            rb = sum(p[1] for p in self.right_hist) / len(self.right_hist)

            y_bot = h - 1
            y_top = int(h * 0.60)
            xl_bot, xl_top = int(la * y_bot + lb), int(la * y_top + lb)
            xr_bot, xr_top = int(ra * y_bot + rb), int(ra * y_top + rb)

            overlay = vis.copy()
            poly = np.array([(xl_bot, y_bot), (xl_top, y_top), (xr_top, y_top), (xr_bot, y_bot)], dtype=np.int32)
            cv2.fillConvexPoly(overlay, poly, (0, 210, 90))
            cv2.addWeighted(overlay, 0.28, vis, 0.72, 0, vis)

            cv2.line(vis, (xl_bot, y_bot), (xl_top, y_top), (0, 255, 110), 5)
            cv2.line(vis, (xr_bot, y_bot), (xr_top, y_top), (0, 255, 110), 5)

            lane_width_px = max(xr_bot - xl_bot, 1)
            lane_center_px = 0.5 * (xl_bot + xr_bot)
            offset_m = (lane_center_px - (w / 2.0)) * (3.7 / float(lane_width_px))
            cv2.line(vis, (int(lane_center_px), h), (int(lane_center_px), h - 26), (0, 255, 255), 3)
            cv2.line(vis, (w // 2, h), (w // 2, h - 18), (255, 255, 255), 2)

        cv2.rectangle(vis, (12, 46), (275, 84), (16, 16, 16), -1)
        cv2.putText(vis, f"Center Offset: {offset_m:+.2f} m", (22, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        return vis, round(offset_m, 3)
