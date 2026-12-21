from __future__ import annotations
from collections import deque
import math
import cv2
import numpy as np


PITCH_W, PITCH_H = 520, 340
CANON_CORNERS = np.float32([[0, 0], [PITCH_W - 1, 0], [PITCH_W - 1, PITCH_H - 1], [0, PITCH_H - 1]])
BROADCAST_CORNERS = np.float32([[132, 108], [508, 108], [622, 392], [18, 392]])


def _draw_canonical_pitch() -> np.ndarray:
    pitch = np.zeros((PITCH_H, PITCH_W, 3), dtype=np.uint8)
    stripe_w = PITCH_W // 10
    for i in range(10):
        c = (52, 142, 48) if i % 2 == 0 else (44, 128, 42)
        pitch[:, i * stripe_w : (i + 1) * stripe_w] = c

    lc = (232, 238, 232)
    cv2.rectangle(pitch, (12, 12), (PITCH_W - 12, PITCH_H - 12), lc, 2)
    cv2.line(pitch, (PITCH_W // 2, 12), (PITCH_W // 2, PITCH_H - 12), lc, 2)
    cv2.circle(pitch, (PITCH_W // 2, PITCH_H // 2), 46, lc, 2)
    cv2.circle(pitch, (PITCH_W // 2, PITCH_H // 2), 4, lc, -1)
    # Penalty boxes
    cv2.rectangle(pitch, (12, 85), (90, PITCH_H - 85), lc, 2)
    cv2.rectangle(pitch, (PITCH_W - 90, 85), (PITCH_W - 12, PITCH_H - 85), lc, 2)
    return pitch


def generate_broadcast_frames(n_frames: int = 20) -> list[np.ndarray]:
    """Render angled broadcast football frames from a moving 2D pitch simulation."""
    base_pitch = _draw_canonical_pitch()
    H_to_bcast = cv2.getPerspectiveTransform(CANON_CORNERS, BROADCAST_CORNERS)
    w, h = 640, 420

    red_base = [(110, 95), (125, 240), (205, 130), (215, 210), (305, 165)]
    blue_base = [(405, 100), (395, 245), (320, 115), (330, 235), (245, 180)]
    frames: list[np.ndarray] = []

    for t in range(n_frames):
        pitch = base_pitch.copy()
        phase = 2.0 * math.pi * t / float(n_frames)

        for idx, (bx, by) in enumerate(red_base):
            px = int(bx + 26 * math.sin(phase + idx * 0.9))
            py = int(by + 16 * math.cos(phase + idx * 0.7))
            cv2.circle(pitch, (px + 2, py + 3), 8, (24, 58, 22), -1)
            cv2.circle(pitch, (px, py), 8, (35, 42, 230), -1)

        for idx, (bx, by) in enumerate(blue_base):
            px = int(bx - 24 * math.sin(phase + idx * 0.8))
            py = int(by + 18 * math.sin(phase + idx * 1.1))
            cv2.circle(pitch, (px + 2, py + 3), 8, (24, 58, 22), -1)
            cv2.circle(pitch, (px, py), 8, (230, 95, 32), -1)

        # High-visibility yellow match ball
        ball_x = int(260 + 135 * math.sin(phase))
        ball_y = int(170 + 65 * math.sin(2.0 * phase))
        cv2.circle(pitch, (ball_x, ball_y), 6, (0, 230, 255), -1)

        bg = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
        # Simulated stadium stands backdrop
        cv2.rectangle(bg, (0, 0), (w, 112), (54, 62, 74), -1)
        cv2.line(bg, (0, 112), (w, 112), (180, 185, 195), 2)

        warped = cv2.warpPerspective(pitch, H_to_bcast, (w, h))
        mask = cv2.warpPerspective(np.full((PITCH_H, PITCH_W), 255, dtype=np.uint8), H_to_bcast, (w, h))
        bg[mask > 0] = warped[mask > 0]
        frames.append(bg)

    return frames


class SportsTacticalTracker:
    """Rectifies broadcast view via homography and tracks players + ball on a 2D tactical radar."""

    def __init__(self):
        self.H_to_topdown = cv2.getPerspectiveTransform(BROADCAST_CORNERS, CANON_CORNERS)
        self.ball_trail: deque[tuple[int, int]] = deque(maxlen=14)
        self.clean_pitch = _draw_canonical_pitch()

    @staticmethod
    def _extract_centroids(mask: np.ndarray, min_area: float = 20.0) -> list[tuple[int, int]]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts: list[tuple[int, int]] = []
        for c in cnts:
            if cv2.contourArea(c) < min_area:
                continue
            m = cv2.moments(c)
            if m["m00"] > 0:
                pts.append((int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])))
        return pts

    def process_frame(self, bcast_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
        topdown = cv2.warpPerspective(bcast_bgr, self.H_to_topdown, (PITCH_W, PITCH_H))
        hsv = cv2.cvtColor(topdown, cv2.COLOR_BGR2HSV)

        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 110, 70), (12, 255, 255)),
            cv2.inRange(hsv, (168, 110, 70), (180, 255, 255)),
        )
        blue_mask = cv2.inRange(hsv, (96, 110, 70), (132, 255, 255))
        ball_mask = cv2.inRange(hsv, (18, 130, 140), (40, 255, 255))

        reds = self._extract_centroids(red_mask, min_area=35.0)
        blues = self._extract_centroids(blue_mask, min_area=35.0)
        balls = self._extract_centroids(ball_mask, min_area=18.0)

        radar = self.clean_pitch.copy()
        if balls:
            self.ball_trail.append(balls[0])
        for i in range(1, len(self.ball_trail)):
            cv2.line(radar, self.ball_trail[i - 1], self.ball_trail[i], (0, 230, 255), 2)

        for x, y in reds:
            cv2.circle(radar, (x, y), 9, (255, 255, 255), 2)
            cv2.circle(radar, (x, y), 7, (35, 42, 230), -1)
        for x, y in blues:
            cv2.circle(radar, (x, y), 9, (255, 255, 255), 2)
            cv2.circle(radar, (x, y), 7, (230, 95, 32), -1)
        if balls:
            cv2.circle(radar, balls[0], 6, (0, 235, 255), -1)

        # Side-by-side composite (640x420)
        b_disp = bcast_bgr.copy()
        cv2.polylines(b_disp, [BROADCAST_CORNERS.astype(np.int32)], True, (0, 255, 255), 2)
        left = cv2.resize(b_disp, (320, 240))
        right = cv2.resize(radar, (320, 240))

        canvas = np.full((420, 640, 3), (22, 24, 28), dtype=np.uint8)
        canvas[95:335, 0:320] = left
        canvas[95:335, 320:640] = right
        cv2.putText(canvas, "Broadcast Camera (Calibrated)", (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
        cv2.putText(canvas, "Bird's-Eye Tactical Radar", (336, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
        hud = f"Red: {len(reds)} | Blue: {len(blues)} | Ball Locked: {'YES' if balls else 'NO'}"
        cv2.putText(canvas, hud, (14, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        return canvas, {"red": len(reds), "blue": len(blues), "ball": len(balls)}
