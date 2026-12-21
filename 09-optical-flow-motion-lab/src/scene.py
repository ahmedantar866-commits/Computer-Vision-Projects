from __future__ import annotations
import math
import cv2
import numpy as np


def _draw_checker_box(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    half: int,
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
) -> None:
    cells = 3
    step = (2 * half) // cells
    x0 = cx - (cells * step) // 2
    y0 = cy - (cells * step) // 2
    for r in range(cells):
        for c in range(cells):
            color = c1 if (r + c) % 2 == 0 else c2
            p1 = (x0 + c * step, y0 + r * step)
            p2 = (x0 + (c + 1) * step, y0 + (r + 1) * step)
            cv2.rectangle(canvas, p1, p2, color, -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + cells * step, y0 + cells * step), (20, 20, 20), 2)


def _draw_striped_disc(canvas: np.ndarray, cx: int, cy: int, radius: int) -> None:
    cv2.circle(canvas, (cx, cy), radius, (235, 165, 32), -1)
    cv2.circle(canvas, (cx, cy), int(radius * 0.65), (242, 246, 250), -1)
    cv2.circle(canvas, (cx, cy), int(radius * 0.32), (210, 120, 20), -1)
    cv2.line(canvas, (cx - radius + 4, cy), (cx + radius - 4, cy), (25, 30, 38), 2)
    cv2.line(canvas, (cx, cy - radius + 4), (cx, cy + radius - 4), (25, 30, 38), 2)
    cv2.circle(canvas, (cx, cy), radius, (20, 20, 20), 2)


def generate_motion_sequence(
    n_frames: int = 24, w: int = 640, h: int = 420
) -> tuple[list[np.ndarray], list[list[dict]]]:
    """Generate textured moving targets with exact ground-truth frame-to-frame velocities."""
    rng = np.random.default_rng(42)
    bg = np.full((h, w, 3), (52, 58, 66), dtype=np.uint8)
    for x in range(0, w, 40):
        cv2.line(bg, (x, 0), (x, h), (64, 72, 82), 1)
    for y in range(0, h, 40):
        cv2.line(bg, (0, y), (w, y), (64, 72, 82), 1)
    noise = rng.integers(-6, 7, size=bg.shape, dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    frames: list[np.ndarray] = []
    meta_list: list[list[dict]] = []

    prev_c = None
    for t in range(n_frames):
        frame = bg.copy()

        # Target A: horizontal checkerboard rover (+5.5, 0.0) px/frame
        ax = 90.0 + 5.5 * t
        ay = 105.0
        _draw_checker_box(frame, int(round(ax)), int(round(ay)), 27, (45, 78, 228), (236, 238, 242))

        # Target B: diagonal striped drone (-3.5, +2.5) px/frame
        bx = 505.0 - 3.5 * t
        by = 105.0 + 2.5 * t
        _draw_striped_disc(frame, int(round(bx)), int(round(by)), 28)

        # Target C: elliptical orbiting green block
        theta = (2.0 * math.pi * t) / float(n_frames)
        cx = 320.0 + 130.0 * math.cos(theta)
        cy = 305.0 + 46.0 * math.sin(theta)
        if prev_c is None:
            cvx, cvy = 0.0, 0.0
        else:
            cvx, cvy = cx - prev_c[0], cy - prev_c[1]
        prev_c = (cx, cy)
        _draw_checker_box(frame, int(round(cx)), int(round(cy)), 24, (58, 192, 88), (234, 242, 236))

        frames.append(frame)
        meta_list.append(
            [
                {"name": "Rover", "cx": ax, "cy": ay, "vx": 5.5, "vy": 0.0, "half": 16},
                {"name": "Drone", "cx": bx, "cy": by, "vx": -3.5, "vy": 2.5, "half": 15},
                {"name": "Orbit", "cx": cx, "cy": cy, "vx": cvx, "vy": cvy, "half": 14},
            ]
        )

    return frames, meta_list
