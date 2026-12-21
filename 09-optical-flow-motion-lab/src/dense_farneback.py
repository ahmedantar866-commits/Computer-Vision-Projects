from __future__ import annotations
import cv2
import numpy as np


def compute_farneback_flow(prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
    """Compute dense optical flow (H, W, 2) using Farneback polynomial expansion."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def flow_to_hsv_bgr(flow: np.ndarray, mag_scale: float = 28.0) -> np.ndarray:
    """Encode dense flow direction as Hue and speed magnitude as Value."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.clip((ang * 180.0 / np.pi) / 2.0, 0, 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * mag_scale, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def flow_to_speed_heatmap(flow: np.ndarray, max_speed: float = 8.0) -> np.ndarray:
    """Render normalized per-pixel flow speed using Inferno colormap."""
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    norm = np.clip((mag / max(max_speed, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def draw_flow_quiver(
    frame_bgr: np.ndarray, flow: np.ndarray, step: int = 20, min_mag: float = 0.6, gain: float = 2.6
) -> np.ndarray:
    """Overlay sparse yellow velocity arrows on top of the frame."""
    h, w = flow.shape[:2]
    vis = frame_bgr.copy()
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx, fy = float(flow[y, x, 0]), float(flow[y, x, 1])
            if (fx * fx + fy * fy) ** 0.5 < min_mag:
                continue
            end_x = int(round(x + fx * gain))
            end_y = int(round(y + fy * gain))
            cv2.arrowedLine(vis, (x, y), (end_x, end_y), (0, 245, 255), 1, tipLength=0.28)
    return vis


def evaluate_flow_epe(flow: np.ndarray, prev_targets: list[dict]) -> float:
    """Compute End-Point Error (px/frame) inside the inner textured regions of ground-truth targets."""
    h, w = flow.shape[:2]
    errs: list[np.ndarray] = []
    for tgt in prev_targets:
        cx, cy = int(round(tgt["cx"])), int(round(tgt["cy"]))
        half = int(tgt["half"])
        x1, y1 = max(cx - half, 0), max(cy - half, 0)
        x2, y2 = min(cx + half + 1, w), min(cy + half + 1, h)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = flow[y1:y2, x1:x2]
        epe = np.sqrt((roi[..., 0] - tgt["vx"]) ** 2 + (roi[..., 1] - tgt["vy"]) ** 2)
        errs.append(epe.ravel())
    if not errs:
        return 0.0
    return float(np.mean(np.concatenate(errs)))
