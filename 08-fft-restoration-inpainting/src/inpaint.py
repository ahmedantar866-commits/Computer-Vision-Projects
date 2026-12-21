from __future__ import annotations
import cv2
import numpy as np


def make_vintage_color(gray: np.ndarray) -> np.ndarray:
    """Convert architectural grayscale to warm archival sepia-tinted BGR."""
    g = gray.astype(np.float32)
    b = np.clip(g * 0.84, 0, 255)
    gr = np.clip(g * 0.94, 0, 255)
    r = np.clip(g * 1.04, 0, 255)
    return np.stack([b, gr, r], axis=-1).astype(np.uint8)


def damage_photo_with_scratches(clean_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simulate tears, fine bright scratches, dust specks, and a stamped corner date."""
    h, w = clean_bgr.shape[:2]
    damaged = clean_bgr.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    scratch_segments = [
        ((105, 110), (265, 310), 2),
        ((180, 95), (210, 340), 3),
        ((380, 120), (520, 275), 2),
        ((460, 88), (425, 342), 2),
        ((120, 290), (350, 255), 2),
    ]
    for p1, p2, thick in scratch_segments:
        cv2.line(damaged, p1, p2, (252, 252, 252), thick)
        cv2.line(mask, p1, p2, 255, thick + 2)

    dust_pts = [(150, 165, 4), (315, 290, 5), (340, 195, 4), (495, 185, 4), (245, 140, 3)]
    for cx, cy, rad in dust_pts:
        cv2.circle(damaged, (cx, cy), rad, (250, 250, 250), -1)
        cv2.circle(mask, (cx, cy), rad + 2, 255, -1)

    # Bright archival date stamp overlay
    cv2.putText(damaged, "AUG 1998", (448, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (40, 55, 245), 4)
    cv2.putText(mask, "AUG 1998", (448, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.92, 255, 7)

    return damaged, mask


def detect_bright_scratches_tophat(damaged_bgr: np.ndarray) -> np.ndarray:
    """Automatic morphological white top-hat detector for thin bright scratches."""
    gray = cv2.cvtColor(damaged_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, auto_mask = cv2.threshold(tophat, 55, 255, cv2.THRESH_BINARY)
    return cv2.dilate(auto_mask, np.ones((3, 3), np.uint8), iterations=1)


def run_inpainting_benchmark(damaged_bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare Telea Fast Marching and Navier-Stokes inpainting on the same defect mask."""
    telea = cv2.inpaint(damaged_bgr, mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    ns = cv2.inpaint(damaged_bgr, mask, inpaintRadius=4, flags=cv2.INPAINT_NS)
    return telea, ns
