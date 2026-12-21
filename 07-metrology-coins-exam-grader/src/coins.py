from __future__ import annotations
import math
import cv2
import numpy as np


# Configurable nominal coin diameters (mm) & values (EGP)
COIN_SPECS = [
    {"label": "1.00 EGP", "value": 1.00, "diam_mm": 25.0},
    {"label": "0.50 EGP", "value": 0.50, "diam_mm": 23.0},
    {"label": "0.25 EGP", "value": 0.25, "diam_mm": 21.0},
]


def create_synthetic_coins_scene() -> np.ndarray:
    """Create a dark top-down mat with an 85.6 mm calibration card and 7 coins totaling 4.50 EGP."""
    img = np.full((420, 640, 3), (46, 52, 48), dtype=np.uint8)
    # ID-1 Reference card: 85.6 mm x 54.0 mm -> 214 x 135 px (2.5 px/mm)
    cv2.rectangle(img, (35, 130), (249, 265), (244, 244, 244), -1)
    cv2.putText(img, "REF 85.6 mm", (66, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 2)

    # 3 x 1.00 EGP (bi-metallic: brass outer ring + silver inner core, ~24.8 mm)
    for cx, cy in [(335, 115), (435, 115), (535, 115)]:
        cv2.circle(img, (cx, cy), 31, (55, 175, 215), -1)
        cv2.circle(img, (cx, cy), 20, (192, 196, 200), -1)
        cv2.circle(img, (cx, cy), 31, (40, 135, 175), 2)

    # 2 x 0.50 EGP (solid brass, ~23.2 mm)
    for cx, cy in [(365, 225), (495, 225)]:
        cv2.circle(img, (cx, cy), 29, (45, 165, 210), -1)
        cv2.circle(img, (cx, cy), 29, (35, 125, 165), 2)

    # 2 x 0.25 EGP (solid silver, ~20.8 mm)
    for cx, cy in [(365, 325), (495, 325)]:
        cv2.circle(img, (cx, cy), 26, (195, 200, 205), -1)
        cv2.circle(img, (cx, cy), 26, (150, 155, 160), 2)

    return img


def measure_and_count_coins(img_bgr: np.ndarray, ref_width_mm: float = 85.6) -> tuple[np.ndarray, dict]:
    """Calibrate px/mm from a white reference card, detect coins, classify denominations, and sum total."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, fg = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 100, 255, cv2.THRESH_BINARY)

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = img_bgr.copy()

    # 1. Detect largest rectangular reference card
    ref_box = None
    max_card_area = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 8000:
            continue
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and area > max_card_area:
            max_card_area = area
            ref_box = cv2.boundingRect(c)

    if ref_box is not None:
        rx, ry, rw, rh = ref_box
        px_per_mm = max(rw, rh) / ref_width_mm
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 2)
        cv2.putText(vis, f"Calibrated: {px_per_mm:.2f} px/mm", (rx, max(ry - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 0), 2)
        # Mask out card before coin detection
        fg[max(ry - 6, 0) : min(ry + rh + 6, h), max(rx - 6, 0) : min(rx + rw + 6, w)] = 0
    else:
        px_per_mm = 2.5

    # 2. Detect circular coins
    coin_cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    counts = {s["label"]: 0 for s in COIN_SPECS}
    total_egp = 0.0
    diameters = []

    for c in coin_cnts:
        area = cv2.contourArea(c)
        if area < 800:
            continue
        perim = cv2.arcLength(c, True)
        circularity = 4.0 * math.pi * area / max(perim * perim, 1e-6)
        if circularity < 0.72:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(c)
        cx_i, cy_i, r_i = int(round(cx)), int(round(cy)), int(round(radius))
        diam_mm = (2.0 * radius) / px_per_mm
        diameters.append(round(diam_mm, 1))

        # Local HSV ring vs inner core signature
        x1, y1 = max(cx_i - r_i, 0), max(cy_i - r_i, 0)
        x2, y2 = min(cx_i + r_i, w), min(cy_i + r_i, h)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        sat_roi = hsv[y1:y2, x1:x2, 1]

        outer_mask = (dist >= 0.65 * radius) & (dist <= 0.90 * radius)
        inner_mask = dist <= 0.50 * radius
        sat_outer = float(sat_roi[outer_mask].mean()) if np.any(outer_mask) else 0.0
        sat_inner = float(sat_roi[inner_mask].mean()) if np.any(inner_mask) else 0.0

        if sat_outer > 85 and sat_inner < 60:
            spec = COIN_SPECS[0]  # 1.00 EGP bi-metallic
            color = (0, 255, 255)
        elif sat_outer > 85 and sat_inner >= 60:
            spec = COIN_SPECS[1]  # 0.50 EGP solid brass
            color = (0, 185, 255)
        else:
            spec = min(COIN_SPECS, key=lambda s: abs(s["diam_mm"] - diam_mm))
            if sat_outer <= 85:
                spec = COIN_SPECS[2]  # 0.25 EGP silver
            color = (255, 230, 120)

        counts[spec["label"]] += 1
        total_egp += spec["value"]
        cv2.circle(vis, (cx_i, cy_i), r_i, color, 2)
        cv2.putText(vis, spec["label"], (cx_i - 30, cy_i - r_i - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)
        cv2.putText(vis, f"{diam_mm:.1f}mm", (cx_i - 22, cy_i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (25, 25, 25), 1)

    hud = f"Coins: {len(diameters)} | Total: {total_egp:.2f} EGP"
    cv2.rectangle(vis, (0, h - 38), (w, h), (16, 16, 16), -1)
    cv2.putText(vis, hud, (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 180), 2)

    return vis, {
        "px_per_mm": round(px_per_mm, 2),
        "coin_count": len(diameters),
        "total_egp": round(total_egp, 2),
        "counts": counts,
    }
