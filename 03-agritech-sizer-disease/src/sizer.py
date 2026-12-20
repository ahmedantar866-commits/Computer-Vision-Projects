from __future__ import annotations
import cv2
import numpy as np


def measure_produce(
    img_bgr: np.ndarray, ref_width_cm: float = 8.56
) -> tuple[np.ndarray, dict[str, float | str]]:
    """
    Detect a white calibration card (leftmost large rectangle) and segmented produce,
    back-projecting real-world dimensions in cm and estimating ripeness grade.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Detect reference card (high brightness, low saturation)
    ref_mask = cv2.inRange(hsv, (0, 0, 195), (180, 45, 255))
    ref_mask = cv2.morphologyEx(ref_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ref_cnts, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ref_cnt = max(ref_cnts, key=cv2.contourArea) if ref_cnts else None

    vis = img_bgr.copy()
    if ref_cnt is not None and cv2.contourArea(ref_cnt) > 1000:
        rx, ry, rw, rh = cv2.boundingRect(ref_cnt)
        px_per_cm = max(rw, rh) / ref_width_cm
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 2)
        cv2.putText(vis, f"Ref: {ref_width_cm:.2f} cm", (rx, max(ry - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
    else:
        px_per_cm = 25.0

    # 2. Segment produce (higher saturation foreground excluding white card)
    prod_mask = cv2.inRange(hsv, (0, 60, 40), (180, 255, 255))
    prod_mask = cv2.morphologyEx(prod_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    prod_mask = cv2.morphologyEx(prod_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    prod_cnts, _ = cv2.findContours(prod_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not prod_cnts:
        return vis, {"width_cm": 0.0, "height_cm": 0.0, "ripeness": "Not Found"}

    cnt = max(prod_cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    width_cm = round(w / px_per_cm, 2)
    height_cm = round(h / px_per_cm, 2)

    # 3. Ripeness grade from hue inside segmented produce
    roi_hsv = hsv[y : y + h, x : x + w]
    roi_mask = prod_mask[y : y + h, x : x + w] > 0
    mean_h = float(np.mean(roi_hsv[:, :, 0][roi_mask]))
    if mean_h < 15 or mean_h > 165:
        ripeness = "Ripe (Red)"
    elif mean_h < 35:
        ripeness = "Mid-Ripe (Yellow/Orange)"
    else:
        ripeness = "Unripe (Green)"

    cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2)
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(vis, f"{width_cm:.2f} x {height_cm:.2f} cm", (x, max(y - 26, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(vis, f"Grade: {ripeness}", (x, max(y - 6, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    return vis, {
        "px_per_cm": round(px_per_cm, 2),
        "width_cm": width_cm,
        "height_cm": height_cm,
        "ripeness": ripeness,
    }
