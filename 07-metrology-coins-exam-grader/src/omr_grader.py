from __future__ import annotations
import cv2
import numpy as np


SHEET_W, SHEET_H = 500, 650
CHOICES = ["A", "B", "C", "D"]
DEFAULT_ANSWER_KEY = ["B", "D", "A", "C", "B", "A", "D", "C", "B", "D"]
# Simulated responses: 8 correct, Q4 wrong ('A'), Q9 double-marked ('A' & 'D')
SAMPLE_RESPONSES = [
    ["B"], ["D"], ["A"], ["A"], ["B"],
    ["A"], ["D"], ["C"], ["A", "D"], ["D"],
]


def _bubble_center(q_idx: int, c_idx: int) -> tuple[int, int]:
    return 175 + c_idx * 80, 125 + q_idx * 49


def create_synthetic_skewed_omr() -> tuple[np.ndarray, list[str]]:
    """Build a clean 10-question OMR sheet and apply perspective tilt onto a dark desk."""
    sheet = np.full((SHEET_H, SHEET_W, 3), 248, dtype=np.uint8)
    cv2.rectangle(sheet, (14, 14), (SHEET_W - 14, SHEET_H - 14), (32, 32, 32), 2)
    cv2.rectangle(sheet, (14, 14), (SHEET_W - 14, 72), (38, 72, 52), -1)
    cv2.putText(sheet, "MSA OMR EXAM SHEET | CSE381", (36, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

    for c_idx, ch in enumerate(CHOICES):
        cx, _ = _bubble_center(0, c_idx)
        cv2.putText(sheet, ch, (cx - 7, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2)

    for q_idx, marked in enumerate(SAMPLE_RESPONSES):
        _, cy = _bubble_center(q_idx, 0)
        cv2.putText(sheet, f"Q{q_idx + 1:02d}", (58, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (35, 35, 35), 2)
        for c_idx, ch in enumerate(CHOICES):
            cx, _ = _bubble_center(q_idx, c_idx)
            cv2.circle(sheet, (cx, cy), 15, (40, 40, 40), 2)
            if ch in marked:
                cv2.circle(sheet, (cx, cy), 12, (26, 26, 28), -1)

    # Warp onto a wooden desk with ~8 deg perspective skew
    desk = np.full((420, 640, 3), (68, 92, 118), dtype=np.uint8)
    src = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
    dst = np.float32([[195, 28], [462, 42], [442, 396], [168, 382]])
    M = cv2.getPerspectiveTransform(src, dst)

    warped_sheet = cv2.warpPerspective(sheet, M, (640, 420))
    mask = cv2.warpPerspective(np.full((SHEET_H, SHEET_W), 255, dtype=np.uint8), M, (640, 420))
    desk[mask > 0] = warped_sheet[mask > 0]
    return desk, DEFAULT_ANSWER_KEY


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def rectify_omr_sheet(img_bgr: np.ndarray) -> np.ndarray:
    """Detect the 4 outer sheet corners and warp to canonical top-down SHEET_W x SHEET_H."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    for c in cnts[:3]:
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            src = _order_quad(approx.reshape(4, 2).astype(np.float32))
            dst = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
            return cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(src, dst), (SHEET_W, SHEET_H))
    return cv2.resize(img_bgr, (SHEET_W, SHEET_H))


def grade_omr_sheet(
    img_bgr: np.ndarray, answer_key: list[str] = DEFAULT_ANSWER_KEY, fill_thresh: float = 0.42
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rectify a skewed OMR exam sheet and grade each question against answer_key."""
    warped = rectify_omr_sheet(img_bgr)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    graded = warped.copy()
    correct_count = 0
    details: list[str] = []

    for q_idx, key_ch in enumerate(answer_key):
        marked_indices = []
        for c_idx in range(len(CHOICES)):
            cx, cy = _bubble_center(q_idx, c_idx)
            # Sample strictly inside the printed circle stroke (r=10 < 15)
            roi = inv[cy - 10 : cy + 11, cx - 10 : cx + 11]
            yy, xx = np.ogrid[-10:11, -10:11]
            circle_mask = (xx * xx + yy * yy) <= 100
            fill_ratio = float(np.mean(roi[circle_mask] > 0))
            if fill_ratio >= fill_thresh:
                marked_indices.append(c_idx)

        key_idx = CHOICES.index(key_ch)
        kx, ky = _bubble_center(q_idx, key_idx)

        if len(marked_indices) == 1 and marked_indices[0] == key_idx:
            correct_count += 1
            cv2.circle(graded, (kx, ky), 18, (0, 195, 0), 3)
            details.append("OK")
        elif len(marked_indices) == 0:
            cv2.circle(graded, (kx, ky), 18, (0, 180, 255), 3)
            details.append("BLANK")
        elif len(marked_indices) > 1:
            for mi in marked_indices:
                mx, my = _bubble_center(q_idx, mi)
                cv2.circle(graded, (mx, my), 18, (180, 0, 210), 3)
            details.append("MULTI")
        else:
            wx, wy = _bubble_center(q_idx, marked_indices[0])
            cv2.circle(graded, (wx, wy), 18, (0, 0, 230), 3)
            cv2.circle(graded, (kx, ky), 18, (0, 195, 0), 3)
            details.append("WRONG")

        _, ry = _bubble_center(q_idx, 0)
        tag = details[-1]
        t_col = (0, 145, 0) if tag == "OK" else (0, 0, 210) if tag == "WRONG" else (160, 0, 185)
        cv2.putText(graded, tag, (440, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, t_col, 1)

    pct = 100.0 * correct_count / max(len(answer_key), 1)
    cv2.rectangle(graded, (0, SHEET_H - 42), (SHEET_W, SHEET_H), (18, 18, 18), -1)
    cv2.putText(graded, f"SCORE: {correct_count}/{len(answer_key)} ({pct:.0f}%)", (148, SHEET_H - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 180), 2)

    return warped, graded, {
        "score": correct_count,
        "total": len(answer_key),
        "percent": round(pct, 1),
        "breakdown": details,
    }
