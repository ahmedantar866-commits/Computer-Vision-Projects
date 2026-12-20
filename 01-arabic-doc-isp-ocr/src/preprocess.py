from __future__ import annotations
import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corners as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_document_corners(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect the 4 corners of a document or tag using Canny edges and contours."""
    h, w = image.shape[:2]
    scale = h / 800.0 if h > 800 else 1.0
    small = cv2.resize(image, (int(w / scale), int(h / scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    min_area = 0.08 * small.shape[0] * small.shape[1]

    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2).astype("float32") * scale), True

    if contours and cv2.contourArea(contours[0]) >= min_area:
        box = cv2.boxPoints(cv2.minAreaRect(contours[0])).astype("float32") * scale
        return order_points(box), True

    full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    return full, False


def rectify_document(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp the detected quadrilateral to a flat top-down plane via homography."""
    rect = order_points(corners)
    tl, tr, br, bl = rect
    width = max(int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))), 1)
    height = max(int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))), 1)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    H = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, H, (width, height))


def enhance_harsh_lighting(img_bgr: np.ndarray, clahe_clip: float = 2.8) -> np.ndarray:
    """ISP stage: Gray-World white balance followed by LAB luminance CLAHE."""
    img_f = img_bgr.astype(np.float32)
    means = [max(float(img_f[:, :, c].mean()), 1e-5) for c in range(3)]
    gray_mean = sum(means) / 3.0
    for c in range(3):
        img_f[:, :, c] *= gray_mean / means[c]
    wb = np.clip(img_f, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def binarize_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    """Convert enhanced document into an inverted binary mask for glyph extraction."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
    )


def segment_characters(
    binary_inv: np.ndarray, min_area: int = 40
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract connected-component crops sorted top-to-bottom, right-to-left (Arabic order)."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    h_img, w_img = binary_inv.shape
    crops = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < min_area or w > w_img * 0.6 or h > h_img * 0.6:
            continue
        pad = 4
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        patch = binary_inv[y1:y2, x1:x2]
        resized = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
        crops.append(((x, y, w, h), resized))

    crops.sort(key=lambda item: (item[0][1] // 40, -item[0][0]))
    return crops
