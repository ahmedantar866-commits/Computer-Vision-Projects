from __future__ import annotations
import cv2
import numpy as np


def create_custom_ar_marker(size: int = 240) -> np.ndarray:
    """Create a high-contrast 5x5 planar fiducial marker with an asymmetric corner bit."""
    grid = np.array(
        [
            [1, 0, 0, 0, 0],  # Top-left bright orientation cell
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    marker = np.full((size, size, 3), 255, dtype=np.uint8)
    margin = size // 10
    inner = size - 2 * margin
    cv2.rectangle(marker, (margin, margin), (size - margin, size - margin), (15, 15, 15), -1)

    cell = (inner - 2 * margin) // 5
    start = 2 * margin
    for r in range(5):
        for c in range(5):
            if grid[r, c] == 1:
                x1, y1 = start + c * cell, start + r * cell
                cv2.rectangle(marker, (x1, y1), (x1 + cell, y1 + cell), (255, 255, 255), -1)
    return marker


def _order_quad_by_marker_bit(img_gray: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Rotate 4 quad corners so the bright asymmetric cell lies in the top-left corner."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    ordered = np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )
    canon = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype=np.float32)
    warped = cv2.warpPerspective(img_gray, cv2.getPerspectiveTransform(ordered, canon), (100, 100))
    # Sample the 4 inner corner cells
    corners_val = [
        float(warped[20:32, 20:32].mean()),
        float(warped[20:32, 68:80].mean()),
        float(warped[68:80, 68:80].mean()),
        float(warped[68:80, 20:32].mean()),
    ]
    shift = int(np.argmax(corners_val))
    return np.roll(ordered, -shift, axis=0)


def detect_marker_corners(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Detect the largest square black-bordered fiducial marker quadrilateral."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours[:5]:
        if cv2.contourArea(c) < 2500:
            continue
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _order_quad_by_marker_bit(gray, approx.reshape(4, 2).astype(np.float32))
    return None


def render_ar_overlay(frame_bgr: np.ndarray, corners_2d: np.ndarray, title: str = "MSA HALL A") -> np.ndarray:
    """Estimate 6-DoF marker pose via solvePnP and project 3D axes + floating info plaque."""
    h, w = frame_bgr.shape[:2]
    f = float(w)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    obj_pts = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners_2d.astype(np.float64), K, dist)
    if not ok:
        return frame_bgr

    vis = frame_bgr.copy()
    # Outline detected marker base
    cv2.polylines(vis, [corners_2d.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 180), 3)

    # Project 3D coordinate axes popping out toward the camera (-Z)
    axes_3d = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [0, 0, -6]], dtype=np.float64)
    axes_2d, _ = cv2.projectPoints(axes_3d, rvec, tvec, K, dist)
    pts = axes_2d.reshape(-1, 2).astype(np.int32)
    origin = tuple(pts[0])
    cv2.line(vis, origin, tuple(pts[1]), (0, 0, 255), 4)   # X: Red
    cv2.line(vis, origin, tuple(pts[2]), (0, 255, 0), 4)   # Y: Green
    cv2.line(vis, origin, tuple(pts[3]), (255, 120, 0), 4) # Z: Blue

    # Project elevated floating AR exhibit card above the marker
    card_3d = np.array([[-1, -1, -6.5], [11, -1, -6.5], [11, 5.5, -6.5], [-1, 5.5, -6.5]], dtype=np.float64)
    card_2d, _ = cv2.projectPoints(card_3d, rvec, tvec, K, dist)
    card_pts = card_2d.reshape(-1, 2).astype(np.int32)

    # Draw vertical anchor struts from base to floating card
    base_pts = corners_2d.astype(np.int32)
    cv2.line(vis, tuple(base_pts[0]), tuple(card_pts[0]), (255, 220, 0), 2)
    cv2.line(vis, tuple(base_pts[1]), tuple(card_pts[1]), (255, 220, 0), 2)

    overlay = vis.copy()
    cv2.fillConvexPoly(overlay, card_pts, (28, 72, 42))
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0, vis)
    cv2.polylines(vis, [card_pts], True, (255, 230, 80), 2)

    tx, ty = int(card_pts[0][0]) + 10, int(card_pts[0][1]) + 28
    cv2.putText(vis, title, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(vis, "ENG. BUILDING | EST. 1996", (tx, ty + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 245, 220), 1)
    return vis


def generate_ar_orbit_frames(marker: np.ndarray, n_frames: int = 16) -> list[np.ndarray]:
    """Simulate a smooth camera viewpoint moving across the printed planar marker."""
    w, h = 640, 420
    s = marker.shape[0]
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    frames = []

    for i in range(n_frames):
        phase = (i / float(n_frames - 1)) * 2.0 - 1.0  # -1 to +1
        dx = int(48 * phase)
        dy = int(20 * np.sin(phase * np.pi))
        dst = np.float32(
            [
                [215 + dx, 140 + dy],
                [425 + dx * 0.7, 130 - dy // 2],
                [455 - dx * 0.2, 330 - dy // 2],
                [190 - dx * 0.3, 320 + dy],
            ]
        )
        bg = np.full((h, w, 3), (225, 228, 232), dtype=np.uint8)
        # Subtle desk texture grid
        for gx in range(0, w, 64):
            cv2.line(bg, (gx, 0), (gx, h), (208, 212, 218), 1)
        warped = cv2.warpPerspective(marker, cv2.getPerspectiveTransform(src, dst), (w, h), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)

        detected = detect_marker_corners(warped)
        if detected is not None:
            warped = render_ar_overlay(warped, detected)
        frames.append(warped)
    return frames
