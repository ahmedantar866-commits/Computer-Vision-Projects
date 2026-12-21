from __future__ import annotations
import cv2
import numpy as np


PATTERN_SIZE = (9, 6)  # Inner corners (cols, rows) for a 10x7 square board
SQUARE_MM = 30.0
IMG_W, IMG_H = 640, 420

K_GT = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 210.0], [0.0, 0.0, 1.0]], dtype=np.float64)
DIST_GT = np.array([-0.34, 0.10, 0.0, 0.0, 0.0], dtype=np.float64)


def _subdivide_rect(x0: float, y0: float, x1: float, y1: float, steps: int = 5) -> np.ndarray:
    """Return dense 3D perimeter points so barrel distortion curves board edges smoothly."""
    pts = []
    for t in np.linspace(0.0, 1.0, steps, endpoint=False):
        pts.append([x0 + t * (x1 - x0), y0, 0.0])
    for t in np.linspace(0.0, 1.0, steps, endpoint=False):
        pts.append([x1, y0 + t * (y1 - y0), 0.0])
    for t in np.linspace(0.0, 1.0, steps, endpoint=False):
        pts.append([x1 - t * (x1 - x0), y1, 0.0])
    for t in np.linspace(0.0, 1.0, steps, endpoint=False):
        pts.append([x0, y1 - t * (y1 - y0), 0.0])
    return np.array(pts, dtype=np.float64)


def _build_inner_corner_object_points() -> np.ndarray:
    cols, rows = PATTERN_SIZE
    x_c = 5.0 * SQUARE_MM
    y_c = 3.5 * SQUARE_MM
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            objp[idx] = [(c + 1) * SQUARE_MM - x_c, (r + 1) * SQUARE_MM - y_c, 0.0]
            idx += 1
    return objp


def _render_distorted_board(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    img = np.full((IMG_H, IMG_W, 3), (128, 134, 142), dtype=np.uint8)
    x_c = 5.0 * SQUARE_MM
    y_c = 3.5 * SQUARE_MM

    # Quiet white outer border
    border_3d = _subdivide_rect(-0.8 * SQUARE_MM - x_c, -0.8 * SQUARE_MM - y_c, 10.8 * SQUARE_MM - x_c, 7.8 * SQUARE_MM - y_c, steps=8)
    b_2d, _ = cv2.projectPoints(border_3d, rvec, tvec, K_GT, DIST_GT)
    cv2.fillPoly(img, [b_2d.reshape(-1, 2).astype(np.int32)], (246, 246, 246))

    # 10x7 checkerboard squares
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                sq_3d = _subdivide_rect(
                    c * SQUARE_MM - x_c,
                    r * SQUARE_MM - y_c,
                    (c + 1) * SQUARE_MM - x_c,
                    (r + 1) * SQUARE_MM - y_c,
                    steps=4,
                )
                sq_2d, _ = cv2.projectPoints(sq_3d, rvec, tvec, K_GT, DIST_GT)
                cv2.fillPoly(img, [sq_2d.reshape(-1, 2).astype(np.int32)], (22, 22, 24))
    return img


def generate_calibration_views() -> list[np.ndarray]:
    """Render 8 diverse tilted checkerboard poses with radial barrel distortion."""
    poses = [
        ((0.02, -0.02, 0.00), (0.0, 0.0, 440.0)),
        ((0.26, -0.24, 0.08), (-35.0, -15.0, 470.0)),
        ((-0.28, 0.22, -0.09), (32.0, 12.0, 465.0)),
        ((0.20, 0.30, 0.14), (20.0, -24.0, 480.0)),
        ((-0.22, -0.26, -0.12), (-25.0, 18.0, 485.0)),
        ((0.34, 0.05, 0.04), (10.0, 22.0, 490.0)),
        ((-0.05, -0.34, 0.10), (-40.0, 0.0, 475.0)),
        ((0.12, 0.14, -0.18), (0.0, -10.0, 430.0)),
    ]
    views: list[np.ndarray] = []
    for rv, tv in poses:
        rvec = np.array(rv, dtype=np.float64).reshape(3, 1)
        tvec = np.array(tv, dtype=np.float64).reshape(3, 1)
        views.append(_render_distorted_board(rvec, tvec))
    return views


def _draw_straight_reference_grid(img_bgr: np.ndarray) -> np.ndarray:
    out = img_bgr.copy()
    for x in range(80, IMG_W, 80):
        cv2.line(out, (x, 0), (x, IMG_H), (0, 210, 255), 1)
    for y in range(70, IMG_H, 70):
        cv2.line(out, (0, y), (IMG_W, y), (0, 210, 255), 1)
    return out


def run_camera_calibration(views: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run Zhang's calibration, undistort the strongest-distortion pose, and report metrics."""
    objp = _build_inner_corner_object_points()
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    corners_vis = views[0].copy()
    for idx, view in enumerate(views):
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, flags)
        if not ok:
            continue
        corners_arr = corners.reshape(-1, 1, 2).astype(np.float32)
        refined = cv2.cornerSubPix(gray, corners_arr, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(refined)
        if idx == 1:
            cv2.drawChessboardCorners(corners_vis, PATTERN_SIZE, refined, ok)

    if len(objpoints) < 3:
        raise RuntimeError(f"Calibration failed: detected only {len(objpoints)} valid views.")

    rms, K_est, dist_est, _, _ = cv2.calibrateCamera(objpoints, imgpoints, (IMG_W, IMG_H), None, None)

    sample = views[0]
    undistorted = cv2.undistort(sample, K_est, dist_est)

    # Side-by-side comparison with straight reference grid lines
    left = _draw_straight_reference_grid(sample)
    right = _draw_straight_reference_grid(undistorted)
    left = cv2.resize(left, (320, 210))
    right = cv2.resize(right, (320, 210))

    canvas = np.full((420, 640, 3), (20, 22, 26), dtype=np.uint8)
    canvas[88:298, 0:320] = left
    canvas[88:298, 320:640] = right
    cv2.putText(canvas, "Raw Distorted (Barrel Curve)", (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 200, 255), 1)
    cv2.putText(canvas, "Calibrated Undistorted", (340, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1)

    d_flat = dist_est.ravel()
    fx, fy = float(K_est[0, 0]), float(K_est[1, 1])
    cx, cy = float(K_est[0, 2]), float(K_est[1, 2])
    k1, k2 = float(d_flat[0]), float(d_flat[1])

    cv2.putText(
        canvas,
        f"Views: {len(objpoints)}/{len(views)} | RMS Reproj Err: {rms:.3f} px",
        (16, 342),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        canvas,
        f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} | k1={k1:.3f} k2={k2:.3f}",
        (16, 378),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 180),
        1,
    )

    stats = {
        "detected_views": len(objpoints),
        "total_views": len(views),
        "rms_px": round(float(rms), 4),
        "fx": round(fx, 1),
        "fy": round(fy, 1),
        "cx": round(cx, 1),
        "cy": round(cy, 1),
        "k1": round(k1, 3),
        "k2": round(k2, 3),
    }
    return corners_vis, canvas, undistorted, stats
