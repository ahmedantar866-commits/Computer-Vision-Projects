from __future__ import annotations
import cv2
import numpy as np


STEREO_W, STEREO_H = 640, 420
FOCAL_PX = 520.0
BASELINE_M = 0.25
FB = FOCAL_PX * BASELINE_M  # 130.0 px * m
NUM_DISPARITIES = 96

# Ground-truth plane layout (left-camera coordinates)
WALL_DEPTH_M = 5.0
WALL_DISP = int(round(FB / WALL_DEPTH_M))       # 26 px

CRATE_DEPTH_M = 2.6
CRATE_DISP = int(round(FB / CRATE_DEPTH_M))     # 50 px
CRATE_BOX = (160, 115, 315, 345)

SIGN_DEPTH_M = 1.625
SIGN_DISP = int(round(FB / SIGN_DEPTH_M))       # 80 px
SIGN_BOX = (415, 95, 585, 330)


def _add_textured_grain(
    base_bgr: np.ndarray,
    rng: np.random.Generator,
    amp: int = 34,
) -> np.ndarray:
    """Blend crisp non-periodic noise so block matching resolves every pixel uniquely."""
    noise = rng.integers(-amp, amp + 1, size=base_bgr.shape, dtype=np.int16)
    noise = cv2.GaussianBlur(noise.astype(np.float32), (3, 3), 0.7)
    return np.clip(base_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_stereo_pair() -> tuple[np.ndarray, np.ndarray]:
    """Generate a calibrated rectified stereo pair with 3 known depth planes."""
    rng = np.random.default_rng(123)
    buf_w = STEREO_W + WALL_DISP + 16

    # 1. Background textured brick/concrete wall (Z = 5.0 m -> d = 26 px)
    wall = np.full((STEREO_H, buf_w, 3), (96, 108, 124), dtype=np.uint8)
    for y in range(0, STEREO_H, 28):
        cv2.line(wall, (0, y), (buf_w, y), (74, 82, 94), 2)
        shift = 24 if (y // 28) % 2 else 0
        for x in range(shift, buf_w, 48):
            cv2.line(wall, (x, y), (x, y + 28), (74, 82, 94), 2)
    wall = _add_textured_grain(wall, rng, amp=36)

    left = wall[:, :STEREO_W].copy()
    right = wall[:, WALL_DISP : WALL_DISP + STEREO_W].copy()

    # 2. Mid-ground wooden crate (Z = 2.6 m -> d = 50 px)
    cx1, cy1, cx2, cy2 = CRATE_BOX
    cw, ch = cx2 - cx1, cy2 - cy1
    crate = np.full((ch, cw, 3), (62, 122, 182), dtype=np.uint8)
    for y in range(0, ch, 26):
        cv2.line(crate, (0, y), (cw, y), (42, 86, 134), 2)
    cv2.line(crate, (0, 0), (cw, ch), (48, 92, 140), 5)
    cv2.line(crate, (cw, 0), (0, ch), (48, 92, 140), 5)
    cv2.rectangle(crate, (2, 2), (cw - 3, ch - 3), (32, 58, 92), 4)
    cv2.putText(crate, "MID 2.6m", (22, ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 245, 250), 2)
    crate = _add_textured_grain(crate, rng, amp=32)

    left[cy1:cy2, cx1:cx2] = crate
    right[cy1:cy2, cx1 - CRATE_DISP : cx2 - CRATE_DISP] = crate

    # 3. Foreground exhibition signboard (Z = 1.625 m -> d = 80 px)
    sx1, sy1, sx2, sy2 = SIGN_BOX
    sw, sh = sx2 - sx1, sy2 - sy1
    sign = np.full((sh, sw, 3), (78, 168, 98), dtype=np.uint8)
    cv2.rectangle(sign, (8, 8), (sw - 8, sh - 8), (235, 245, 238), 3)
    cv2.circle(sign, (sw // 2, sh // 2 - 28), 38, (242, 198, 52), -1)
    cv2.circle(sign, (sw // 2, sh // 2 - 28), 22, (48, 98, 62), -1)
    cv2.putText(sign, "NEAR", (48, sh - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (250, 255, 250), 2)
    cv2.putText(sign, "1.63m", (42, sh - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (250, 255, 250), 2)
    sign = _add_textured_grain(sign, rng, amp=30)

    left[sy1:sy2, sx1:sx2] = sign
    right[sy1:sy2, sx1 - SIGN_DISP : sx2 - SIGN_DISP] = sign

    return left, right


def compute_stereo_depth(left_bgr: np.ndarray, right_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute dense disparity via StereoSGBM, convert to metric depth, and measure ROI MAE."""
    left_g = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_g = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    block_size = 7
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=NUM_DISPARITIES,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = sgbm.compute(left_g, right_g).astype(np.float32) / 16.0

    valid = disp > 1.0
    depth_m = np.zeros_like(disp)
    depth_m[valid] = FB / disp[valid]

    # Colorized disparity/proximity heatmap (brighter = closer)
    disp_u8 = np.clip((disp / float(NUM_DISPARITIES)) * 255.0, 0, 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(disp_u8, cv2.COLORMAP_INFERNO)
    depth_vis[~valid] = (20, 22, 26)

    # Evaluate depth accuracy strictly inside clean unoccluded interiors
    rois = {
        "wall": ((330, 30, 560, 75), WALL_DEPTH_M),
        "crate": ((180, 145, 295, 315), CRATE_DEPTH_M),
        "sign": ((435, 120, 565, 305), SIGN_DEPTH_M),
    }

    plane_stats: dict[str, dict] = {}
    all_errs: list[np.ndarray] = []
    for name, ((x1, y1, x2, y2), z_true) in rois.items():
        roi_d = depth_m[y1:y2, x1:x2]
        roi_v = valid[y1:y2, x1:x2]
        if np.any(roi_v):
            est_vals = roi_d[roi_v]
            errs = np.abs(est_vals - z_true)
            mae = float(np.mean(errs))
            med = float(np.median(est_vals))
            all_errs.append(errs)
        else:
            mae, med = 0.0, 0.0

        plane_stats[name] = {
            "true_m": z_true,
            "est_median_m": round(med, 3),
            "mae_m": round(mae, 3),
        }
        cv2.rectangle(depth_vis, (x1, y1), (x2, y2), (0, 255, 180), 1)
        cv2.putText(depth_vis, f"{med:.2f}m", (x1 + 6, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 1)

    overall_mae = float(np.mean(np.concatenate(all_errs))) if all_errs else 0.0
    valid_pct = 100.0 * float(np.mean(valid[:, NUM_DISPARITIES:]))

    stats = {
        "overall_mae_m": round(overall_mae, 3),
        "valid_region_pct": round(valid_pct, 1),
        "planes": plane_stats,
    }
    return disp, depth_vis, stats
