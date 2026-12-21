from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.calibration import generate_calibration_views, run_camera_calibration
from src.stereo_depth import compute_stereo_depth, generate_stereo_pair


def banner_frame(img_bgr: np.ndarray, title: str) -> np.ndarray:
    out = cv2.resize(img_bgr, (640, 420))
    cv2.rectangle(out, (0, 0), (640, 38), (16, 16, 16), -1)
    cv2.putText(out, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="Camera Calibration & Stereo Depth Estimation Lab")
    parser.add_argument("--make-demo", action="store_true", help="Generate samples, comparisons, and animated GIF")
    args = parser.parse_args()

    Path("samples").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)

    # 1. Zhang's Camera Calibration & Radial Undistortion
    views = generate_calibration_views()
    cv2.imwrite("samples/checkerboard_distorted.png", views[0])
    corners_vis, calib_canvas, undistorted, calib_stats = run_camera_calibration(views)
    cv2.imwrite("assets/calibration.png", calib_canvas)
    print(f"Camera Calibration: {calib_stats}")

    # 2. Stereo SGBM Disparity & Metric Depth Estimation
    left, right = generate_stereo_pair()
    cv2.imwrite("samples/stereo_left.png", left)
    cv2.imwrite("samples/stereo_right.png", right)
    _, depth_vis, stereo_stats = compute_stereo_depth(left, right)

    top_l = cv2.resize(left, (320, 210))
    top_r = cv2.resize(right, (320, 210))
    bot_d = cv2.resize(depth_vis, (640, 210))
    cv2.putText(top_l, "Left Camera", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1)
    cv2.putText(top_r, "Right Camera (B=0.25m)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1)
    cv2.rectangle(bot_d, (0, 0), (640, 28), (16, 16, 16), -1)
    cv2.putText(
        bot_d,
        f"StereoSGBM Metric Depth Map | Overall MAE: {stereo_stats['overall_mae_m']:.3f} m | Valid: {stereo_stats['valid_region_pct']:.1f}%",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
    )
    depth_panel = np.vstack([np.hstack([top_l, top_r]), bot_d])
    cv2.imwrite("assets/depth_comparison.png", depth_panel)
    print(f"Stereo Depth Stats: {stereo_stats}")

    if args.make_demo:
        # Highlight stereo parallax by alternating left & right camera views
        slides = [
            banner_frame(corners_vis, "1. Checkerboard Corner Detection (9x6, Sub-Pixel)"),
            banner_frame(views[0], "2. Raw Distorted View (k1 = -0.34)"),
            banner_frame(undistorted, f"3. Calibrated Undistortion (RMS: {calib_stats['rms_px']:.3f} px)"),
            banner_frame(calib_canvas, "4. Side-by-Side Grid Rectification Check"),
            banner_frame(left, "5. Stereo Left Camera View"),
            banner_frame(right, "6. Stereo Right Camera View (Parallax Shift)"),
            banner_frame(depth_vis, f"7. Metric Depth Map (MAE: {stereo_stats['overall_mae_m']:.3f} m)"),
        ]
        pil_frames = [Image.fromarray(cv2.cvtColor(s, cv2.COLOR_BGR2RGB)) for s in slides]
        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=1350, loop=0)
        print("Generated samples/, assets/calibration.png, assets/depth_comparison.png, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
