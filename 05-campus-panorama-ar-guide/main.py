from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.ar_guide import create_custom_ar_marker, generate_ar_orbit_frames
from src.panorama import build_synthetic_campus_views, stitch_panorama


def make_banner(img_bgr: np.ndarray, title: str) -> np.ndarray:
    canvas = cv2.resize(img_bgr, (640, 420))
    cv2.rectangle(canvas, (0, 0), (640, 40), (18, 18, 18), -1)
    cv2.putText(canvas, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Campus Panorama Stitcher & AR Exhibit Guide")
    parser.add_argument("--make-demo", action="store_true", help="Run 3-view stitcher + AR solvePnP demo")
    args = parser.parse_args()

    Path("samples").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)

    # 1. Panorama stitching across 3 overlapping views
    views = build_synthetic_campus_views()
    for i, v in enumerate(views, start=1):
        cv2.imwrite(f"samples/campus_0{i}.jpg", v)

    pano, pair_stats, match_vis = stitch_panorama(views)
    cv2.imwrite("assets/panorama.jpg", pano)
    cv2.imwrite("assets/matches.jpg", match_vis)
    print(f"Panorama stitched: {pano.shape[1]}x{pano.shape[0]} px | Pair stats: {pair_stats}")

    # 2. AR marker generation + solvePnP animated overlay
    marker = create_custom_ar_marker(240)
    cv2.imwrite("samples/ar_marker.png", marker)
    ar_frames = generate_ar_orbit_frames(marker, n_frames=16)

    if args.make_demo:
        # Side-by-side strip of the 3 input photos
        strip = np.hstack([cv2.resize(v, (213, 140)) for v in views])
        strip_canvas = np.full((420, 640, 3), (28, 30, 34), dtype=np.uint8)
        strip_canvas[140:280, :639] = strip

        # Fit wide panorama cleanly onto a 640x420 letterbox frame
        ph, pw = pano.shape[:2]
        scale = min(640.0 / pw, 360.0 / ph)
        p_small = cv2.resize(pano, (int(pw * scale), int(ph * scale)))
        pano_canvas = np.full((420, 640, 3), (20, 22, 26), dtype=np.uint8)
        y0 = 40 + (380 - p_small.shape[0]) // 2
        x0 = (640 - p_small.shape[1]) // 2
        pano_canvas[y0 : y0 + p_small.shape[0], x0 : x0 + p_small.shape[1]] = p_small

        gif_frames = [
            make_banner(strip_canvas, "1. 3 Overlapping Campus Views"),
            make_banner(match_vis, "2. SIFT/ORB Matching + RANSAC Inliers"),
            make_banner(pano_canvas, "3. Feather-Blended Panorama"),
        ]
        # Repeat static panorama slides briefly, then run AR orbit frames
        pil_frames = [
            Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            for f in (gif_frames[0], gif_frames[0], gif_frames[1], gif_frames[1], gif_frames[2], gif_frames[2])
        ]
        for idx, af in enumerate(ar_frames):
            pil_frames.append(Image.fromarray(cv2.cvtColor(make_banner(af, f"4. AR Guide: solvePnP 3D Pose ({idx + 1}/16)"), cv2.COLOR_BGR2RGB)))

        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=260, loop=0)
        print("Generated samples/, assets/panorama.jpg, assets/matches.jpg, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
