from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.dense_farneback import (
    compute_farneback_flow,
    draw_flow_quiver,
    evaluate_flow_epe,
    flow_to_hsv_bgr,
    flow_to_speed_heatmap,
)
from src.scene import generate_motion_sequence
from src.sparse_lk import SparseLKTracker


def label_tile(img_bgr: np.ndarray, title: str, tw: int = 320, th: int = 210) -> np.ndarray:
    tile = cv2.resize(img_bgr, (tw, th))
    cv2.rectangle(tile, (0, 0), (tw, 26), (16, 16, 16), -1)
    cv2.putText(tile, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    return tile


def main():
    parser = argparse.ArgumentParser(description="Optical Flow Motion Lab (Sparse LK & Dense Farneback)")
    parser.add_argument("--make-demo", action="store_true", help="Generate comparison PNGs and animated dashboard GIF")
    args = parser.parse_args()

    Path("assets").mkdir(exist_ok=True)

    frames, meta_list = generate_motion_sequence(24)
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for fr in frames]

    tracker = SparseLKTracker(max_trail=10, fb_thresh=1.5, min_tracks=60)
    dashboards: list[np.ndarray] = []
    epes: list[float] = []
    lk_snap = frames[0]
    dense_snap = frames[0]
    last_lk_stats = {}

    for t in range(1, len(frames)):
        lk_vis, lk_stats = tracker.update(grays[t - 1], grays[t], frames[t])
        last_lk_stats = lk_stats

        flow = compute_farneback_flow(grays[t - 1], grays[t])
        quiver_vis = draw_flow_quiver(frames[t - 1], flow, step=20, min_mag=0.6)
        hsv_vis = flow_to_hsv_bgr(flow, mag_scale=28.0)
        heat_vis = flow_to_speed_heatmap(flow, max_speed=8.0)

        # Target positions at prev frame t-1 align with flow[t-1 -> t] coordinates
        epe = evaluate_flow_epe(flow, meta_list[t])
        epes.append(epe)

        dash = np.vstack(
            [
                np.hstack([
                    label_tile(frames[t], f"Input Frame {t:02d}/{len(frames) - 1}"),
                    label_tile(lk_vis, f"Sparse LK ({lk_stats['moving_tracks']} moving)"),
                ]),
                np.hstack([
                    label_tile(quiver_vis, f"Farneback Quiver (EPE {epe:.2f} px)"),
                    label_tile(hsv_vis, "Dense Flow HSV (Angle + Speed)"),
                ]),
            ]
        )
        dashboards.append(dash)

        if t == 14:
            lk_snap = lk_vis.copy()
            cv2.rectangle(lk_snap, (10, 10), (385, 44), (16, 16, 16), -1)
            cv2.putText(
                lk_snap,
                f"Moving: {lk_stats['moving_tracks']} | Mean Spd: {lk_stats['mean_moving_speed']:.2f} px/f",
                (18, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (0, 255, 180),
                2,
            )
            dense_snap = np.vstack(
                [
                    np.hstack([
                        label_tile(frames[t], "Input Textured Scene"),
                        label_tile(quiver_vis, f"Farneback Quiver (EPE {epe:.2f} px)"),
                    ]),
                    np.hstack([
                        label_tile(hsv_vis, "HSV Flow (Angle & Magnitude)"),
                        label_tile(heat_vis, "Speed Heatmap (Inferno)"),
                    ]),
                ]
            )

    cv2.imwrite("assets/sparse_lk.png", lk_snap)
    cv2.imwrite("assets/dense_flow.png", dense_snap)

    mean_epe = float(np.mean(epes))
    print(f"Sparse LK final stats: {last_lk_stats}")
    print(f"Dense Farneback Mean EPE across sequence: {mean_epe:.2f} px/frame")

    if args.make_demo:
        pil_frames = [Image.fromarray(cv2.cvtColor(d, cv2.COLOR_BGR2RGB)) for d in dashboards]
        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=130, loop=0)
        print("Generated assets/sparse_lk.png, assets/dense_flow.png, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
