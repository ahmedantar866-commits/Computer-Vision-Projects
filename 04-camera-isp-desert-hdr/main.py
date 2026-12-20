from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.hdr import build_desert_scene_linear, capture_exposure_bracket, merge_hdr_exposures, tonemap_reinhard
from src.isp import run_mini_isp, simulate_bayer_rggb


def label_frame(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = cv2.resize(img_bgr, (640, 420))
    cv2.rectangle(out, (0, 0), (640, 40), (16, 16, 16), -1)
    cv2.putText(out, text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="Camera Mini-ISP & Multi-Exposure Desert HDR Pipeline")
    parser.add_argument("--make-demo", action="store_true", help="Generate sample bracket, comparison grid, and demo GIF")
    args = parser.parse_args()

    Path("samples").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    linear_scene = build_desert_scene_linear(640, 420)
    ev_stops = (-2.5, 0.0, 2.5)
    brackets = capture_exposure_bracket(linear_scene, ev_stops=ev_stops)

    cv2.imwrite("samples/sample_under.jpg", brackets[0])
    cv2.imwrite("samples/sample_mid.jpg", brackets[1])
    cv2.imwrite("samples/sample_over.jpg", brackets[2])

    # Run Mini-ISP on middle exposure
    bayer = simulate_bayer_rggb(brackets[1], black_level=16)
    isp_stages = run_mini_isp(bayer, black_level=16, wb_strength=1.0, gamma=2.2)

    # Merge HDR bracket & tone-map
    hdr_rgb, hdr_stats = merge_hdr_exposures(brackets, ev_stops=ev_stops)
    fused_bgr = tonemap_reinhard(hdr_rgb, exposure=1.5, out_gamma=2.2)
    cv2.imwrite("outputs/hdr_fused.png", fused_bgr)

    # Save 2x2 comparison grid (3 brackets + fused HDR)
    tiles = [
        cv2.resize(label_frame(brackets[0], "-2.5 EV (Highlights Saved)"), (480, 315)),
        cv2.resize(label_frame(brackets[1], "0.0 EV (Balanced Mid-tones)"), (480, 315)),
        cv2.resize(label_frame(brackets[2], "+2.5 EV (Shadows Lifted)"), (480, 315)),
        cv2.resize(label_frame(fused_bgr, "Fused HDR + Reinhard Tone-Map"), (480, 315)),
    ]
    top_row = np.hstack([tiles[0], tiles[1]])
    bot_row = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top_row, bot_row])
    cv2.imwrite("assets/hdr_comparison.png", grid)

    if args.make_demo:
        seq = [(k, v) for k, v in isp_stages.items()] + [
            ("5. Bracket: -2.5 EV / 0 EV / +2.5 EV", grid),
            ("6. Final Desert HDR (Tone-Mapped)", fused_bgr),
        ]
        pil_frames = [Image.fromarray(cv2.cvtColor(label_frame(im, title), cv2.COLOR_BGR2RGB)) for title, im in seq]
        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=1350, loop=0)
        print("Generated samples/, assets/hdr_comparison.png, and assets/demo.gif successfully.")

    print(f"HDR Stats: {hdr_stats} | Saved outputs/hdr_fused.png")


if __name__ == "__main__":
    main()
