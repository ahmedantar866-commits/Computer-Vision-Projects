from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.coins import create_synthetic_coins_scene, measure_and_count_coins
from src.omr_grader import create_synthetic_skewed_omr, grade_omr_sheet


def letterbox_banner(img_bgr: np.ndarray, title: str, w: int = 640, h: int = 420) -> np.ndarray:
    canvas = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
    ih, iw = img_bgr.shape[:2]
    scale = min(w / float(iw), (h - 42) / float(ih))
    nw, nh = max(int(iw * scale), 1), max(int(ih * scale), 1)
    resized = cv2.resize(img_bgr, (nw, nh))
    x0 = (w - nw) // 2
    y0 = 42 + (h - 42 - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    cv2.rectangle(canvas, (0, 0), (w, 40), (16, 16, 16), -1)
    cv2.putText(canvas, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Coin Metrology Counter & Skewed OMR Exam Grader")
    parser.add_argument("--make-demo", action="store_true", help="Generate sample inputs, graded outputs, and demo GIF")
    args = parser.parse_args()

    Path("samples").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)

    # 1. Coin Metrology
    coins_raw = create_synthetic_coins_scene()
    cv2.imwrite("samples/sample_coins.jpg", coins_raw)
    coins_vis, coin_stats = measure_and_count_coins(coins_raw, ref_width_mm=85.6)
    cv2.imwrite("assets/coins_graded.png", coins_vis)
    print(f"Coin Metrology: {coin_stats}")

    # 2. Skewed OMR Exam Grader
    omr_raw, key = create_synthetic_skewed_omr()
    cv2.imwrite("samples/sample_omr_skewed.jpg", omr_raw)
    omr_rect, omr_graded, omr_stats = grade_omr_sheet(omr_raw, answer_key=key)
    cv2.imwrite("assets/omr_graded.png", omr_graded)
    print(f"OMR Grader: {omr_stats}")

    if args.make_demo:
        stages = [
            ("1. Reference Card + Coins Input", coins_raw),
            ("2. Calibrated Sizing & Total Value", coins_vis),
            ("3. Skewed OMR Exam Sheet Input", omr_raw),
            ("4. Perspective-Rectified OMR Sheet", omr_rect),
            ("5. Auto-Graded Sheet (OK / WRONG / MULTI)", omr_graded),
        ]
        pil_frames = [Image.fromarray(cv2.cvtColor(letterbox_banner(im, t), cv2.COLOR_BGR2RGB)) for t, im in stages]
        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=1450, loop=0)
        print("Generated samples/, assets/coins_graded.png, assets/omr_graded.png, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
