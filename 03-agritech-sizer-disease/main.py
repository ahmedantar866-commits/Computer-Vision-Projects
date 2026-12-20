from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.sizer import measure_produce


def create_synthetic_produce_sample(path: Path) -> np.ndarray:
    """Create a flat-surface scene with an 8.56 cm reference card and a tomato."""
    img = np.full((420, 640, 3), (65, 70, 72), dtype=np.uint8)
    # White credit-card sized reference object (8.56 cm -> 214 px => 25 px/cm)
    cv2.rectangle(img, (45, 130), (259, 265), (242, 242, 242), -1)
    cv2.putText(img, "REF CARD 8.56cm", (62, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 2)
    # Ripe tomato (~6.8 x 6.2 cm)
    cv2.ellipse(img, (455, 215), (85, 78), 0, 0, 360, (32, 42, 215), -1)
    cv2.ellipse(img, (430, 185), (20, 12), -30, 0, 360, (85, 95, 240), -1)
    cv2.circle(img, (455, 145), 10, (35, 120, 45), -1)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return img


def create_synthetic_leaf_vis() -> np.ndarray:
    """Visual card demonstrating foliar disease spot localization."""
    leaf = np.full((420, 640, 3), (45, 50, 48), dtype=np.uint8)
    cv2.ellipse(leaf, (320, 225), (170, 105), -15, 0, 360, (42, 150, 52), -1)
    cv2.line(leaf, (165, 265), (475, 185), (75, 185, 80), 4)
    spots = [(265, 205, 18), (355, 245, 22), (390, 190, 15)]
    for cx, cy, r in spots:
        cv2.circle(leaf, (cx, cy), r, (30, 65, 135), -1)
        cv2.circle(leaf, (cx, cy), r + 4, (0, 255, 255), 2)
    cv2.putText(leaf, "Leaf Diagnosis: Early Blight (CNN vs kNN)", (18, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return leaf


def main():
    parser = argparse.ArgumentParser(description="AgriTech Produce Sizer & Leaf Disease Demo")
    parser.add_argument("--input", type=str, default="samples/sample_produce.jpg")
    parser.add_argument("--ref-width", type=float, default=8.56, help="Reference card width in cm")
    parser.add_argument("--make-demo", action="store_true")
    args = parser.parse_args()

    in_path = Path(args.input)
    img = create_synthetic_produce_sample(in_path) if (args.make_demo or not in_path.exists()) else cv2.imread(str(in_path))

    measured_vis, metrics = measure_produce(img, ref_width_cm=args.ref_width)
    print(f"Produce Measurement: {metrics}")

    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/measured_produce.png", measured_vis)

    if args.make_demo:
        Path("assets").mkdir(exist_ok=True)
        leaf_vis = create_synthetic_leaf_vis()
        stages = [
            ("1. Calibrated Produce Input", img),
            ("2. Photogrammetric Sizing & Ripeness", measured_vis),
            ("3. Crop Leaf Disease Detection", leaf_vis),
        ]
        frames = []
        for title, fr in stages:
            canvas = cv2.resize(fr, (640, 420))
            cv2.rectangle(canvas, (0, 0), (640, 42), (18, 18, 18), -1)
            cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
            frames.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
        frames[0].save("assets/demo.gif", save_all=True, append_images=frames[1:], duration=1400, loop=0)
        print("Generated samples/sample_produce.jpg and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
