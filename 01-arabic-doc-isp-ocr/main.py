from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.preprocess import (
    binarize_for_ocr,
    detect_document_corners,
    enhance_harsh_lighting,
    rectify_document,
    segment_characters,
)


def create_synthetic_sample(path: Path) -> np.ndarray:
    """Generate a tilted, shadowed sample luggage tag for immediate testing and demo GIF."""
    card = np.full((380, 620, 3), (240, 244, 248), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (620, 75), (20, 80, 40), -1)
    cv2.putText(card, "MSA CV - DOC & TAG SAMPLE", (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(card, "ID: HJ-2026-0491", (45, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (25, 25, 25), 3)
    cv2.putText(card, "GROUP: CAIRO-B14", (45, 235), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    cv2.putText(card, "GATE: T2-EAST", (45, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)

    bg = np.full((680, 900, 3), (42, 48, 56), dtype=np.uint8)
    src = np.array([[0, 0], [619, 0], [619, 379], [0, 379]], dtype=np.float32)
    dst = np.array([[160, 100], [770, 65], [835, 565], [105, 495]], dtype=np.float32)
    warped = cv2.warpPerspective(
        card, cv2.getPerspectiveTransform(src, dst), (900, 680), dst=bg, borderMode=cv2.BORDER_TRANSPARENT
    )

    yy, xx = np.mgrid[0:680, 0:900]
    shadow = np.clip((xx * 0.7 + yy * 0.6 - 380) / 240.0, 0.0, 1.0)
    lit = warped.astype(np.float32) * (0.28 + 0.92 * shadow)[:, :, None]
    lit[:, :, 0] *= 0.82
    sample = np.clip(lit, 0, 255).astype(np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sample)
    return sample


def save_demo_gif(stages: list[tuple[str, np.ndarray]], gif_path: Path) -> None:
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for title, img in stages:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        frame = cv2.resize(bgr, (640, 420))
        cv2.rectangle(frame, (0, 0), (640, 42), (18, 18, 18), -1)
        cv2.putText(frame, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=1200, loop=0)


def main():
    parser = argparse.ArgumentParser(description="Document Rectifier + Harsh-Light ISP + Arabic OCR CNN")
    parser.add_argument("--input", type=str, default="samples/sample_doc.jpg")
    parser.add_argument("--weights", type=str, default="weights/arabic_cnn.pth")
    parser.add_argument("--make-demo", action="store_true", help="Generate synthetic sample and assets/demo.gif")
    args = parser.parse_args()

    in_path = Path(args.input)
    img = create_synthetic_sample(in_path) if (args.make_demo or not in_path.exists()) else cv2.imread(str(in_path))

    corners, found = detect_document_corners(img)
    quad_vis = img.copy()
    cv2.polylines(quad_vis, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 0), 4)

    rectified = rectify_document(img, corners)
    enhanced = enhance_harsh_lighting(rectified)
    binary = binarize_for_ocr(enhanced)
    segments = segment_characters(binary)

    seg_vis = enhanced.copy()
    for (x, y, w, h), _ in segments:
        cv2.rectangle(seg_vis, (x, y), (x + w, y + h), (0, 0, 255), 2)

    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/enhanced.png", enhanced)
    cv2.imwrite("outputs/segmented.png", seg_vis)

    c_before = float(np.std(cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)))
    c_after = float(np.std(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)))
    print(f"Quad detected: {found} | RMS Contrast: {c_before:.1f} -> {c_after:.1f} | Segmented glyphs: {len(segments)}")

    w_path = Path(args.weights)
    if w_path.exists() and segments:
        import torch
        from src.model import ARABIC_CHARS, build_model

        ckpt = torch.load(w_path, map_location="cpu", weights_only=True)
        model = build_model(ckpt["arch"], ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        batch = torch.stack([torch.from_numpy(crop).float().unsqueeze(0) / 255.0 for _, crop in segments])
        with torch.no_grad():
            preds = model(batch).argmax(dim=1).tolist()
        decoded = "".join(ARABIC_CHARS[p] if p < len(ARABIC_CHARS) else "?" for p in preds)
        print(f"Predicted Arabic sequence ({len(preds)} chars): {decoded}")
    else:
        print("Tip: Run `python train.py --data data/ahcd` to train CNN weights for Arabic recognition.")

    if args.make_demo:
        save_demo_gif(
            [
                ("1. Harsh-Light Input", img),
                ("2. Detected 4 Corners", quad_vis),
                ("3. Homography Rectified", rectified),
                ("4. ISP WB + CLAHE Enhanced", enhanced),
                ("5. Character Segmentation", seg_vis),
            ],
            Path("assets/demo.gif"),
        )
        print("Generated samples/sample_doc.jpg and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
