from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.fft_denoise import (
    add_periodic_noise,
    compute_psnr,
    create_synthetic_archive_scene,
    fft_auto_notch_filter,
)
from src.inpaint import (
    damage_photo_with_scratches,
    detect_bright_scratches_tophat,
    make_vintage_color,
    run_inpainting_benchmark,
)


def label_tile(img: np.ndarray, title: str, tw: int = 320, th: int = 210) -> np.ndarray:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    tile = cv2.resize(bgr, (tw, th))
    cv2.rectangle(tile, (0, 0), (tw, 28), (18, 18, 18), -1)
    cv2.putText(tile, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return tile


def banner_frame(img: np.ndarray, title: str) -> np.ndarray:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    out = cv2.resize(bgr, (640, 420))
    cv2.rectangle(out, (0, 0), (640, 38), (16, 16, 16), -1)
    cv2.putText(out, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="2D FFT Auto-Notch Restoration & Photo Inpainting")
    parser.add_argument("--make-demo", action="store_true", help="Generate samples, comparisons, and demo GIF")
    args = parser.parse_args()

    Path("samples").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)

    # 1. Frequency-domain FFT Auto-Notch Restoration
    clean_gray = create_synthetic_archive_scene()
    noisy_gray = add_periodic_noise(clean_gray)
    restored_gray, spec_before, spec_after, spikes = fft_auto_notch_filter(noisy_gray)

    psnr_noisy = compute_psnr(clean_gray, noisy_gray)
    psnr_fft = compute_psnr(clean_gray, restored_gray)
    cv2.imwrite("samples/sample_noisy_fft.png", noisy_gray)

    fft_grid = np.vstack(
        [
            np.hstack([
                label_tile(noisy_gray, f"Noisy Input ({psnr_noisy:.1f} dB)"),
                label_tile(spec_before, f"2D DFT Spectrum ({len(spikes)} spikes)"),
            ]),
            np.hstack([
                label_tile(spec_after, "Notched DFT Spectrum"),
                label_tile(restored_gray, f"FFT Restored ({psnr_fft:.1f} dB)"),
            ]),
        ]
    )
    cv2.imwrite("assets/fft_restoration.png", fft_grid)
    print(f"FFT Notch | Spikes: {len(spikes)} | PSNR: {psnr_noisy:.2f} dB -> {psnr_fft:.2f} dB")

    # 2. Spatial Inpainting Benchmark (Telea vs Navier-Stokes)
    clean_bgr = make_vintage_color(clean_gray)
    damaged_bgr, mask = damage_photo_with_scratches(clean_bgr)
    auto_mask = detect_bright_scratches_tophat(damaged_bgr)
    telea_bgr, ns_bgr = run_inpainting_benchmark(damaged_bgr, mask)

    psnr_dmg = compute_psnr(clean_bgr, damaged_bgr)
    psnr_telea = compute_psnr(clean_bgr, telea_bgr)
    psnr_ns = compute_psnr(clean_bgr, ns_bgr)
    cv2.imwrite("samples/sample_damaged.png", damaged_bgr)

    mask_cov = 100.0 * float(np.mean(mask > 0))
    inp_grid = np.vstack(
        [
            np.hstack([
                label_tile(damaged_bgr, f"Damaged ({psnr_dmg:.1f} dB)"),
                label_tile(auto_mask, f"Auto Top-Hat Scratch Mask"),
            ]),
            np.hstack([
                label_tile(telea_bgr, f"Telea Inpaint ({psnr_telea:.1f} dB)"),
                label_tile(ns_bgr, f"Navier-Stokes ({psnr_ns:.1f} dB)"),
            ]),
        ]
    )
    cv2.imwrite("assets/inpaint_comparison.png", inp_grid)
    print(
        f"Inpainting | Mask: {mask_cov:.2f}% | Damaged: {psnr_dmg:.2f} dB | "
        f"Telea: {psnr_telea:.2f} dB | NS: {psnr_ns:.2f} dB"
    )

    if args.make_demo:
        slides = [
            banner_frame(noisy_gray, f"1. Periodic Interference Input ({psnr_noisy:.1f} dB)"),
            banner_frame(spec_before, f"2. 2D DFT Spectrum - {len(spikes)} Auto-Detected Spikes"),
            banner_frame(spec_after, "3. Gaussian Notch-Reject Filtering"),
            banner_frame(restored_gray, f"4. Inverse FFT Restored ({psnr_fft:.1f} dB)"),
            banner_frame(damaged_bgr, f"5. Scratched Archival Photo ({psnr_dmg:.1f} dB)"),
            banner_frame(telea_bgr, f"6. Telea Inpainting ({psnr_telea:.1f} dB)"),
            banner_frame(ns_bgr, f"7. Navier-Stokes Inpainting ({psnr_ns:.1f} dB)"),
        ]
        pil_frames = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in slides]
        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=1300, loop=0)
        print("Generated samples/, assets/fft_restoration.png, assets/inpaint_comparison.png, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
