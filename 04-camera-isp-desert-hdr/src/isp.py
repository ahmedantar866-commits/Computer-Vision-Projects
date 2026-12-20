from __future__ import annotations
import cv2
import numpy as np


def simulate_bayer_rggb(img_bgr: np.ndarray, black_level: int = 16) -> np.ndarray:
    """Convert an 8-bit BGR image into a single-channel simulated RGGB Bayer RAW frame."""
    h, w = img_bgr.shape[:2]
    h, w = h - (h % 2), w - (w % 2)
    rgb = cv2.cvtColor(img_bgr[:h, :w], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # Approximate linearization before mosaicing
    linear_rgb = np.power(np.clip(rgb, 0.0, 1.0), 2.2)

    bayer = np.zeros((h, w), dtype=np.float32)
    bayer[0::2, 0::2] = linear_rgb[0::2, 0::2, 0]  # R
    bayer[0::2, 1::2] = linear_rgb[0::2, 1::2, 1]  # G (R row)
    bayer[1::2, 0::2] = linear_rgb[1::2, 0::2, 1]  # G (B row)
    bayer[1::2, 1::2] = linear_rgb[1::2, 1::2, 2]  # B

    offset = float(black_level) / 255.0
    bayer_raw = bayer * (1.0 - offset) + offset
    return np.clip(bayer_raw * 255.0, 0, 255).astype(np.uint8)


def subtract_black_level(bayer_u8: np.ndarray, black_level: int = 16) -> np.ndarray:
    """Remove sensor dark-current black level and rescale to [0, 1]."""
    bl = float(min(max(black_level, 0), 200))
    shifted = bayer_u8.astype(np.float32) - bl
    scaled = shifted / max(255.0 - bl, 1.0)
    return np.clip(scaled, 0.0, 1.0)


def demosaic_rggb_bilinear(bayer_norm: np.ndarray) -> np.ndarray:
    """Pure NumPy/OpenCV normalized bilinear demosaicing for an RGGB Bayer array (returns RGB float32)."""
    h, w = bayer_norm.shape
    r_mask = np.zeros((h, w), dtype=np.float32)
    g_mask = np.zeros((h, w), dtype=np.float32)
    b_mask = np.zeros((h, w), dtype=np.float32)

    r_mask[0::2, 0::2] = 1.0
    g_mask[0::2, 1::2] = 1.0
    g_mask[1::2, 0::2] = 1.0
    b_mask[1::2, 1::2] = 1.0

    k_rb = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=np.float32)
    k_g = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)

    def interp(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        num = cv2.filter2D(bayer_norm * mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        den = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        return num / np.maximum(den, 1e-6)

    r = interp(r_mask, k_rb)
    g = interp(g_mask, k_g)
    b = interp(b_mask, k_rb)
    return np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0)


def apply_white_balance(rgb_float: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Gray-World white balance applied in linear RGB space."""
    if strength <= 0.0:
        return rgb_float.copy()
    means = [max(float(rgb_float[:, :, c].mean()), 1e-5) for c in range(3)]
    gray_mean = sum(means) / 3.0
    out = rgb_float.copy()
    for c in range(3):
        gain = 1.0 + strength * ((gray_mean / means[c]) - 1.0)
        out[:, :, c] *= gain
    return np.clip(out, 0.0, 1.0)


def apply_gamma_encode(rgb_float: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Encode linear RGB values into display-referred sRGB-like 8-bit BGR."""
    gamma = max(float(gamma), 0.2)
    encoded = np.power(np.clip(rgb_float, 0.0, 1.0), 1.0 / gamma)
    u8_rgb = np.clip(encoded * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR)


def run_mini_isp(
    bayer_u8: np.ndarray,
    black_level: int = 16,
    wb_strength: float = 1.0,
    gamma: float = 2.2,
) -> dict[str, np.ndarray]:
    """Execute the full Lab 9 mini-ISP pipeline and return BGR visual snapshots for every stage."""
    bayer_vis = cv2.cvtColor(bayer_u8, cv2.COLOR_GRAY2BGR)
    bl_norm = subtract_black_level(bayer_u8, black_level=black_level)
    rgb_demosaic = demosaic_rggb_bilinear(bl_norm)
    rgb_wb = apply_white_balance(rgb_demosaic, strength=wb_strength)

    demosaic_bgr = cv2.cvtColor(np.clip(rgb_demosaic * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    wb_bgr = cv2.cvtColor(np.clip(rgb_wb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    final_bgr = apply_gamma_encode(rgb_wb, gamma=gamma)

    return {
        "1. Simulated Bayer RAW": bayer_vis,
        "2. Black-Level + Demosaic": demosaic_bgr,
        "3. Gray-World White Balance": wb_bgr,
        "4. Gamma-Encoded Output": final_bgr,
    }
