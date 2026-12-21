from __future__ import annotations
import cv2
import numpy as np


def compute_psnr(ref: np.ndarray, test: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def create_synthetic_archive_scene(w: int = 640, h: int = 420) -> np.ndarray:
    """Create a crisp architectural grayscale scene in [52, 200] so sine noise stays unclipped."""
    img = np.full((h, w), 182, dtype=np.uint8)
    # Soft vertical sky gradient
    for y in range(210):
        img[y, :] = int(198 - 22 * (y / 210.0))

    # Courtyard ground plane
    img[345:, :] = 108
    for x in range(0, w, 40):
        cv2.line(img, (x, 345), (x + 25, h), 96, 1)

    # Main facade body
    cv2.rectangle(img, (90, 95), (550, 345), 146, -1)
    cv2.rectangle(img, (90, 95), (550, 345), 68, 2)
    # Cornice roof band
    cv2.rectangle(img, (75, 78), (565, 98), 118, -1)
    cv2.rectangle(img, (75, 78), (565, 98), 64, 2)

    # Subtle masonry lines
    for y in range(115, 340, 22):
        cv2.line(img, (92, y), (548, y), 134, 1)
    for x in range(120, 545, 42):
        cv2.line(img, (x, 98), (x, 344), 138, 1)

    # Central arch doorway
    cv2.rectangle(img, (275, 225), (365, 345), 64, -1)
    cv2.circle(img, (320, 225), 45, 64, -1)
    cv2.circle(img, (320, 225), 45, 192, 2)

    # Symmetrical facade windows
    for wx in (130, 195, 405, 470):
        for wy in (135, 235):
            cv2.rectangle(img, (wx, wy), (wx + 42, wy + 68), 58, -1)
            cv2.rectangle(img, (wx, wy), (wx + 42, wy + 68), 192, 2)
            cv2.line(img, (wx + 21, wy), (wx + 21, wy + 68), 178, 1)
            cv2.line(img, (wx, wy + 34), (wx + 42, wy + 34), 178, 1)

    # Clock emblem above arch
    cv2.circle(img, (320, 140), 28, 196, -1)
    cv2.circle(img, (320, 140), 28, 56, 2)
    cv2.line(img, (320, 140), (320, 120), 54, 2)
    cv2.line(img, (320, 140), (336, 145), 54, 2)

    # Architectural banner text
    cv2.putText(img, "MSA ARCHIVE 1996", (205, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.78, 62, 2)
    return img


def add_periodic_noise(gray: np.ndarray) -> np.ndarray:
    """Inject two diagonal sinusoidal interference waves simulating scanner banding."""
    h, w = gray.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    wave = (
        28.0 * np.sin(2.0 * np.pi * (18.0 * xx / w + 14.0 * yy / h))
        + 20.0 * np.sin(2.0 * np.pi * (-28.0 * xx / w + 9.0 * yy / h))
    )
    return np.clip(gray.astype(np.float64) + wave, 0, 255).astype(np.uint8)


def _scale_log_spectrum(mag: np.ndarray, m_min: float, m_max: float) -> np.ndarray:
    norm = (mag - m_min) / max(m_max - m_min, 1e-6)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def fft_auto_notch_filter(
    noisy_gray: np.ndarray,
    dc_radius: int = 10,
    axis_guard: int = 2,
    notch_sigma: float = 2.2,
    excess_thresh: float = 38.0,
    max_peaks: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Automatically detect periodic noise spikes in 2D DFT magnitude and apply Gaussian notches."""
    h, w = noisy_gray.shape[:2]
    cy, cx = h // 2, w // 2

    fshift = np.fft.fftshift(np.fft.fft2(noisy_gray.astype(np.float64)))
    mag = np.log1p(np.abs(fshift))
    m_min, m_max = float(mag.min()), float(mag.max())
    mag_u8 = _scale_log_spectrum(mag, m_min, m_max)

    # Local 9x9 median suppresses isolated impulse spikes while following smooth spectral decay
    bg_u8 = cv2.medianBlur(mag_u8, 9)
    excess = mag_u8.astype(np.float32) - bg_u8.astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    dy = yy - cy
    dx = xx - cx
    dist = np.sqrt(dx * dx + dy * dy)

    cand = (
        (excess > excess_thresh)
        & (mag_u8 > 155)
        & (dist >= dc_radius)
        & (np.abs(dx) > axis_guard)
        & (np.abs(dy) > axis_guard)
    )

    num_labels, labels = cv2.connectedComponents(cand.astype(np.uint8))
    peaks_scored: list[tuple[float, int, int]] = []
    for lbl in range(1, num_labels):
        ys, xs = np.where(labels == lbl)
        if ys.size == 0:
            continue
        best = int(np.argmax(mag[ys, xs]))
        py, px = int(ys[best]), int(xs[best])
        peaks_scored.append((float(mag[py, px]), py, px))

    peaks_scored.sort(key=lambda item: item[0], reverse=True)
    spikes = [(py, px) for _, py, px in peaks_scored[:max_peaks]]

    notch = np.ones((h, w), dtype=np.float64)
    denom = 2.0 * (notch_sigma ** 2)
    for py, px in spikes:
        notch *= 1.0 - np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / denom)

    f_clean = fshift * notch
    restored = np.real(np.fft.ifft2(np.fft.ifftshift(f_clean)))
    restored_u8 = np.clip(restored, 0, 255).astype(np.uint8)

    spec_before = cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO)
    for py, px in spikes:
        cv2.circle(spec_before, (px, py), 8, (0, 255, 255), 1)

    mag_after = np.log1p(np.abs(f_clean))
    spec_after = cv2.applyColorMap(_scale_log_spectrum(mag_after, m_min, m_max), cv2.COLORMAP_INFERNO)

    return restored_u8, spec_before, spec_after, spikes
