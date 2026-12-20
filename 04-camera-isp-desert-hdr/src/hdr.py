from __future__ import annotations
import cv2
import numpy as np


def build_desert_scene_linear(w: int = 640, h: int = 420) -> np.ndarray:
    """Create a synthetic high-dynamic-range Egyptian desert scene (deep archway shadow + blazing sky)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = yy / float(h)

    # Sky radiance gradient (very bright near horizon/sun)
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[:, :, 0] = 1.6 + 1.1 * t   # R
    sky[:, :, 1] = 1.8 + 0.6 * t   # G
    sky[:, :, 2] = 2.6 - 0.5 * t   # B

    # Blazing sun disk (HDR radiance > 4.0)
    dist_sun = np.sqrt((xx - w * 0.78) ** 2 + (yy - h * 0.22) ** 2)
    sun = np.exp(-(dist_sun ** 2) / (2.0 * 38.0 ** 2))
    scene = sky + sun[:, :, None] * np.array([3.6, 3.0, 1.4], dtype=np.float32)

    # Distant desert dunes
    dune_y = h * 0.58 + 18.0 * np.sin(xx / 75.0)
    dune_mask = yy >= dune_y
    scene[dune_mask] = np.array([0.85, 0.58, 0.28], dtype=np.float32)

    # Stylized pyramids in midground
    def fill_triangle(pts: list[tuple[int, int]], color: tuple[float, float, float]) -> None:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(pts, dtype=np.int32), 1)
        scene[mask > 0] = np.array(color, dtype=np.float32)

    fill_triangle([(120, 275), (235, 145), (345, 275)], (0.72, 0.48, 0.24))
    fill_triangle([(235, 145), (345, 275), (258, 275)], (0.36, 0.24, 0.13))
    fill_triangle([(295, 285), (395, 175), (495, 285)], (0.66, 0.44, 0.22))
    fill_triangle([(395, 175), (495, 285), (415, 285)], (0.32, 0.21, 0.11))

    # Deeply shadowed foreground sandstone wall with recessed archway containing fine detail
    wall_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(wall_mask, (0, 290), (w, h), 1, -1)
    cv2.rectangle(wall_mask, (0, 0), (130, h), 1, -1)
    scene[wall_mask > 0] = np.array([0.045, 0.036, 0.028], dtype=np.float32)

    # Shadow detail (columns + subtle carved lines visible only when shadows are lifted / HDR merged)
    detail_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(detail_mask, "HDR SHADOW DETAIL", (165, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1, 3)
    cv2.putText(detail_mask, "CAIRO DESERT TEST", (165, 398), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 1, 2)
    scene[detail_mask > 0] = np.array([0.16, 0.13, 0.09], dtype=np.float32)
    for col_x in (25, 65, 100):
        scene[40:h, col_x : col_x + 12] = np.array([0.085, 0.068, 0.052], dtype=np.float32)

    return np.clip(scene, 0.0, 6.0)


def capture_exposure_bracket(
    linear_rgb: np.ndarray, ev_stops: tuple[float, ...] = (-2.5, 0.0, 2.5)
) -> list[np.ndarray]:
    """Simulate an 8-bit BGR exposure bracket from a linear HDR scene."""
    frames = []
    for ev in ev_stops:
        exposed = np.clip(linear_rgb * (2.0 ** ev), 0.0, 1.0)
        encoded = np.power(exposed, 1.0 / 2.2)
        u8_rgb = np.clip(encoded * 255.0, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR))
    return frames


def merge_hdr_exposures(
    imgs_bgr: list[np.ndarray],
    ev_stops: tuple[float, ...] = (-2.5, 0.0, 2.5),
    gamma: float = 2.2,
    sigma: float = 0.22,
) -> tuple[np.ndarray, dict[str, float]]:
    """Linearize exposure bracket, apply Gaussian well-exposedness weights, and merge radiance."""
    acc_rad = np.zeros_like(imgs_bgr[0], dtype=np.float32)
    acc_w = np.zeros(imgs_bgr[0].shape[:2], dtype=np.float32)

    for img_bgr, ev in zip(imgs_bgr, ev_stops):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lin = np.power(np.clip(rgb, 0.0, 1.0), gamma)
        irradiance = lin / (2.0 ** ev)

        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        weight = np.exp(-((lum - 0.5) ** 2) / (2.0 * sigma ** 2)).astype(np.float32) + 1e-4
        # Strongly suppress pure clipped highlights and crushed black pixels
        weight[lum > 0.97] *= 0.05
        weight[lum < 0.03] *= 0.05

        acc_rad += irradiance * weight[:, :, None]
        acc_w += weight

    hdr_rgb = acc_rad / np.maximum(acc_w[:, :, None], 1e-6)
    lum_hdr = 0.2126 * hdr_rgb[:, :, 0] + 0.7152 * hdr_rgb[:, :, 1] + 0.0722 * hdr_rgb[:, :, 2]
    p01 = float(np.percentile(lum_hdr, 1))
    p99 = float(np.percentile(lum_hdr, 99))
    stats = {
        "dynamic_range_ratio": round(p99 / max(p01, 1e-4), 1),
        "mean_radiance": round(float(np.mean(lum_hdr)), 3),
    }
    return hdr_rgb, stats


def tonemap_reinhard(
    hdr_rgb: np.ndarray, exposure: float = 1.4, out_gamma: float = 2.2
) -> np.ndarray:
    """Global Reinhard luminance tone-mapping back to displayable 8-bit BGR."""
    scaled = np.maximum(hdr_rgb * float(exposure), 0.0)
    lum = 0.2126 * scaled[:, :, 0] + 0.7152 * scaled[:, :, 1] + 0.0722 * scaled[:, :, 2]
    lum_tm = lum / (1.0 + lum)
    ratio = lum_tm / (lum + 1e-6)
    rgb_tm = np.clip(scaled * ratio[:, :, None], 0.0, 1.0)
    encoded = np.power(rgb_tm, 1.0 / max(out_gamma, 0.2))
    return cv2.cvtColor(np.clip(encoded * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
