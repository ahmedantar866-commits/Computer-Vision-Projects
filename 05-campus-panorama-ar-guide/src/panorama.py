from __future__ import annotations
import cv2
import numpy as np


def build_synthetic_campus_views() -> list[np.ndarray]:
    """Generate a wide MSA-style campus scene and slice 3 overlapping perspective views (~45% overlap)."""
    W, H = 1320, 420
    scene = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        t = y / float(H)
        # Warm Cairo sky gradient -> sunlit courtyard
        scene[y, :, 0] = int(215 - 65 * t)
        scene[y, :, 1] = int(175 - 35 * t)
        scene[y, :, 2] = int(115 + 45 * t)

    # Courtyard ground
    cv2.rectangle(scene, (0, 290), (W, H), (145, 165, 185), -1)
    cv2.line(scene, (0, 290), (W, 290), (95, 115, 135), 3)

    # West Wing
    cv2.rectangle(scene, (60, 140), (420, 290), (190, 208, 226), -1)
    cv2.rectangle(scene, (60, 140), (420, 290), (80, 95, 110), 2)
    for wx in range(85, 390, 55):
        cv2.rectangle(scene, (wx, 175), (wx + 32, 235), (85, 105, 130), -1)
        cv2.rectangle(scene, (wx, 245), (wx + 32, 290), (65, 78, 92), -1)

    # Central Clock Tower & Main Entrance
    cv2.rectangle(scene, (490, 110), (830, 290), (210, 224, 238), -1)
    cv2.rectangle(scene, (615, 45), (705, 120), (185, 202, 220), -1)
    cv2.circle(scene, (660, 82), 20, (245, 245, 245), -1)
    cv2.circle(scene, (660, 82), 20, (40, 40, 40), 2)
    cv2.line(scene, (660, 82), (660, 68), (20, 20, 20), 2)
    cv2.line(scene, (660, 82), (674, 86), (20, 20, 20), 2)
    cv2.rectangle(scene, (505, 135), (815, 172), (35, 95, 55), -1)
    cv2.putText(scene, "MSA UNIVERSITY", (530, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for arch_x in range(525, 795, 68):
        cv2.ellipse(scene, (arch_x + 20, 240), (20, 30), 0, 180, 360, (60, 75, 95), -1)
        cv2.rectangle(scene, (arch_x, 240), (arch_x + 40, 290), (60, 75, 95), -1)

    # East Engineering Wing
    cv2.rectangle(scene, (900, 135), (1260, 290), (196, 212, 228), -1)
    cv2.rectangle(scene, (900, 135), (1260, 290), (80, 95, 110), 2)
    cv2.putText(scene, "ENG. LABS", (995, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 50, 85), 2)
    for wx in range(925, 1230, 55):
        cv2.rectangle(scene, (wx, 185), (wx + 34, 240), (75, 95, 125), -1)

    # Subtle textured walkway bricks + palms (rich SIFT keypoints across overlap regions)
    for bx in range(20, W, 65):
        cv2.line(scene, (bx, 290), (bx - 25, H), (115, 130, 148), 2)
    for px in (455, 865):
        cv2.line(scene, (px, 290), (px, 165), (45, 75, 110), 10)
        for ang in (-45, -15, 15, 45, 135, 165, 195, 225):
            rad = np.deg2rad(ang)
            tx, ty = int(px + 44 * np.cos(rad)), int(165 + 32 * np.sin(rad))
            cv2.line(scene, (px, 165), (tx, ty), (35, 125, 45), 6)

    # Slice 3 overlapping crops with slight exposure differences
    xs = [0, 340, 680]
    vw = 640
    gains = [0.96, 1.0, 1.04]
    views = []
    for x0, g in zip(xs, gains):
        crop = scene[:, x0 : x0 + vw].copy()
        crop = np.clip(crop.astype(np.float32) * g, 0, 255).astype(np.uint8)
        views.append(crop)
    return views


def _create_detector():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING


def compute_pairwise_homography(
    img_src: np.ndarray, img_dst: np.ndarray, ratio: float = 0.75
) -> tuple[np.ndarray, dict[str, int | float], np.ndarray]:
    """Find homography mapping img_src -> img_dst using SIFT/ORB + ratio test + RANSAC."""
    det, norm = _create_detector()
    kp1, des1 = det.detectAndCompute(cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = det.detectAndCompute(cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY), None)

    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    inliers = int(mask.ravel().sum()) if mask is not None else 0

    match_vis = cv2.drawMatches(
        img_src, kp1, img_dst, kp2, good[:60], None,
        matchesMask=mask.ravel().tolist()[:60] if mask is not None else None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    stats = {
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio_pct": round(100.0 * inliers / max(len(good), 1), 1),
    }
    return H, stats, match_vis


def stitch_panorama(views: list[np.ndarray]) -> tuple[np.ndarray, list[dict[str, int | float]], np.ndarray]:
    """Stitch 3+ views anchored on the middle image using distance-transform feather blending."""
    mid = len(views) // 2
    H_to_mid: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in views]
    pair_stats: list[dict[str, int | float]] = []
    sample_match_vis = views[mid].copy()

    # Chain left side -> mid
    for i in range(mid - 1, -1, -1):
        H_i_to_next, st, vis = compute_pairwise_homography(views[i], views[i + 1])
        H_to_mid[i] = H_to_mid[i + 1] @ H_i_to_next
        pair_stats.append(st)
        sample_match_vis = vis

    # Chain right side -> mid
    for i in range(mid + 1, len(views)):
        H_i_to_prev, st, _ = compute_pairwise_homography(views[i], views[i - 1])
        H_to_mid[i] = H_to_mid[i - 1] @ H_i_to_prev
        pair_stats.append(st)

    # Determine unified canvas bounds
    all_corners = []
    for img, H in zip(views, H_to_mid):
        h, w = img.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(c, H))
    pts = np.concatenate(all_corners, axis=0)
    min_x, min_y = np.floor(pts.min(axis=0).ravel()).astype(int)
    max_x, max_y = np.ceil(pts.max(axis=0).ravel()).astype(int)

    pano_w = min(max(max_x - min_x, 1), 2600)
    pano_h = min(max(max_y - min_y, 1), 1000)
    T = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]], dtype=np.float64)

    canvas_num = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    canvas_den = np.zeros((pano_h, pano_w), dtype=np.float32)

    for img, H in zip(views, H_to_mid):
        h, w = img.shape[:2]
        w_map = np.zeros((h, w), dtype=np.uint8)
        w_map[1 : h - 1, 1 : w - 1] = 255
        feather = cv2.distanceTransform(w_map, cv2.DIST_L2, 3)
        feather = feather / max(float(feather.max()), 1e-6)

        warped_img = cv2.warpPerspective(img, T @ H, (pano_w, pano_h)).astype(np.float32)
        warped_w = cv2.warpPerspective(feather, T @ H, (pano_w, pano_h)).astype(np.float32)

        canvas_num += warped_img * warped_w[:, :, None]
        canvas_den += warped_w

    pano = np.clip(canvas_num / np.maximum(canvas_den[:, :, None], 1e-6), 0, 255).astype(np.uint8)
    return pano, pair_stats, sample_match_vis
