from __future__ import annotations
import math
import cv2
import numpy as np


class SparseLKTracker:
    """Pyramidal Lucas-Kanade tracker with Forward-Backward consistency filtering."""

    def __init__(self, max_trail: int = 10, fb_thresh: float = 1.5, min_tracks: int = 60):
        self.max_trail = max_trail
        self.fb_thresh = fb_thresh
        self.min_tracks = min_tracks
        self.tracks: dict[int, list[tuple[float, float]]] = {}
        self.next_id = 0
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    def _seed_corners(self, gray: np.ndarray) -> None:
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.025, minDistance=8, blockSize=7)
        if corners is None:
            return
        existing = [pts[-1] for pts in self.tracks.values()]
        for pt in corners.reshape(-1, 2):
            x, y = float(pt[0]), float(pt[1])
            if all(math.hypot(x - ex, y - ey) >= 8.0 for ex, ey in existing):
                self.tracks[self.next_id] = [(x, y)]
                self.next_id += 1
                existing.append((x, y))

    def update(self, prev_gray: np.ndarray, curr_gray: np.ndarray, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        h, w = curr_gray.shape[:2]
        if not self.tracks:
            self._seed_corners(prev_gray)

        vis = frame_bgr.copy()
        moving_speeds: list[float] = []

        if self.tracks:
            track_ids = list(self.tracks.keys())
            p0 = np.array([[self.tracks[tid][-1]] for tid in track_ids], dtype=np.float32)

            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **self.lk_params)
            p0r, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **self.lk_params)

            p0_xy = p0.reshape(-1, 2)
            p1_xy = p1.reshape(-1, 2)
            p0r_xy = p0r.reshape(-1, 2)
            good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1)

            new_tracks: dict[int, list[tuple[float, float]]] = {}
            for idx, tid in enumerate(track_ids):
                if not good[idx]:
                    continue
                fb_err = float(np.linalg.norm(p0_xy[idx] - p0r_xy[idx]))
                nx, ny = float(p1_xy[idx, 0]), float(p1_xy[idx, 1])
                if fb_err > self.fb_thresh or not (2.0 <= nx < w - 2 and 2.0 <= ny < h - 2):
                    continue

                trail = self.tracks[tid] + [(nx, ny)]
                if len(trail) > self.max_trail:
                    trail = trail[-self.max_trail :]
                new_tracks[tid] = trail

                dx = nx - trail[-2][0]
                dy = ny - trail[-2][1]
                spd = math.hypot(dx, dy)
                if spd > 0.6:
                    moving_speeds.append(spd)
                    for k in range(1, len(trail)):
                        p_a = (int(round(trail[k - 1][0])), int(round(trail[k - 1][1])))
                        p_b = (int(round(trail[k][0])), int(round(trail[k][1])))
                        cv2.line(vis, p_a, p_b, (0, 235, 130), 2)
                    cv2.circle(vis, (int(round(nx)), int(round(ny))), 3, (0, 0, 255), -1)
                    tip = (int(round(nx + dx * 2.5)), int(round(ny + dy * 2.5)))
                    cv2.arrowedLine(vis, (int(round(nx)), int(round(ny))), tip, (0, 255, 255), 1, tipLength=0.3)

            self.tracks = new_tracks

        if len(self.tracks) < self.min_tracks:
            self._seed_corners(curr_gray)

        mean_spd = float(np.mean(moving_speeds)) if moving_speeds else 0.0
        stats = {
            "total_tracks": len(self.tracks),
            "moving_tracks": len(moving_speeds),
            "mean_moving_speed": round(mean_spd, 2),
        }
        return vis, stats
