from __future__ import annotations
from collections import deque
import cv2
import numpy as np


class ParkingLotMonitor:
    """Monitors fixed-camera parking bays using edge density and temporal smoothing."""

    def __init__(self, bay_rois: list[tuple[int, int, int, int]], edge_thresh: float = 0.045, window: int = 5):
        self.bay_rois = bay_rois
        self.edge_thresh = edge_thresh
        self.history = [deque(maxlen=window) for _ in bay_rois]
        self.occupancy_log: list[float] = []

    def update(self, frame_bgr: np.ndarray) -> tuple[list[bool], float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

        states: list[bool] = []
        for idx, (x, y, w, h) in enumerate(self.bay_rois):
            roi_edges = edges[y : y + h, x : x + w]
            edge_density = float(np.mean(roi_edges > 0))
            is_occ = 1 if edge_density >= self.edge_thresh else 0
            self.history[idx].append(is_occ)
            smoothed = (sum(self.history[idx]) / len(self.history[idx])) >= 0.5
            states.append(smoothed)

        rate = 100.0 * sum(states) / max(len(states), 1)
        self.occupancy_log.append(rate)
        return states, rate

    def draw(self, frame_bgr: np.ndarray, states: list[bool]) -> np.ndarray:
        vis = frame_bgr.copy()
        for idx, ((x, y, w, h), occ) in enumerate(zip(self.bay_rois, states)):
            color = (0, 0, 230) if occ else (0, 200, 0)
            label = f"P{idx + 1}: {'OCC' if occ else 'FREE'}"
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv2.putText(vis, label, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return vis
