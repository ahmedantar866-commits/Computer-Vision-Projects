from __future__ import annotations
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

VEHICLE_CLASSES = ["car", "bus", "truck", "motorcycle"]


def build_vehicle_classifier(num_classes: int = 4, pretrained: bool = False) -> nn.Module:
    """Transfer-learned MobileNetV2 classifier for cropped vehicle detections."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    if pretrained:
        for p in net.features.parameters():
            p.requires_grad = False
    net.classifier[1] = nn.Linear(net.last_channel, num_classes)
    return net


class JunctionVehicleCounter:
    """MOG2 motion detector with centroid tracking and virtual line-crossing counter."""

    def __init__(self, line_y: int = 275, min_area: int = 400, road_y_min: int = 135):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=True)
        self.line_y = line_y
        self.min_area = min_area
        self.road_y_min = road_y_min
        self.prev_centroids: list[tuple[int, int]] = []
        self.counts: dict[str, int] = {c: 0 for c in VEHICLE_CLASSES}
        self.total_crossed = 0

    def warmup(self, empty_frame_bgr: np.ndarray, steps: int = 10) -> None:
        """Initialize MOG2 background statistics on a clean static road frame."""
        for _ in range(steps):
            self.bg.apply(empty_frame_bgr)

    @staticmethod
    def _heuristic_class(w: int, h: int) -> str:
        area = w * h
        if area > 4200:
            return "bus"
        if area > 2600:
            return "truck"
        if area < 1050:
            return "motorcycle"
        return "car"

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        model: nn.Module | None = None,
        learning_rate: float = -1.0,
    ) -> tuple[np.ndarray, list[tuple[int, int, int, int, str]]]:
        fg = self.bg.apply(frame_bgr, learningRate=learning_rate)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[tuple[int, int, int, int, str]] = []
        curr_centroids: list[tuple[int, int]] = []

        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cy = y + h // 2
            cx = x + w // 2
            if cy < self.road_y_min:
                continue

            if model is not None:
                crop = cv2.resize(frame_bgr[y : y + h, x : x + w], (128, 128))
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
                with torch.no_grad():
                    cls_id = int(model(tensor).argmax(dim=1).item())
                v_cls = VEHICLE_CLASSES[cls_id % len(VEHICLE_CLASSES)]
            else:
                v_cls = self._heuristic_class(w, h)

            detections.append((x, y, w, h, v_cls))
            curr_centroids.append((cx, cy))

            for px, py in self.prev_centroids:
                if abs(px - cx) < 45 and py < self.line_y <= cy:
                    self.total_crossed += 1
                    self.counts[v_cls] += 1
                    break

        self.prev_centroids = curr_centroids
        vis = frame_bgr.copy()
        cv2.line(vis, (0, self.line_y), (vis.shape[1], self.line_y), (0, 255, 255), 2)
        for x, y, w, h, v_cls in detections:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 180, 0), 2)
            cv2.putText(vis, v_cls.upper(), (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 2)
        return vis, detections
