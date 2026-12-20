from __future__ import annotations
import cv2
import numpy as np
import torch.nn as nn
from sklearn.neighbors import KNeighborsClassifier
from torchvision import models


def extract_classical_leaf_features(img_bgr: np.ndarray) -> np.ndarray:
    """Classical feature vector: 3D HSV color histograms + Laplacian edge energy."""
    resized = cv2.resize(img_bgr, (128, 128))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    feats = np.concatenate([h_hist, s_hist, v_hist])
    feats = feats / (np.linalg.norm(feats) + 1e-6)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    lap_var = np.array([cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0], dtype=np.float32)
    return np.concatenate([feats, lap_var]).astype(np.float32)


def build_knn_baseline(k: int = 5) -> KNeighborsClassifier:
    return KNeighborsClassifier(n_neighbors=k, weights="distance")


def build_leaf_cnn(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Frozen MobileNetV2 backbone with trainable classification head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    if pretrained:
        for p in net.features.parameters():
            p.requires_grad = False
    net.classifier[1] = nn.Linear(net.last_channel, num_classes)
    return net
