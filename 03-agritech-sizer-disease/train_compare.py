from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from src.disease_models import build_knn_baseline, build_leaf_cnn, extract_classical_leaf_features


def make_synthetic_leaf_dataset(n_per_class: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3 synthetic classes: Healthy (green), Early Blight (brown spots), Powdery Mildew (pale)."""
    imgs, labels = [], []
    rng = np.random.default_rng(42)
    for cls_id in range(3):
        for _ in range(n_per_class):
            img = np.full((128, 128, 3), (35, 145, 45), dtype=np.uint8)
            noise = rng.integers(-15, 15, size=img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            if cls_id == 1:
                for _ in range(8):
                    cx, cy = int(rng.integers(20, 108)), int(rng.integers(20, 108))
                    cv2.circle(img, (cx, cy), int(rng.integers(5, 12)), (30, 65, 130), -1)
            elif cls_id == 2:
                for _ in range(10):
                    cx, cy = int(rng.integers(20, 108)), int(rng.integers(20, 108))
                    cv2.circle(img, (cx, cy), int(rng.integers(6, 14)), (215, 225, 215), -1)
            imgs.append(img)
            labels.append(cls_id)
    return np.array(imgs), np.array(labels)


def main():
    parser = argparse.ArgumentParser(description="Compare Classical kNN vs Transfer-Learned CNN on Crop Leaves")
    parser.add_argument("--data", type=str, default=None, help="PlantVillage folder with train/ and test/")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic or not args.data:
        imgs, labels = make_synthetic_leaf_dataset(40)
        idx = np.random.default_rng(0).permutation(len(imgs))
        split = int(0.75 * len(imgs))
        tr_imgs, tr_y = imgs[idx[:split]], labels[idx[:split]]
        te_imgs, te_y = imgs[idx[split:]], labels[idx[split:]]
        num_classes = 3

        # 1. Classical kNN baseline
        x_tr_f = np.stack([extract_classical_leaf_features(im) for im in tr_imgs])
        x_te_f = np.stack([extract_classical_leaf_features(im) for im in te_imgs])
        knn = build_knn_baseline(k=5).fit(x_tr_f, tr_y)
        knn_acc = accuracy_score(te_y, knn.predict(x_te_f)) * 100.0

        # 2. CNN
        tr_t = torch.from_numpy(tr_imgs[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
        te_t = torch.from_numpy(te_imgs[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
        tr_loader = DataLoader(TensorDataset(tr_t, torch.from_numpy(tr_y).long()), batch_size=16, shuffle=True)
        te_loader = DataLoader(TensorDataset(te_t, torch.from_numpy(te_y).long()), batch_size=16)
    else:
        tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
        tr_ds = datasets.ImageFolder(Path(args.data) / "train", transform=tf)
        te_ds = datasets.ImageFolder(Path(args.data) / "test", transform=tf)
        num_classes = len(tr_ds.classes)

        x_tr_f = np.stack([extract_classical_leaf_features(cv2.imread(p)) for p, _ in tr_ds.samples])
        y_tr = np.array([y for _, y in tr_ds.samples])
        x_te_f = np.stack([extract_classical_leaf_features(cv2.imread(p)) for p, _ in te_ds.samples])
        y_te = np.array([y for _, y in te_ds.samples])
        knn = build_knn_baseline(k=5).fit(x_tr_f, y_tr)
        knn_acc = accuracy_score(y_te, knn.predict(x_te_f)) * 100.0

        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
        te_loader = DataLoader(te_ds, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = build_leaf_cnn(num_classes=num_classes, pretrained=not args.synthetic).to(device)
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(args.epochs):
        cnn.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(cnn(x), y).backward()
            opt.step()

    cnn.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in te_loader:
            x, y = x.to(device), y.to(device)
            correct += (cnn(x).argmax(1) == y).sum().item()
            total += y.size(0)
    cnn_acc = 100.0 * correct / max(total, 1)

    print(f"Classical Baseline (HSV+Texture kNN): {knn_acc:.2f}%")
    print(f"Transfer-Learned CNN (MobileNetV2)  : {cnn_acc:.2f}%")
    print(f"Accuracy Delta (CNN - kNN)          : {cnn_acc - knn_acc:+.2f}%")


if __name__ == "__main__":
    main()
