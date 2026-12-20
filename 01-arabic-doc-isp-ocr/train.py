from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from src.model import build_model


def get_loaders(data_dir: str | None, batch_size: int, synthetic: bool):
    if synthetic or not data_dir:
        x_tr = torch.randn(560, 1, 32, 32)
        y_tr = torch.randint(0, 28, (560,))
        x_te = torch.randn(140, 1, 32, 32)
        y_te = torch.randint(0, 28, (140,))
        return (
            DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            28,
        )

    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(Path(data_dir) / "train", transform=tf)
    test_ds = datasets.ImageFolder(Path(data_dir) / "test", transform=tf)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size),
        len(train_ds.classes),
    )


def main():
    parser = argparse.ArgumentParser(description="Train Arabic OCR CNN")
    parser.add_argument("--data", type=str, default=None, help="Dataset folder with train/ and test/")
    parser.add_argument("--arch", choices=["cnn", "mobilenet"], default="cnn")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--synthetic", action="store_true", help="Quick smoke test on synthetic tensors")
    parser.add_argument("--out", type=str, default="weights/arabic_cnn.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, num_classes = get_loaders(args.data, args.batch_size, args.synthetic)

    model = build_model(args.arch, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = 100.0 * correct / max(total, 1)
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {total_loss/len(train_loader):.4f} | Test Acc: {acc:.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": args.arch, "num_classes": num_classes, "state_dict": model.state_dict()}, out_path)
    print(f"Saved model weights to {out_path}")


if __name__ == "__main__":
    main()
