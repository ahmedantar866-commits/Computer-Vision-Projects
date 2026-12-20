from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from src.traffic import build_vehicle_classifier


def get_loaders(data_dir: str | None, batch_size: int, synthetic: bool):
    if synthetic or not data_dir:
        x_tr = torch.randn(160, 3, 128, 128)
        y_tr = torch.randint(0, 4, (160,))
        x_te = torch.randn(40, 3, 128, 128)
        y_te = torch.randint(0, 4, (40,))
        return (
            DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            4,
        )

    tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
    tr = datasets.ImageFolder(Path(data_dir) / "train", transform=tf)
    te = datasets.ImageFolder(Path(data_dir) / "test", transform=tf)
    return DataLoader(tr, batch_size=batch_size, shuffle=True), DataLoader(te, batch_size=batch_size), len(tr.classes)


def main():
    parser = argparse.ArgumentParser(description="Train Transfer-Learned Vehicle Classifier")
    parser.add_argument("--data", type=str, default=None, help="Path with train/ and test/ vehicle class folders")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", type=str, default="weights/vehicle_cnn.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_loader, te_loader, n_cls = get_loaders(args.data, args.batch_size, args.synthetic)
    model = build_vehicle_classifier(num_classes=n_cls, pretrained=not args.synthetic).to(device)

    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in te_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
        print(f"Epoch {ep:02d}/{args.epochs} | Test Acc: {100.0 * correct / max(total, 1):.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"num_classes": n_cls, "state_dict": model.state_dict()}, out_path)
    print(f"Saved weights to {out_path}")


if __name__ == "__main__":
    main()
