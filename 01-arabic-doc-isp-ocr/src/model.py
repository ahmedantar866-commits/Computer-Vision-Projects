import torch
import torch.nn as nn
from torchvision import models

ARABIC_CHARS = [
    "\u0623", "\u0628", "\u062a", "\u062b", "\u062c", "\u062d", "\u062e",
    "\u062f", "\u0630", "\u0631", "\u0632", "\u0633", "\u0634", "\u0635",
    "\u0636", "\u0637", "\u0638", "\u0639", "\u063a", "\u0641", "\u0642",
    "\u0643", "\u0644", "\u0645", "\u0646", "\u0647", "\u0648", "\u064a",
]


class ArabicCharCNN(nn.Module):
    """Lightweight CNN for 32x32 grayscale Arabic character classification."""

    def __init__(self, num_classes: int = 28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(arch: str = "cnn", num_classes: int = 28) -> nn.Module:
    """Build either a lightweight custom CNN or transfer-learned MobileNetV2."""
    if arch == "mobilenet":
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        for p in backbone.features.parameters():
            p.requires_grad = False
        backbone.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        backbone.classifier[1] = nn.Linear(backbone.last_channel, num_classes)
        return backbone
    return ArabicCharCNN(num_classes=num_classes)
