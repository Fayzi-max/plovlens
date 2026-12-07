"""Our two CNNs, written from scratch in PyTorch (no pretrained weights).

Model A - SimpleCNN : 3 conv blocks, no batch norm. A small, fast starting point.
Model B - DeeperCNN : 4 double-conv blocks with batch norm and dropout.
"""
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 128 -> 64
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 64 -> 32
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # 128 x 16 x 16 -> 128 x 1 x 1
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_block(c_in, c_out):
    """conv-BN-ReLU twice, then halve the resolution."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DeeperCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 128 -> 64
            conv_block(32, 64),    # 64 -> 32
            conv_block(64, 128),   # 32 -> 16
            conv_block(128, 256),  # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"simple": SimpleCNN, "deep": DeeperCNN}


def build_model(name: str, num_classes: int) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', choose from {list(MODELS)}")
    return MODELS[name](num_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
