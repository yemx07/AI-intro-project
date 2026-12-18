"""CNN architectures used in the comparison experiments.

Three families are provided so that the report can compare *network depth*
(``smallcnn`` vs ``deepcnn``), the effect of *data augmentation* (same
architecture, different training recipe) and *transfer learning*
(``mobilenet_v3_small`` pre-trained on ImageNet vs training from scratch).

All models take a ``(B, 3, 96, 96)`` tensor and return ``(B, num_classes)``
logits.  They are deliberately small: a student laptop CPU must be able to
train them in minutes and run them at webcam frame rates.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .config import CLASSES, IMG_SIZE, NUM_CLASSES


class SmallCNN(nn.Module):
    """A compact 5-conv VGG-style baseline (~0.2M parameters).

    Layout: [conv3x3, conv3x3, pool] x 3 stages with 32/64/128 channels,
    then global average pooling and a single linear classifier.  Global
    average pooling (instead of a flatten+FC head) keeps the parameter count
    low and makes the model tolerant to small spatial shifts.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32,
                 dropout: float = 0.2) -> None:
        super().__init__()
        w = width

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, w), nn.MaxPool2d(2),          # 96 -> 48
            block(w, w * 2), nn.MaxPool2d(2),      # 48 -> 24
            block(w * 2, w * 4), nn.MaxPool2d(2),  # 24 -> 12
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.classifier(self.pool(self.features(x)))


class DeepCNN(nn.Module):
    """A deeper / wider variant of :class:`SmallCNN` (~1.2M parameters).

    Four stages with 3 convolutions each (32/64/128/256 channels) and a
    dropout-heavy classifier head.  Used to test whether extra depth helps
    on a 2.5k-image dataset, where over-fitting is the main risk.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32,
                 dropout: float = 0.4) -> None:
        super().__init__()
        w = width

        def stage(cin: int, cout: int, depth: int) -> nn.Sequential:
            layers: list[nn.Module] = []
            for i in range(depth):
                layers += [
                    nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1,
                              bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                ]
            layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            stage(3, w, 2),            # 96 -> 48
            stage(w, w * 2, 3),        # 48 -> 24
            stage(w * 2, w * 4, 3),    # 24 -> 12
            stage(w * 4, w * 8, 3),    # 12 -> 6
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int = NUM_CLASSES,
                pretrained: bool = False, dropout: float = 0.2) -> nn.Module:
    """Instantiate one of the supported architectures.

    Parameters
    ----------
    arch:
        ``"smallcnn"``, ``"deepcnn"`` or ``"mobilenet_v3_small"``.
    pretrained:
        Only meaningful for ``mobilenet_v3_small``; loads ImageNet weights
        (downloaded once by torchvision and cached locally).
    """
    arch = arch.lower()
    if arch == "smallcnn":
        return SmallCNN(num_classes=num_classes, dropout=dropout)
    if arch == "deepcnn":
        return DeepCNN(num_classes=num_classes, dropout=max(dropout, 0.3))
    if arch in {"mobilenet_v3_small", "mobilenetv3_small", "mobilenet"}:
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(
        f"unknown architecture {arch!r}; expected one of "
        "'smallcnn', 'deepcnn', 'mobilenet_v3_small'"
    )


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model: nn.Module, *, arch: str, classes=CLASSES,
                    img_size: int = IMG_SIZE, metrics: Optional[dict] = None,
                    extra: Optional[dict] = None) -> None:
    """Persist weights together with the metadata inference needs.

    Storing ``classes`` and ``img_size`` inside the file is what lets the app
    refuse a checkpoint that was trained with a different label order.
    """
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "state_dict": model.state_dict(),
        "classes": list(classes),
        "img_size": img_size,
        "metrics": metrics or {},
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(path, device: str | torch.device = "cpu"):
    """Load a checkpoint and rebuild the matching model.

    Returns ``(model, meta)`` where ``meta`` is the raw checkpoint dictionary
    minus the weights (arch, classes, img_size, metrics, extra).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt.get("arch")
    classes = ckpt.get("classes", list(CLASSES))
    if arch is None:
        raise ValueError(f"{path} is not a checkpoint produced by save_checkpoint()")
    model = build_model(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta