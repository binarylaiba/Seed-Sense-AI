"""The network: an ImageNet-pretrained backbone with a new 4-class head."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from image_analysis import config

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}

_MEAN = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)


def build_model(arch: str, num_classes: int = len(config.CATEGORIES), pretrained: bool = True) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    fn, weights = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    if arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def last_conv_layer(model: nn.Module, arch: str) -> nn.Module:
    """The layer Grad-CAM looks at."""
    return model.layer4 if arch.startswith("resnet") else model.features[-1]


def to_input(crops: np.ndarray | torch.Tensor, device: torch.device | str = "cpu") -> torch.Tensor:
    """uint8 crops (N, S, S) or (N, 1, S, S) -> normalized float batch (N, 3, 224, 224)."""
    x = torch.as_tensor(crops, device=device)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    x = x.float().div_(255.0)
    x = F.interpolate(x, size=(config.INPUT_SIZE, config.INPUT_SIZE), mode="bilinear",
                      align_corners=False, antialias=True)
    x = x.expand(-1, 3, -1, -1)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def tta_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Average logits over the 8 rotations/flips: a seed has no 'up'."""
    outs = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        outs.append(model(r))
        outs.append(model(torch.flip(r, dims=(3,))))
    return torch.stack(outs).mean(0)


@torch.inference_mode()
def predict_logits(model: nn.Module, crops: np.ndarray, device: torch.device | str, tta: bool = False,
                   batch_size: int = 128) -> np.ndarray:
    """Raw logits for uint8 crops (N, S, S), optionally averaged over 8 views."""
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        x = to_input(crops[i:i + batch_size], device)
        out.append((tta_logits(model, x) if tta else model(x)).float().cpu())
    return torch.cat(out).numpy()


def save_weights(model: nn.Module, path: Path) -> None:
    """Saved as float16: half the size, same predictions to within rounding."""
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save(state, path)


def load_weights(arch: str, path: Path, device: torch.device) -> nn.Module:
    model = build_model(arch, pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
    return model.to(device).eval()
