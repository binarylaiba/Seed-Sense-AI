"""Grad-CAM: which part of the seed drove the prediction.

For the human review screen: a side-by-side PNG of the seed and a heat overlay.

    python -m image_analysis.visualize path/to/seed.bmp out.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from image_analysis import config
from image_analysis.model import last_conv_layer, to_input
from image_analysis.predict import get_predictor
from image_analysis.preprocess import preprocess_image


def gradcam(crop: np.ndarray, class_index: int | None = None) -> tuple[np.ndarray, int]:
    """Heatmap (CROP_SIZE x CROP_SIZE, 0..1) for the predicted (or given) class."""
    predictor = get_predictor()
    model = predictor.model
    layer = last_conv_layer(model, predictor.meta["arch"])
    store = {}

    def keep(_module, _inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    hook = layer.register_forward_hook(keep)
    try:
        x = to_input(crop[None], predictor.device)
        with torch.enable_grad():
            out = model(x)
            cls = int(out.argmax(1)) if class_index is None else class_index
            model.zero_grad(set_to_none=True)
            out[0, cls].backward()
    finally:
        hook.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=crop.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam * (crop > 0), cls


def save_explanation(image_path: str | Path, out_path: str | Path, scale: int = 3) -> Path:
    """Write seed | Grad-CAM overlay as one PNG; returns the output path."""
    prep = preprocess_image(image_path)
    cam, cls = gradcam(prep.crop)
    seed = cv2.cvtColor(prep.crop, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    overlay = np.where(prep.crop[..., None] > 0, cv2.addWeighted(seed, 0.45, heat, 0.55, 0), seed)
    gap = np.full((seed.shape[0], 6, 3), 255, np.uint8)
    panel = np.hstack([seed, gap, overlay])
    panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    label = f"Grad-CAM for {config.CATEGORIES[cls]} ({config.CATEGORY_NAMES[config.CATEGORIES[cls]]})"
    bar = np.full((28, panel.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([bar, panel]))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m image_analysis.visualize IMAGE OUT.png")
    print(save_explanation(sys.argv[1], sys.argv[2]))
