"""Measurements of the seed's shape and inside, for explaining a result.

These numbers are measured with OpenCV, separately from the neural network.
The network makes the prediction; the features let the agent describe what
the seed looks like ("outline has dents") in terms a person can check.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from image_analysis import config

FEATURE_NAMES = (
    "area_px", "circularity", "solidity", "aspect_ratio",
    "mean_intensity", "intensity_std", "dark_fraction", "edge_density",
)

# How each feature reads when it falls outside the range of undamaged (ND)
# seeds: which side is unusual, and the sentence for that side.
_HINTS = {
    "solidity": ("low", "Outline has dents or folds"),
    "circularity": ("low", "Outline is irregular"),
    "aspect_ratio": ("high", "Seed is elongated or distorted"),
    "dark_fraction": ("high", "More dark (low-density) areas inside the seed"),
    "edge_density": ("high", "More internal edges, such as cracks or wrinkles"),
    "intensity_std": ("high", "Uneven density inside the seed"),
    "mean_intensity": ("low", "Seed is less dense overall"),
    "area_px": ("both", {"low": "Seed is smaller than usual", "high": "Seed is larger than usual"}),
}


def compute_features(gray: np.ndarray, mask: np.ndarray, contour: np.ndarray | None) -> dict:
    """Shape and density measurements of one seed. Empty dict if no seed."""
    if contour is None or not mask.any():
        return {}
    area = float(mask.sum())
    # Shape ratios use the outline polygon on both sides (pixel counts are
    # larger than polygon areas, which would push solidity above 1).
    poly_area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)

    pixels = gray[mask > 0].astype(np.float32)
    # The inside, away from the edge where X-ray density falls off naturally.
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=2) > 0
    if interior.sum() < 20:
        interior = mask > 0
    inner = gray[interior].astype(np.float32)
    median = float(np.median(inner))
    edges = cv2.Canny(gray, 30, 90)

    return {
        "area_px": round(area, 1),
        "circularity": round(4 * math.pi * poly_area / perimeter ** 2, 4) if perimeter else 0.0,
        "solidity": round(poly_area / hull_area, 4) if hull_area else 0.0,
        "aspect_ratio": round(max(rw, rh) / min(rw, rh), 4) if min(rw, rh) > 0 else 0.0,
        "mean_intensity": round(float(pixels.mean()), 2),
        "intensity_std": round(float(inner.std()), 2),
        "dark_fraction": round(float((inner < 0.75 * median).mean()), 4),
        "edge_density": round(float((edges[interior] > 0).mean()), 4),
    }


def feature_reference(features: list[dict], labels: list[int]) -> dict:
    """Typical values per category, from the training set (saved with the model)."""
    ref: dict = {"median": {}, "ND_p10": {}, "ND_p90": {}}
    for idx, code in enumerate(config.CATEGORIES):
        rows = [f for f, y in zip(features, labels) if y == idx and f]
        ref["median"][code] = {n: round(float(np.median([r[n] for r in rows])), 4) for n in FEATURE_NAMES}
        if code == "ND":
            for n in FEATURE_NAMES:
                vals = [r[n] for r in rows]
                ref["ND_p10"][n] = round(float(np.percentile(vals, 10)), 4)
                ref["ND_p90"][n] = round(float(np.percentile(vals, 90)), 4)
    return ref


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}"


def describe_features(features: dict, reference: dict | None) -> list[str]:
    """Plain-language notes on features outside the range of undamaged seeds,
    most unusual first. No trailing periods (callers join them)."""
    if not features:
        return ["No seed outline could be measured"]
    if not reference:
        return []
    lo, hi = reference["ND_p10"], reference["ND_p90"]
    found = []
    for name, (side, text) in _HINTS.items():
        v, a, b = features[name], lo[name], hi[name]
        width = (b - a) or 1e-9
        rng = f"(measured {_fmt(v)}; 80% of undamaged seeds: {_fmt(a)} to {_fmt(b)})"
        if side in ("low", "both") and v < a:
            found.append(((a - v) / width, f"{text['low'] if side == 'both' else text} {rng}"))
        elif side in ("high", "both") and v > b:
            found.append(((v - b) / width, f"{text['high'] if side == 'both' else text} {rng}"))
    if not found:
        return ["Shape and inside density are within the usual range of undamaged seeds"]
    return [note for _, note in sorted(found, key=lambda t: -t[0])]
