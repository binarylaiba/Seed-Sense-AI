"""analyze_image(): the function the agents call."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch

from image_analysis import config
from image_analysis.features import compute_features, describe_features
from image_analysis.model import load_weights, predict_logits
from image_analysis.preprocess import ImageAnalysisError, preprocess_image


class Predictor:
    """The trained model plus its saved settings (temperature, thresholds, ...)."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        model_dir = Path(model_dir or config.MODEL_DIR)
        meta_path = model_dir / config.MODEL_META_FILE
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"No trained model at {model_dir}. Train one with: python -m image_analysis.train")
        self.meta = json.loads(meta_path.read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_weights(self.meta["arch"], model_dir / self.meta["weights_file"], self.device)
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.version = self.meta["model_version"]

    def logits(self, crops: np.ndarray, tta: bool = True, batch_size: int = 128) -> np.ndarray:
        """Raw logits (before temperature) for uint8 crops (N, S, S)."""
        return predict_logits(self.model, crops, self.device, tta=tta, batch_size=batch_size)

    def probabilities(self, crops: np.ndarray, tta: bool = True) -> np.ndarray:
        return softmax(self.logits(crops, tta) / self.temperature)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


_predictor: Predictor | None = None
_lock = threading.Lock()


def get_predictor() -> Predictor:
    """Load the model once, on first use (thread-safe)."""
    global _predictor
    if _predictor is None:
        with _lock:
            if _predictor is None:
                _predictor = Predictor()
    return _predictor


def _reasoning(code: str, conf: float, second: str, p2: float, hints: list[str],
               warnings: list[str], uncertain: bool) -> str:
    parts = [f"Model predicts {code} ({config.CATEGORY_NAMES[code]}) with confidence {conf:.2f}; "
             f"next most likely is {second} ({p2:.2f})."]
    if hints:
        more = f" (+{len(hints) - 3} more in explanation_hints)" if len(hints) > 3 else ""
        parts.append("Measured features: " + "; ".join(hints[:3]) + more + ".")
    if warnings:
        parts.append("Warnings: " + " ".join(warnings))
    if uncertain:
        parts.append("Uncertain result: send for human review.")
    parts.append("Experimental model, not a validated grading instrument.")
    return " ".join(parts)


def _build_result(prep, probs: np.ndarray, predictor: Predictor) -> dict:
    order = np.argsort(probs)[::-1]
    best, second = config.CATEGORIES[order[0]], config.CATEGORIES[order[1]]
    confidence, p2 = float(probs[order[0]]), float(probs[order[1]])
    margin = confidence - p2

    meta = predictor.meta
    # The backend's REVIEW_CONFIDENCE_THRESHOLD (env/.env) wins, so both sides agree.
    conf_thr = float(os.getenv("REVIEW_CONFIDENCE_THRESHOLD")
                     or meta.get("review_confidence_threshold", config.REVIEW_CONFIDENCE_THRESHOLD))
    margin_thr = float(meta.get("review_margin_threshold", config.REVIEW_MARGIN_THRESHOLD))
    uncertain = confidence < conf_thr or margin < margin_thr or bool(prep.warnings)

    features = compute_features(prep.gray, prep.mask, prep.contour)
    hints = describe_features(features, meta.get("feature_reference"))

    return {
        "category": best,
        "category_name": config.CATEGORY_NAMES[best],
        "confidence": round(confidence, 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(config.CATEGORIES, probs)},
        "margin": round(margin, 4),
        "uncertain": uncertain,
        "needs_review": uncertain,
        "reasoning": _reasoning(best, confidence, second, p2, hints, prep.warnings, uncertain),
        "features": features,
        "explanation_hints": hints,
        "warnings": list(prep.warnings),
        "model_version": predictor.version,
        "experimental": True,
    }


def analyze_image(image_path: str | Path, *, tta: bool = True) -> dict:
    """Classify one seed X-ray image.

    Returns:
        category          "ND" | "LD" | "MD" | "HD"
        category_name     e.g. "High Damage"
        confidence        calibrated probability of `category`, 0..1
        probabilities     {"ND": p, "LD": p, "MD": p, "HD": p}, sums to 1
        margin            confidence minus the second-highest probability
        uncertain         True if confidence < 0.7, margin < 0.15, or any warning
        needs_review      same as `uncertain` (the backend's key)
        reasoning         one-paragraph summary, ready for the backend/report
        features          OpenCV measurements of the seed (see features.py)
        explanation_hints plain-language notes on unusual features
        warnings          problems with the input image (empty if none)
        model_version     which trained model produced this
        experimental      always True

    Raises ImageAnalysisError (a ValueError) if the file is missing or not an image.
    """
    prep = preprocess_image(image_path)
    predictor = get_predictor()
    probs = predictor.probabilities(prep.crop[None], tta=tta)[0]
    return _build_result(prep, probs, predictor)


def analyze_images(image_paths: list[str | Path], *, tta: bool = True) -> list[dict]:
    """Classify many images in one call (same results as analyze_image, one per path).

    Returns one dict per path, in the same order, each with an extra
    "image_path" key. A file that cannot be read does not stop the batch: its
    entry is {"image_path": ..., "error": "..."} instead of a result.
    """
    preps, errors = {}, {}
    for i, path in enumerate(image_paths):
        try:
            preps[i] = preprocess_image(path)
        except ImageAnalysisError as exc:
            errors[i] = str(exc)
    results: list[dict] = []
    probs = {}
    if preps:
        predictor = get_predictor()
        idx = list(preps)
        batch = predictor.probabilities(np.stack([preps[i].crop for i in idx]), tta=tta)
        probs = dict(zip(idx, batch))
    for i, path in enumerate(image_paths):
        if i in errors:
            results.append({"image_path": str(path), "error": errors[i]})
        else:
            results.append({"image_path": str(path), **_build_result(preps[i], probs[i], predictor)})
    return results
