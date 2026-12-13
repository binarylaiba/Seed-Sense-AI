"""Load an X-ray image, find the seed and cut a fixed window around it.

The same steps run in training and in analyze_image(), so the model always
sees images prepared the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from image_analysis import config

# Blobs smaller than this (pixels, at 200x200) are noise, not seeds.
MIN_SEED_AREA = 80
# Pixels darker than this are never part of a seed.
SEED_THRESHOLD_FLOOR = 12
# Training images have a black background. A brighter border means the image
# probably comes from another setup.
BACKGROUND_MAX = 40


class ImageAnalysisError(ValueError):
    """The file is missing or cannot be read as an image."""


@dataclass
class Preprocessed:
    gray: np.ndarray            # EXPECTED_SIZE x EXPECTED_SIZE, uint8
    mask: np.ndarray            # same size, uint8 0/1: the seed
    contour: np.ndarray | None  # outline of the seed (None if no seed found)
    crop: np.ndarray            # CROP_SIZE x CROP_SIZE, uint8: the model input
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------ loading

def _to_gray_uint8(img: np.ndarray) -> tuple[np.ndarray, list[str]]:
    notes: list[str] = []
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        if img.shape[2] == 3:
            img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY)
        else:
            img = img[:, :, 0]
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = np.zeros(img.shape, np.uint8) if hi <= lo else ((img - lo) * (255.0 / (hi - lo))).astype(np.uint8)
        notes.append("Image was not 8-bit; its brightness was rescaled, so densities may not match the training images.")
    return np.ascontiguousarray(img), notes


def load_gray(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read any common image format as 8-bit grayscale."""
    p = Path(path)
    if not p.is_file():
        raise ImageAnalysisError(f"File not found: {p}")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            with Image.open(p) as im:
                img = np.array(im)
        except Exception as exc:
            raise ImageAnalysisError(f"Cannot read {p.name} as an image: {exc}") from exc
    if img.size == 0:
        raise ImageAnalysisError(f"{p.name} is empty.")
    return _to_gray_uint8(img)


def _pad_to(gray: np.ndarray, size: int) -> np.ndarray:
    h, w = gray.shape
    top, left = (size - h) // 2, (size - w) // 2
    return cv2.copyMakeBorder(gray, top, size - h - top, left, size - w - left,
                              cv2.BORDER_CONSTANT, value=0)


def fit_to_expected_size(gray: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    """Bring the image to EXPECTED_SIZE x EXPECTED_SIZE.

    Slightly smaller images (one training file is 200x190) are padded with
    black, which keeps the seed's scale. Anything else is scaled, with a warning.
    """
    s = config.EXPECTED_SIZE
    h, w = gray.shape
    info = {"original_size": [int(w), int(h)]}
    if (h, w) == (s, s):
        return gray, [], info
    if max(h, w) <= s and min(h, w) >= 0.8 * s:
        return _pad_to(gray, s), [], info
    scale = s / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)
    warn = (f"Image is {w}x{h}; it was scaled to {s}x{s}. The model was trained on "
            f"{s}x{s} images from one X-ray setup, so seed size may not be comparable.")
    return _pad_to(resized, s), [warn], info


# -------------------------------------------------------------- segmentation

def segment_seed(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Find the seed: the largest bright blob. Returns mask, contour, info."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu sits between background and seed; half of it keeps the seed's
    # thinner (darker) edges inside the mask.
    threshold = max(SEED_THRESHOLD_FLOOR, 0.5 * float(otsu))
    binary = (blur > threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    objects = [c for c in contours if cv2.contourArea(c) >= MIN_SEED_AREA]

    h, w = gray.shape
    frame = np.concatenate([gray[:5].ravel(), gray[-5:].ravel(), gray[:, :5].ravel(), gray[:, -5:].ravel()])
    info = {
        "threshold": round(threshold, 1),
        "n_objects": len(objects),
        "background_level": float(np.median(frame)),
    }
    mask = np.zeros_like(gray, dtype=np.uint8)
    if not objects:
        return mask, None, info

    seed = max(objects, key=cv2.contourArea)
    cv2.drawContours(mask, [seed], -1, 1, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(seed)
    info["bbox"] = [int(x), int(y), int(bw), int(bh)]
    info["touches_border"] = bool(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1)
    return mask, seed, info


def crop_around_seed(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Cut a CROP_SIZE window centred on the seed, background set to black."""
    size = config.CROP_SIZE
    warnings: list[str] = []
    if mask.any():
        keep = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        seed_only = gray * keep
        m = cv2.moments(mask, binaryImage=True)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        _, _, bw, bh = cv2.boundingRect(mask)
    else:
        seed_only = gray
        cy, cx = (gray.shape[0] - 1) / 2, (gray.shape[1] - 1) / 2
        bw = bh = 0

    side = size
    if max(bw, bh) + 8 > size:
        side = max(bw, bh) + 8
        warnings.append("The seed is larger than any seed in the training images; it was shrunk to fit.")
    padded = cv2.copyMakeBorder(seed_only, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    x0 = int(round(cx)) - side // 2 + side
    y0 = int(round(cy)) - side // 2 + side
    window = padded[y0:y0 + side, x0:x0 + side]
    if side != size:
        window = cv2.resize(window, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(window), warnings


# ------------------------------------------------------------------- public

def preprocess_image(image: str | Path | np.ndarray) -> Preprocessed:
    """Full preparation of one image. Accepts a file path or a numpy array."""
    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ImageAnalysisError("Empty image array.")
        gray, warnings = _to_gray_uint8(image)
    else:
        gray, warnings = load_gray(image)

    gray, size_warnings, info = fit_to_expected_size(gray)
    warnings += size_warnings

    mask, contour, seg_info = segment_seed(gray)
    info.update(seg_info)
    if seg_info["n_objects"] == 0:
        warnings.append("No seed found in the image.")
    elif seg_info["n_objects"] > 1:
        warnings.append(f"{seg_info['n_objects']} separate objects found; the model expects one seed "
                        "per image, so only the largest was analysed.")
    if seg_info["background_level"] > BACKGROUND_MAX:
        warnings.append(f"Background is not black (brightness {seg_info['background_level']:.0f}/255); the model "
                        "was trained on X-ray images with a black background, so this result may be unreliable.")
    if seg_info.get("touches_border"):
        warnings.append("The seed touches the image edge and may be cut off.")

    crop, crop_warnings = crop_around_seed(gray, mask)
    warnings += crop_warnings
    return Preprocessed(gray=gray, mask=mask, contour=contour, crop=crop, warnings=warnings, info=info)
