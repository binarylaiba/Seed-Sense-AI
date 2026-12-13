"""Dataset scanning, duplicate check, split, and the training Dataset."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2

from image_analysis import config
from image_analysis.features import compute_features
from image_analysis.preprocess import load_gray, preprocess_image

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def scan_dataset(data_dir: Path) -> list[dict]:
    """[{"path": ..., "label": 0..3}] from one folder per category."""
    items = []
    for idx, code in enumerate(config.CATEGORIES):
        folder = Path(data_dir) / code
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing category folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                items.append({"path": str(p), "label": idx})
    return items


def remove_duplicates(items: list[dict]) -> tuple[list[dict], dict]:
    """Drop exact pixel duplicates so the same seed is never in train and test.

    Duplicates within one category keep one copy; duplicates with different
    labels are contradictory and are all dropped.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        gray, _ = load_gray(it["path"])
        groups[hashlib.md5(gray.tobytes()).hexdigest()].append(it)
    kept, same, conflicts = [], [], []
    for group in groups.values():
        labels = {g["label"] for g in group}
        if len(labels) > 1:
            conflicts.append([Path(g["path"]).name for g in group])
        else:
            kept.append(group[0])
            if len(group) > 1:
                same.append([Path(g["path"]).name for g in group])
    report = {
        "images_found": len(items),
        "images_kept": len(kept),
        "duplicate_groups_same_label": len(same),
        "duplicates_dropped": sum(len(g) - 1 for g in same),
        "conflicting_groups": len(conflicts),
        "conflicting_images_dropped": sum(len(g) for g in conflicts),
        "examples": (same + conflicts)[:10],
    }
    kept.sort(key=lambda it: it["path"])
    return kept, report


def split_items(items: list[dict], val: float, test: float, seed: int) -> dict[str, list[dict]]:
    """Stratified train/val/test split."""
    labels = [it["label"] for it in items]
    rest, test_items = train_test_split(items, test_size=test, stratify=labels, random_state=seed)
    rest_labels = [it["label"] for it in rest]
    train_items, val_items = train_test_split(rest, test_size=val / (1 - test), stratify=rest_labels,
                                              random_state=seed)
    return {"train": train_items, "val": val_items, "test": test_items}


def prepare(items: list[dict]) -> dict:
    """Run the shared preprocessing on every image of a split."""
    crops, labels, feats, warn_counter = [], [], [], Counter()
    for it in items:
        prep = preprocess_image(it["path"])
        crops.append(prep.crop)
        labels.append(it["label"])
        feats.append(compute_features(prep.gray, prep.mask, prep.contour))
        for w in prep.warnings:
            warn_counter[w.split(";")[0].split(".")[0]] += 1
    return {
        "crops": np.stack(crops),
        "labels": np.array(labels, dtype=np.int64),
        "features": feats,
        "warnings": dict(warn_counter),
        "paths": [it["path"] for it in items],
    }


def train_augment() -> v2.Compose:
    """A seed can lie at any angle; density (brightness) jitter stays small."""
    return v2.Compose([
        v2.RandomRotation(degrees=180, interpolation=v2.InterpolationMode.BILINEAR, fill=0),
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05), fill=0),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
    ])


class CropDataset(Dataset):
    """uint8 crops held in memory; returns (1, S, S) uint8 tensors."""

    def __init__(self, crops: np.ndarray, labels: np.ndarray, augment: v2.Compose | None = None):
        self.crops = torch.from_numpy(crops).unsqueeze(1)
        self.labels = torch.from_numpy(labels)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = self.crops[i]
        if self.augment is not None:
            x = self.augment(x)
        return x, self.labels[i]
