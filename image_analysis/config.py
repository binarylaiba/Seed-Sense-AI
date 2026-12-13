"""Settings for the image analysis module (Member 1)."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

CATEGORIES = ("ND", "LD", "MD", "HD")
CATEGORY_NAMES = {
    "ND": "No Damage",
    "LD": "Low Damage",
    "MD": "Medium Damage",
    "HD": "High Damage",
}

# Dataset: github.com/divyanthlg/canola_radiography_dataset, one folder per category.
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "canola"

# The trained model. SEEDSENSE_MODEL_DIR points elsewhere if needed.
MODEL_DIR = Path(os.getenv("SEEDSENSE_MODEL_DIR", PROJECT_ROOT / "models"))
MODEL_META_FILE = "seed_classifier.json"

DOCS_DIR = PROJECT_ROOT / "docs"

# Training images are 200x200, one seed on a black background.
EXPECTED_SIZE = 200
# Window cut around the seed centre. A fixed window keeps the seed's size
# visible to the model (shrunken or swollen seeds matter).
CROP_SIZE = 128
# Backbone input size (ImageNet models).
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# A result is marked uncertain (needs human review) below this confidence,
# or when the top two classes are closer than the margin.
# Same default as the backend's REVIEW_CONFIDENCE_THRESHOLD.
REVIEW_CONFIDENCE_THRESHOLD = float(os.getenv("REVIEW_CONFIDENCE_THRESHOLD", "0.7"))
REVIEW_MARGIN_THRESHOLD = 0.15
