"""Seed X-ray image analysis (Member 1).

    from image_analysis import analyze_image
    result = analyze_image("data/uploads/seed.bmp")
    result["category"], result["confidence"], result["needs_review"]

See image_analysis/README.md for the full output and how to retrain.
"""

from image_analysis.config import CATEGORIES, CATEGORY_NAMES
from image_analysis.preprocess import ImageAnalysisError


def analyze_image(image_path, *, tta: bool = True) -> dict:
    """Classify one seed X-ray image. See predict.analyze_image for the output."""
    from image_analysis.predict import analyze_image as _analyze  # torch loads on first call only

    return _analyze(image_path, tta=tta)


__all__ = ["analyze_image", "ImageAnalysisError", "CATEGORIES", "CATEGORY_NAMES"]
