"""Tests for the image analysis module.  Run: pytest tests/"""

import json

import cv2
import numpy as np
import pytest

from image_analysis import CATEGORIES, ImageAnalysisError, config
from image_analysis.preprocess import preprocess_image

SAMPLES = config.PROJECT_ROOT / "data" / "samples"
EXPECTED = SAMPLES / "expected.json"
HAS_MODEL = (config.MODEL_DIR / config.MODEL_META_FILE).is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="no trained model in models/")


def sample_files():
    return sorted(SAMPLES.glob("*.bmp"))


def synthetic_seed(size=200, background=0, centers=((100, 100),), radius=30) -> np.ndarray:
    img = np.full((size, size), background, np.uint8)
    for c in centers:
        cv2.ellipse(img, c, (radius, int(radius * 0.85)), 0, 0, 360, 150, -1)
    return img


# ------------------------------------------------------------ preprocessing

def test_preprocess_finds_one_seed_and_crops():
    prep = preprocess_image(synthetic_seed())
    assert prep.crop.shape == (config.CROP_SIZE, config.CROP_SIZE)
    assert prep.crop.dtype == np.uint8
    assert prep.info["n_objects"] == 1
    assert prep.warnings == []


def test_blank_image_warns():
    prep = preprocess_image(np.zeros((200, 200), np.uint8))
    assert any("No seed" in w for w in prep.warnings)


def test_two_seeds_warn():
    prep = preprocess_image(synthetic_seed(centers=((50, 100), (150, 100)), radius=25))
    assert any("separate objects" in w for w in prep.warnings)


def test_bright_background_warns():
    prep = preprocess_image(synthetic_seed(background=200))
    assert any("Background is not black" in w for w in prep.warnings)


def test_slightly_smaller_image_is_padded_without_warning():
    prep = preprocess_image(synthetic_seed()[:190])
    assert prep.gray.shape == (200, 200)
    assert prep.warnings == []


def test_large_image_is_scaled_with_warning():
    big = cv2.resize(synthetic_seed(), (400, 400))
    prep = preprocess_image(big)
    assert prep.gray.shape == (200, 200)
    assert any("scaled" in w for w in prep.warnings)


def test_missing_file_raises():
    with pytest.raises(ImageAnalysisError):
        preprocess_image("does/not/exist.bmp")


def test_non_image_file_raises(tmp_path):
    bad = tmp_path / "fake.bmp"
    bad.write_text("not an image")
    with pytest.raises(ImageAnalysisError):
        preprocess_image(bad)


def test_sample_images_have_no_warnings():
    files = sample_files()
    if not files:
        pytest.skip("no sample images")
    for f in files:
        assert preprocess_image(f).warnings == [], f.name


# --------------------------------------------------------------- the model

@needs_model
def test_output_format():
    from image_analysis import analyze_image

    r = analyze_image(sample_files()[0])
    for key in ("category", "category_name", "confidence", "probabilities", "margin", "uncertain",
                "needs_review", "reasoning", "features", "explanation_hints", "warnings",
                "model_version", "experimental"):
        assert key in r, key
    assert r["category"] in CATEGORIES
    assert set(r["probabilities"]) == set(CATEGORIES)
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["confidence"] == max(r["probabilities"].values())
    assert 0 <= r["margin"] <= r["confidence"] <= 1
    assert r["needs_review"] == r["uncertain"]
    assert r["experimental"] is True
    assert isinstance(r["reasoning"], str) and r["reasoning"]
    json.dumps(r)  # must be JSON-serializable for the backend


@needs_model
def test_same_image_same_answer():
    from image_analysis import analyze_image

    f = sample_files()[0]
    assert analyze_image(f) == analyze_image(f)


@needs_model
def test_samples_match_expected():
    from image_analysis import analyze_image

    if not EXPECTED.is_file():
        pytest.skip("no expected.json")
    for s in json.loads(EXPECTED.read_text())["samples"]:
        r = analyze_image(SAMPLES / s["file"])
        assert r["category"] == s["expected_category"], s["file"]
        assert abs(r["confidence"] - s["expected_confidence"]) < 0.02, s["file"]


@needs_model
def test_bad_input_is_marked_for_review(tmp_path):
    from image_analysis import analyze_image

    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), np.zeros((200, 200), np.uint8))
    r = analyze_image(path)
    assert r["needs_review"] is True
    assert r["warnings"]


@needs_model
def test_backend_contract():
    """The backend reads category/confidence/reasoning/needs_review (backend/agent_bridge.py)."""
    from image_analysis import analyze_image

    r = analyze_image(sample_files()[0])
    assert r["category"] in ("ND", "LD", "MD", "HD")
    assert isinstance(r["confidence"], float)
    assert isinstance(r["needs_review"], bool)


@needs_model
def test_batch_matches_single_and_keeps_order(tmp_path):
    from image_analysis import analyze_image, analyze_images

    bad = tmp_path / "broken.bmp"
    bad.write_text("not an image")
    files = sample_files()[:3]
    results = analyze_images([files[0], bad, files[1], files[2]])
    assert [r["image_path"] for r in results] == [str(files[0]), str(bad), str(files[1]), str(files[2])]
    assert "error" in results[1] and "category" not in results[1]
    for f, r in zip(files, [results[0], results[2], results[3]]):
        single = analyze_image(f)
        assert r["category"] == single["category"]
        assert abs(r["confidence"] - single["confidence"]) < 1e-3


def test_batch_of_unreadable_files_needs_no_model(tmp_path):
    from image_analysis import analyze_images

    assert analyze_images([tmp_path / "missing.bmp"])[0]["error"]
