# SeedSense AI – Image analysis (Member 1)

Classifies one canola seed X-ray image as **ND / LD / MD / HD** (no, low,
medium, high damage) with a calibrated confidence. It runs locally from a model
file in `models/`; no API and no key needed.

> Experimental: trained on one public dataset from one X-ray setup. It is not a
> validated grading instrument. Results it is unsure about are marked for human
> review.

## Use it (Member 3: the inspection agent's tool)

```python
from image_analysis import analyze_image, ImageAnalysisError

r = analyze_image("data/samples/MD021.bmp")
```

Real output (this seed is labelled MD; the model says HD, the class next to it):

```json
{
  "category": "HD",
  "category_name": "High Damage",
  "confidence": 0.9337,
  "probabilities": {"ND": 0.0002, "LD": 0.0003, "MD": 0.0658, "HD": 0.9337},
  "margin": 0.8679,
  "uncertain": false,
  "needs_review": false,
  "reasoning": "Model predicts HD (High Damage) with confidence 0.93; next most likely is MD (0.07). Measured features: Outline has dents or folds (measured 0.977; 80% of undamaged seeds: 0.983 to 0.989); More internal edges, such as cracks or wrinkles (measured 0.248; 80% of undamaged seeds: 0.032 to 0.185). Experimental model, not a validated grading instrument.",
  "features": {"area_px": 4876.0, "circularity": 0.8525, "solidity": 0.9773, "aspect_ratio": 1.0887,
               "mean_intensity": 118.77, "intensity_std": 22.05, "dark_fraction": 0.0696, "edge_density": 0.2484},
  "explanation_hints": [
    "Outline has dents or folds (measured 0.977; 80% of undamaged seeds: 0.983 to 0.989)",
    "More internal edges, such as cracks or wrinkles (measured 0.248; 80% of undamaged seeds: 0.032 to 0.185)"
  ],
  "warnings": [],
  "model_version": "efficientnet_b0-ft-20261213",
  "experimental": true
}
```

| Field | Meaning |
|---|---|
| `category`, `confidence` | The prediction and its calibrated probability (0–1). A confidence of 0.8 is right about 80% of the time. |
| `probabilities` | All four classes; sums to 1. |
| `margin` | Gap to the second most likely class. Small margin = the model hesitates between two classes. |
| `uncertain` / `needs_review` | `true` if confidence < 0.7, margin < 0.15, or the image has a warning. Same value; `needs_review` is the backend's key. The 0.7 follows the backend's `REVIEW_CONFIDENCE_THRESHOLD` setting when it is set. |
| `reasoning` | One paragraph, ready to show or store. |
| `features`, `explanation_hints` | OpenCV measurements of the seed and plain-language notes where they differ from undamaged seeds. They are measured separately from the network, so the agent can describe what the seed looks like. |
| `warnings` | Problems with the input: no seed, several objects, background not black, wrong size, seed cut off. Any warning makes the result uncertain. |

Errors: a missing file or a file that is not an image raises
`ImageAnalysisError` (a `ValueError`).

Many images at once (for example a batch upload):

```python
from image_analysis import analyze_images

results = analyze_images(["data/samples/HD348.bmp", "data/samples/ND425.bmp", "broken.bmp"])
```

Returns one result per path, in the same order, each with an extra
`image_path` key. A file that cannot be read does not stop the batch: its entry
is `{"image_path": "broken.bmp", "error": "..."}` instead of a result.

The output already has the four keys the backend reads (`category`,
`confidence`, `reasoning`, `needs_review`), so `run_inspection` in the agents
package can pass it straight through, adding the agent's own reasoning.

**For the agent prompt:** use `category` and `confidence` as given; do not let
the LLM change the category. Use `explanation_hints` and `warnings` to explain,
and send `needs_review: true` cases to a person.

### What the model expects

One seed per image, black background, 200×200 like the training images. Other
sizes are handled, but with a warning. X-ray images from another machine or
photos are outside what it was trained on.

### Heatmap for the review screen (Member 5)

```python
from image_analysis.visualize import save_explanation
save_explanation("data/uploads/3.bmp", "data/uploads/3_gradcam.png")
```

Writes the seed next to a Grad-CAM overlay: brighter = the area that drove the
prediction.

## Install

```bash
# PyTorch first: GPU build (RTX 50xx needs CUDA 12.8+) or CPU build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# or: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-ml.txt
```

A CPU is enough to run `analyze_image`: about 0.06 s per image on 4 CPU threads (0.01 s with `tta=False`).

## Retrain and evaluate

Put the dataset in `data/raw/canola/{ND,LD,MD,HD}/` (from
https://github.com/divyanthlg/canola_radiography_dataset, folder `dataset/`; it is
not committed), then:

```bash
python -m image_analysis.train        # EfficientNet-B0, ~1 min on a GPU; writes models/ and docs/ml_metrics.md
python -m image_analysis.cross_validate   # 5-fold comparison of networks and a feature baseline, ~15 min
python -m image_analysis.explore      # per-class seed measurements: docs/class_features.json and chart
python -m image_analysis.evaluate     # re-scores the saved model on its test split
python -m image_analysis.evaluate --refresh-feature-reference   # after editing features.py (no retraining)
python -m image_analysis.samples      # refreshes data/samples/ and expected.json
pytest                                # tests
```

How it works:

1. **Preprocess** (`preprocess.py`): grayscale, find the seed (threshold +
   largest contour), cut a 128×128 window around it, background set to black.
2. **Network** (`model.py`, `train.py`): EfficientNet-B0 pretrained on
   ImageNet (best macro-F1 in 5-fold cross-validation against ResNet18,
   ResNet50 and averages of them, at 8 MB; train another with `--arch`),
   fine-tuned on the X-rays with rotation/flip augmentation and class weights
   (HD is the rarest class). Stratified 70/15/15 split after removing exact
   duplicates; the best epoch is chosen on validation macro-F1.
3. **Calibrate**: temperature scaling on the validation set, so confidences
   are honest.
4. **Predict** (`predict.py`): average over 8 rotations/flips, apply the
   temperature, mark uncertain cases.

Results: [docs/ml_evaluation.md](../docs/ml_evaluation.md) (5-fold numbers in
[docs/cross_validation.md](../docs/cross_validation.md)).
