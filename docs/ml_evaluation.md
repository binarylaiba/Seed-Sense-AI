# Image analysis – evaluation report (Member 1)

Model: `resnet50-ft-20261213`, an ImageNet-pretrained ResNet50 fine-tuned on
canola seed X-rays. Full auto-generated tables: [ml_metrics.md](ml_metrics.md).
How to use it: [image_analysis/README.md](../image_analysis/README.md).

## Summary

- **87.4% accuracy, macro-F1 0.855** on 452 test images the model never saw
  during training, model selection or calibration (95% interval for accuracy
  roughly 84–90%).
- **Every mistake is to a neighbouring class** (ND↔LD, LD↔MD, MD↔HD). No
  seed was off by two or more classes, and no HD seed was called ND or LD.
- **The confidence is mostly honest**: at 0.9+ confidence the model is right
  97% of the time. Between 0.7 and 0.85 it is overconfident (see Calibration),
  which is why we suggest a review threshold of 0.8.
- Runs on a CPU in about 0.17 s per image; no API or GPU is needed to use it.

## Data

Source: https://github.com/divyanthlg/canola_radiography_dataset (3029 BMP
images, 200×200, one seed on a black background; the repository has no README
or license, so label definitions are not documented).

| Step | Result |
|---|---|
| Exact pixel duplicates | 19 removed, so the same image cannot appear in both training and test; 0 duplicates had conflicting labels |
| Images used | 3010 |
| Split (stratified, seed 42) | train 2106 / validation 452 / test 452 |
| Test set by class | ND 176, LD 100, MD 122, HD 54 |
| Preprocessing issues | 7 images (0.2%) have a small second fragment or a seed touching the edge; kept, the largest object is analysed |

HD is the rarest class (12%), so training uses class weights.

## Method

1. Find the seed (threshold + largest contour) and cut a 128×128 window
   around its centre. A fixed window keeps the seed's size visible.
2. Fine-tune an ImageNet-pretrained network with random rotation, flips and
   small brightness changes (a seed has no "up").
3. Pick the epoch with the best validation macro-F1 (early stopping).
4. Calibrate with temperature scaling on the validation set.
5. Predict by averaging the 8 rotations/flips of the image.

### Which network

Three backbones were trained the same way. The choice was made on
**validation** macro-F1, before looking at test results.

| Network | Validation macro-F1 | Test accuracy | Test macro-F1 | File size | Training time (RTX 5080) |
|---|---|---|---|---|---|
| ResNet18 | 0.877 | 83.6% | 0.814 | 22 MB | 0.4 min |
| EfficientNet-B0 | 0.867 | 87.4% | 0.852 | 8 MB | 0.8 min |
| **ResNet50 (chosen)** | **0.887** | **87.4%** | **0.855** | 47 MB | 1.4 min |

EfficientNet-B0 scores almost the same on test at a sixth of the size. It is
the fallback if the 47 MB file is a problem (`--arch efficientnet_b0`).

## Results on the test set

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| ND – No Damage | 97.6% | 93.8% | 0.957 | 176 |
| LD – Low Damage | 85.2% | 75.0% | 0.798 | 100 |
| MD – Medium Damage | 78.6% | 90.2% | 0.840 | 122 |
| HD – High Damage | 81.8% | 83.3% | 0.826 | 54 |

![Confusion matrix](figures/confusion_matrix.png)

- **ND is easy** (F1 0.96).
- **LD is the hardest**: a fifth of LD seeds are called MD. LD↔MD is the most
  confused pair (23 test images), then MD↔HD (19).
- Quadratic weighted kappa is 0.944: when the model is wrong, it is only
  slightly wrong. This suits a grading scale.

## Calibration

The model's confidence was compared with how often it is actually right.

![Reliability diagram](figures/reliability.png)

| Confidence | Test images | Average confidence | Actually correct |
|---|---|---|---|
| 0.5–0.6 | 37 | 0.55 | 70% |
| 0.6–0.7 | 26 | 0.64 | 58% |
| 0.7–0.8 | 36 | 0.75 | 61% |
| 0.8–0.9 | 62 | 0.85 | 79% |
| 0.9–1.0 | 290 | 0.98 | 97% |

Expected calibration error is low both before (0.027) and after (0.038)
temperature scaling. The temperature (0.883) was fitted on validation and did
not improve the test set; we keep it rather than tune on test. The weak spot
is the **0.7–0.85 range**, where the model claims about 75–85% but is right
61–79% of the time.

## Human review threshold

`analyze_image()` marks a result for review when confidence < 0.7, the top
two classes are within 0.15, or the image has a warning. The backend applies
the same 0.7 (`REVIEW_CONFIDENCE_THRESHOLD`).

| Threshold | Decided automatically | Sent to review | Accuracy of automatic decisions |
|---|---|---|---|
| 0.6 | 91.6% | 8.4% | 88.9% |
| **0.7 (current)** | 85.8% | 14.2% | 91.0% |
| **0.8 (suggested)** | 77.9% | 22.1% | 94.0% |
| 0.9 | 64.2% | 35.8% | 97.2% |

**Suggestion: set `REVIEW_CONFIDENCE_THRESHOLD=0.8`.** About one seed in five
goes to a person, and 94% of the automatic decisions are right. That skips the
overconfident 0.7–0.8 band. `analyze_image()` follows the same setting. This
is a team decision (backend `.env`).

## Explanations

Each result includes OpenCV measurements of the seed and notes where they
differ from undamaged seeds (for example "More internal edges, such as cracks
or wrinkles"). These are measured separately from the network, so the agent
can describe the seed without inventing details.

For the review screen, Grad-CAM shows which part of the seed drove the
prediction:

| HD seed, predicted HD (0.99) | MD seed, predicted HD (0.87): a confident mistake |
|---|---|
| ![](figures/gradcam_HD348.png) | ![](figures/gradcam_MD021.png) |

In the second case the model focuses on a large crack. That is a plausible
reason to call it HD; the label says MD. Borderline seeds like this are why
the review step matters.

## Limitations

- **One dataset, one X-ray setup.** Images from another machine, with another
  background or scale, are outside what the model has seen. Such inputs are
  flagged with warnings where they can be detected (size, background, number of
  objects).
- **Label definitions are unknown.** The dataset does not document how ND,
  LD, MD and HD were assigned.
- **One split, 452 test images.** No cross-validation; the accuracy figure
  has an uncertainty of about ±3 points.
- **Confident mistakes exist** between neighbouring classes (for example
  MD021 and MD035 in `data/samples/`, both MD and predicted HD at 0.83–0.87).
- **Experimental, not a validated grading instrument.** Every result carries
  `"experimental": true`.

## Reproduce

```bash
python -m image_analysis.train       # ResNet50, 60 epochs max, early stopping; ~1.5 min on an RTX 5080
python -m image_analysis.evaluate    # re-scores models/ on the saved test split, rewrites ml_metrics.md
pytest                               # 14 tests, incl. fixed sample images in data/samples/
```

Training log: [models/train_log.txt](../models/train_log.txt). Comparison
data: [model_comparison.json](model_comparison.json).
