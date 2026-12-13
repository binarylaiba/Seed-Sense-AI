# Image analysis – evaluation report (Member 1)

Model: `efficientnet_b0-ft-20261213`, an ImageNet-pretrained EfficientNet-B0
fine-tuned on canola seed X-rays. Auto-generated tables:
[ml_metrics.md](ml_metrics.md) (held-out test set) and
[cross_validation.md](cross_validation.md) (5-fold).
How to use it: [image_analysis/README.md](../image_analysis/README.md).

## Summary

- **About 87% accuracy, macro-F1 0.86** in 5-fold cross-validation
  (87.4% ± 1.4%, 0.858 ± 0.017). The held-out test set gives the same:
  87.4% accuracy, macro-F1 0.852 on 452 images.
- **Every mistake is to a neighbouring class** (ND↔LD, LD↔MD, MD↔HD). No
  test seed was off by two or more classes, and no HD seed was called ND or LD.
- **The confidence is honest**: at 0.9+ the model is right 97% of the time,
  and in every confidence band accuracy is close to the stated confidence
  (calibration error 0.022).
- **A network is needed**: a classifier on the OpenCV measurements alone
  reaches only 64% accuracy.
- Runs on a CPU in about 0.06 s per image; the model file is 8 MB. No API or
  GPU is needed to use it.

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

## What distinguishes the four classes

Measured with OpenCV on all 3010 images, with no model involved
(`python -m image_analysis.explore`; numbers in
[class_features.json](class_features.json)):

![Seed measurements by damage class](figures/class_features.png)

| Measurement (median) | ND | LD | MD | HD | Rank correlation with damage level |
|---|---|---|---|---|---|
| Internal edges (cracks, wrinkles) | 0.098 | 0.127 | 0.170 | 0.218 | +0.56 |
| Share of dark, low-density area | 4.2% | 5.1% | 7.1% | 10.6% | +0.53 |
| Mean brightness (density) | 132 | 126 | 123 | 114 | −0.36 |
| Uneven density inside | 18.6 | 18.1 | 20.4 | 23.5 | +0.33 |
| Seed area (pixels) | 4945 | 4986 | 5226 | 5644 | +0.25 |
| Roundness (1 = circle) | 0.879 | 0.877 | 0.871 | 0.847 | −0.27 |

- **Damage shows up mainly as cracks and low-density areas.** Internal edges
  and the share of dark area rise steadily from ND to HD. This is consistent
  with how X-rays work: cracks and voids absorb less, so they look darker.
- **More damaged seeds are larger and less round on average.** The median
  HD seed has 14% more area than the median ND seed.
- **ND and LD look almost the same** on every measurement; they differ in
  finer texture. Every measurement also overlaps a lot between classes, so no
  single number can sort seeds. That is why a network that learns texture is
  needed, and why neighbouring classes are the common mistakes.

## Method

1. Find the seed (threshold + largest contour) and cut a 128×128 window
   around its centre. A fixed window keeps the seed's size visible.
2. Fine-tune an ImageNet-pretrained network with random rotation, flips and
   small brightness changes (a seed has no "up").
3. Pick the epoch with the best validation macro-F1 (early stopping).
4. Calibrate with temperature scaling on the validation set.
5. Predict by averaging the 8 rotations/flips of the image.

### Which approach

Three networks, a classifier on the OpenCV measurements, and averages of the
networks were compared (CPU time: 4 threads, with 8-view averaging) with **5-fold cross-validation**
(`python -m image_analysis.cross_validate`): every image is in a test fold
once, and each fold trains from scratch.

| Approach | Macro-F1 | Accuracy | Model size | CPU time per image |
|---|---|---|---|---|
| Average of all three networks | 0.862 ± 0.015 | 87.8% ± 1.2% | 78 MB | 0.29 s |
| **EfficientNet-B0 (chosen)** | **0.858 ± 0.017** | **87.4% ± 1.4%** | **8 MB** | **0.06 s** |
| ResNet18 | 0.853 ± 0.020 | 87.0% ± 1.6% | 22 MB | 0.07 s |
| ResNet50 | 0.846 ± 0.015 | 86.3% ± 1.3% | 47 MB | 0.17 s |
| OpenCV measurements + logistic regression | 0.628 ± 0.025 | 63.8% ± 2.8% | – | – |

- **EfficientNet-B0** beat ResNet50 in 4 of 5 folds, at a sixth of the size
  and three times the speed.
- **Averaging networks** adds 0.004 macro-F1 (better in only 2 of 5 folds),
  well within the fold-to-fold spread, for ten times the model size and five
  times the CPU time. Not used.
- An earlier version of this module shipped ResNet50, picked on a single
  validation split. Cross-validation showed that pick was noise, so it was
  replaced.

## Results on the held-out test set

The same 452 images as before (seed-42 split; per-class details in
[ml_metrics.md](ml_metrics.md)).

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| ND – No Damage | 97.1% | 96.6% | 0.969 | 176 |
| LD – Low Damage | 84.4% | 81.0% | 0.827 | 100 |
| MD – Medium Damage | 82.2% | 79.5% | 0.808 | 122 |
| HD – High Damage | 74.6% | 87.0% | 0.803 | 54 |

![Confusion matrix](figures/confusion_matrix.png)

- **ND is easy** (F1 0.97).
- **LD↔MD and MD↔HD are the most confused pairs** (23 test images each);
  ND↔LD follows (11).
- HD has the lowest precision: some MD seeds are called HD (16 of 122). The
  reverse, HD called MD, happens 7 times in 54.
- Quadratic weighted kappa is 0.945: when the model is wrong, it is only
  slightly wrong. This suits a grading scale.

## Calibration

![Reliability diagram](figures/reliability.png)

| Confidence | Test images | Average confidence | Actually correct |
|---|---|---|---|
| 0.5–0.6 | 36 | 0.55 | 50% |
| 0.6–0.7 | 34 | 0.65 | 74% |
| 0.7–0.8 | 37 | 0.75 | 73% |
| 0.8–0.9 | 59 | 0.86 | 80% |
| 0.9–1.0 | 285 | 0.97 | 97% |

Accuracy follows confidence closely in every band; the 0.8–0.9 band is
slightly overconfident (86% stated, 80% correct). Expected calibration error
is 0.017 before and 0.022 after temperature scaling (temperature 0.979,
fitted on validation; we keep it rather than tune on test).

## Human review threshold

`analyze_image()` marks a result for review when confidence < 0.7, the top
two classes are within 0.15, or the image has a warning. The backend applies
the same `REVIEW_CONFIDENCE_THRESHOLD` (default 0.7), and `analyze_image()`
follows that setting when it is changed.

| Threshold | Decided automatically | Sent to review | Accuracy of automatic decisions |
|---|---|---|---|
| 0.6 | 91.8% | 8.2% | 90.6% |
| **0.7 (current)** | 84.3% | 15.7% | 92.1% |
| 0.8 | 76.1% | 23.9% | 94.2% |
| 0.9 | 63.0% | 37.0% | 97.2% |

**0.7 is a good default**: about one seed in six goes to a person, and 92%
of the automatic decisions are right. Raising it to 0.8 buys two more points
of automatic accuracy for sending one seed in four to review. This is a team
decision (backend `.env`).

## Explanations

Each result includes OpenCV measurements of the seed and notes where they
differ from undamaged seeds (for example "More internal edges, such as cracks
or wrinkles"). These are measured separately from the network, so the agent
can describe the seed without inventing details.

For the review screen, Grad-CAM shows which part of the seed drove the
prediction:

| HD seed, predicted HD (1.00) | MD seed, predicted HD (0.93): a confident mistake |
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
- **Confident mistakes exist** between neighbouring classes. In
  `data/samples/`, MD021 and MD035 (both MD) are predicted HD at 0.93 and
  0.97, and LD511 is predicted ND at 0.84. None of these would be sent to
  review.
- **Experimental, not a validated grading instrument.** Every result carries
  `"experimental": true`.

## Reproduce

```bash
python -m image_analysis.explore          # class measurements and chart
python -m image_analysis.cross_validate   # 5-fold comparison, ~15 min on an RTX 5080
python -m image_analysis.train            # EfficientNet-B0 on the seed-42 split, ~1 min; writes models/ and ml_metrics.md
python -m image_analysis.evaluate         # re-scores models/ on the saved test split
pytest                                    # 16 tests, incl. fixed sample images in data/samples/
```

Training log: [models/train_log.txt](../models/train_log.txt). Single-split
comparison: [model_comparison.json](model_comparison.json).
