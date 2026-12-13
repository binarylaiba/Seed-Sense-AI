"""Test-set metrics, charts and the auto-generated metrics report.

Run again on the saved model:  python -m image_analysis.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)

from image_analysis import config  # noqa: E402

# Chart colors (validated: categorical slots 1-2, light surface).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#9c9c9c"
SEQ_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


# ------------------------------------------------------------------ metrics

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> tuple[float, list]:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            gap = abs(correct[sel].mean() - conf[sel].mean())
            ece += sel.mean() * gap
            table.append({"bin": [round(lo, 2), round(hi, 2)], "count": int(sel.sum()),
                          "mean_confidence": round(float(conf[sel].mean()), 4),
                          "accuracy": round(float(correct[sel].mean()), 4)})
    return round(float(ece), 4), table


def compute_metrics(probs: np.ndarray, labels: np.ndarray, raw_probs: np.ndarray | None = None,
                    margin_threshold: float = config.REVIEW_MARGIN_THRESHOLD) -> dict:
    pred = probs.argmax(1)
    conf = probs.max(1)
    top2 = np.sort(probs, axis=1)[:, -2]
    margin = conf - top2
    diff = np.abs(pred - labels)
    prec, rec, f1, sup = precision_recall_fscore_support(labels, pred, labels=range(4), average=None,
                                                     zero_division=0)
    ece, rel = expected_calibration_error(probs, labels)

    review_table = []
    for t in THRESHOLDS:
        auto = conf >= t
        review_table.append({
            "threshold": t,
            "auto_share": round(float(auto.mean()), 4),
            "review_share": round(float(1 - auto.mean()), 4),
            "auto_accuracy": round(float((pred[auto] == labels[auto]).mean()), 4) if auto.any() else None,
        })
    rule_auto = (conf >= config.REVIEW_CONFIDENCE_THRESHOLD) & (margin >= margin_threshold)
    hd = config.CATEGORIES.index("HD")

    m = {
        "n_test": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, pred)), 4),
        "macro_f1": round(float(f1_score(labels, pred, average="macro")), 4),
        "quadratic_kappa": round(float(cohen_kappa_score(labels, pred, weights="quadratic")), 4),
        "within_one_class": round(float((diff <= 1).mean()), 4),
        "off_by_two_or_more": round(float((diff >= 2).mean()), 4),
        "per_class": {
            code: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                   "f1": round(float(f1[i]), 4), "support": int(sup[i])}
            for i, code in enumerate(config.CATEGORIES)
        },
        "confusion_matrix": confusion_matrix(labels, pred, labels=range(4)).tolist(),
        "hd_predicted_as_nd_or_ld": int(((labels == hd) & (pred <= 1)).sum()),
        "ece_calibrated": ece,
        "reliability_calibrated": rel,
        "review_thresholds": review_table,
        "review_rule": {
            "rule": f"confidence >= {config.REVIEW_CONFIDENCE_THRESHOLD} and margin >= {margin_threshold}",
            "auto_share": round(float(rule_auto.mean()), 4),
            "auto_accuracy": round(float((pred[rule_auto] == labels[rule_auto]).mean()), 4)
            if rule_auto.any() else None,
        },
    }
    if raw_probs is not None:
        m["ece_uncalibrated"], m["reliability_uncalibrated"] = expected_calibration_error(raw_probs, labels)
    return m


# ------------------------------------------------------------------- charts

def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusion(cm: list[list[int]], path: Path) -> None:
    cm = np.array(cm)
    share = cm / cm.sum(1, keepdims=True).clip(min=1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            color = "white" if share[i, j] > 0.5 else INK
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(4), list(config.CATEGORIES), fontsize=9, color=INK_2)
    ax.set_yticks(range(4), [f"{c} {config.CATEGORY_NAMES[c]}" for c in config.CATEGORIES], fontsize=8, color=INK_2)
    ax.set_xlabel("Predicted", color=INK_2)
    ax.set_ylabel("True", color=INK_2)
    ax.set_title("Test set: count and share of each true class", color=INK, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_reliability(metrics: dict, path: Path, min_count: int = 5) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=1, linestyle="--")
    ax.text(0.30, 0.255, "perfect calibration", color=INK_2, fontsize=8, rotation=38, ha="center")
    series = [("reliability_uncalibrated", ORANGE, "before calibration", metrics.get("ece_uncalibrated"), 10),
              ("reliability_calibrated", BLUE, "after calibration", metrics.get("ece_calibrated"), -16)]
    for key, color, name, ece, dy in series:
        rows = [r for r in (metrics.get(key) or []) if r["count"] >= min_count]
        if not rows:
            continue
        x = [r["mean_confidence"] for r in rows]
        y = [r["accuracy"] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=f"{name} (ECE {ece:.3f})")
        k = min(range(len(x)), key=lambda i: abs(x[i] - 0.75))
        ax.annotate(name, (x[k], y[k]), xytext=(0, dy), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Model confidence", color=INK_2)
    ax.set_ylabel("Share actually correct", color=INK_2)
    ax.set_title(f"Is the confidence honest? (test set, bins with {min_count}+ images)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_history(history: list[dict], path: Path) -> None:
    if not history:
        return
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150)
    for ax in (a1, a2):
        _style(ax)
        ax.set_xlabel("Epoch", color=INK_2)
    a1.plot(ep, [h["train_loss"] for h in history], color=BLUE, linewidth=2, label="training")
    a1.plot(ep, [h["val_loss"] for h in history], color=ORANGE, linewidth=2, label="validation")
    a1.annotate("training", (ep[-1], history[-1]["train_loss"]), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    a1.annotate("validation", (ep[-1], history[-1]["val_loss"]), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    a1.set_title("Loss", color=INK, fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    a2.plot(ep, [h["val_macro_f1"] for h in history], color=BLUE, linewidth=2)
    best = max(history, key=lambda h: h["val_macro_f1"])
    a2.plot([best["epoch"]], [best["val_macro_f1"]], marker="o", markersize=8, color=BLUE,
            markeredgecolor="white", markeredgewidth=2)
    a2.text(0.98, 0.06, f"best {best['val_macro_f1']:.3f} at epoch {best['epoch']} (dot)", transform=a2.transAxes,
            ha="right", fontsize=8, color=INK)
    a2.set_title("Validation macro-F1", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ------------------------------------------------------------------- report

def _pct(x):
    return "–" if x is None else f"{x:.1%}"


def write_report(metrics: dict, meta: dict, history: list[dict], docs_dir: Path) -> None:
    fig_dir = docs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(metrics["confusion_matrix"], fig_dir / "confusion_matrix.png")
    plot_reliability(metrics, fig_dir / "reliability.png")
    plot_history(history, fig_dir / "training_curves.png")
    (docs_dir / "ml_metrics.json").write_text(json.dumps({"metrics": metrics, "history": history}, indent=2))

    cm = np.array(metrics["confusion_matrix"])
    off = [(cm[i, j] + cm[j, i], config.CATEGORIES[i], config.CATEGORIES[j])
           for i in range(4) for j in range(i + 1, 4)]
    n_conf, a, b = max(off)
    lines = [
        "# Image analysis – test-set metrics",
        "",
        "> Generated by `image_analysis/evaluate.py`; rerun it after retraining. "
        "The written analysis is in [ml_evaluation.md](ml_evaluation.md).",
        "",
        f"- Model: `{meta['model_version']}` ({meta['arch']}, ImageNet-pretrained, fine-tuned), "
        f"temperature {meta['temperature']:.3f}",
        f"- Test images: {metrics['n_test']} (never used for training, model selection or calibration)",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {_pct(metrics['accuracy'])} |",
        f"| Macro-F1 | {metrics['macro_f1']:.3f} |",
        f"| Quadratic weighted kappa | {metrics['quadratic_kappa']:.3f} |",
        f"| Prediction within one class of the truth | {_pct(metrics['within_one_class'])} |",
        f"| Off by two or more classes | {_pct(metrics['off_by_two_or_more'])} |",
        f"| HD seeds predicted as ND or LD | {metrics['hd_predicted_as_nd_or_ld']} |",
        f"| Calibration error (ECE) before → after | {metrics.get('ece_uncalibrated', float('nan')):.3f} → "
        f"{metrics['ece_calibrated']:.3f} |",
        "",
        "## Per class",
        "",
        "| Class | Precision | Recall | F1 | Test images |",
        "|---|---|---|---|---|",
    ]
    for code, r in metrics["per_class"].items():
        lines.append(f"| {code} – {config.CATEGORY_NAMES[code]} | {_pct(r['precision'])} | {_pct(r['recall'])} | "
                     f"{r['f1']:.3f} | {r['support']} |")
    lines += [
        "",
        f"Most confused pair: **{a} ↔ {b}** ({n_conf} test images).",
        "",
        "## Confusion matrix",
        "",
        "Rows are the true class, columns the prediction.",
        "",
        "| True \\ Predicted | " + " | ".join(config.CATEGORIES) + " |",
        "|---|" + "---|" * 4,
    ]
    for i, code in enumerate(config.CATEGORIES):
        lines.append(f"| {code} | " + " | ".join(str(v) for v in cm[i]) + " |")
    lines += [
        "",
        "![Confusion matrix](figures/confusion_matrix.png)",
        "",
        "## Human review threshold",
        "",
        "Share of images the system would decide on its own (confidence at or above the threshold), "
        "and how often those automatic decisions are right. The rest go to human review.",
        "",
        "| Threshold | Decided automatically | Sent to review | Accuracy of automatic decisions |",
        "|---|---|---|---|",
    ]
    for r in metrics["review_thresholds"]:
        lines.append(f"| {r['threshold']} | {_pct(r['auto_share'])} | {_pct(r['review_share'])} | "
                     f"{_pct(r['auto_accuracy'])} |")
    rr = metrics["review_rule"]
    lines += [
        "",
        f"Rule used by `analyze_image()` ({rr['rule']}): {_pct(rr['auto_share'])} decided automatically, "
        f"{_pct(rr['auto_accuracy'])} of those correct.",
        "",
        "## Calibration",
        "",
        "![Reliability diagram](figures/reliability.png)",
        "",
        "| Confidence bin | Images | Mean confidence | Actually correct |",
        "|---|---|---|---|",
    ]
    for r in metrics["reliability_calibrated"]:
        lines.append(f"| {r['bin'][0]}–{r['bin'][1]} | {r['count']} | {r['mean_confidence']:.3f} | "
                     f"{_pct(r['accuracy'])} |")
    if history:
        lines += ["", "## Training", "", "![Training curves](figures/training_curves.png)", ""]
    (docs_dir / "ml_metrics.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------- CLI

def main() -> None:
    from image_analysis.data import prepare
    from image_analysis.predict import Predictor, softmax

    ap = argparse.ArgumentParser(description="Re-evaluate the saved model on its test split.")
    ap.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    ap.add_argument("--docs-dir", type=Path, default=config.DOCS_DIR)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--refresh-feature-reference", action="store_true",
                    help="recompute the typical feature ranges from the training split (after changing "
                         "features.py; the network is not retrained)")
    args = ap.parse_args()

    split = json.loads((args.model_dir / "split.json").read_text())
    root = config.PROJECT_ROOT

    def load(part: str) -> dict:
        return prepare([{"path": str(root / p), "label": config.CATEGORIES.index(Path(p).parent.name)}
                        for p in split[part]])

    if args.refresh_feature_reference:
        from image_analysis.features import feature_reference

        meta_path = args.model_dir / config.MODEL_META_FILE
        meta = json.loads(meta_path.read_text())
        train = load("train")
        meta["feature_reference"] = feature_reference(train["features"], train["labels"].tolist())
        meta_path.write_text(json.dumps(meta, indent=2))
        print("feature reference refreshed from", len(train["labels"]), "training images")

    predictor = Predictor(args.model_dir)
    test = load("test")
    logits = predictor.logits(test["crops"], tta=not args.no_tta)
    metrics = compute_metrics(softmax(logits / predictor.temperature), test["labels"], softmax(logits))
    history = json.loads((args.docs_dir / "ml_metrics.json").read_text()).get("history", []) \
        if (args.docs_dir / "ml_metrics.json").is_file() else []
    write_report(metrics, predictor.meta, history, args.docs_dir)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "ece_calibrated")}, indent=2))


if __name__ == "__main__":
    main()
