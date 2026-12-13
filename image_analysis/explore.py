"""What distinguishes ND, LD, MD and HD seeds? Measured features per class.

    python -m image_analysis.explore

Uses every image (after removing duplicates); descriptive only, no model.
Writes docs/class_features.json and docs/figures/class_features.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from image_analysis import config  # noqa: E402
from image_analysis.data import prepare, remove_duplicates, scan_dataset  # noqa: E402
from image_analysis.evaluate import AXIS, BLUE, GRID, INK, INK_2  # noqa: E402

# Features shown, with plain-language names.
SHOWN = {
    "edge_density": "Internal edges (cracks, wrinkles)",
    "dark_fraction": "Share of dark, low-density area",
    "mean_intensity": "Mean brightness (density)",
    "intensity_std": "Uneven density inside",
    "area_px": "Seed area (pixels)",
    "circularity": "Roundness (1 = circle)",
}


def summarize(features: list[dict], labels: np.ndarray) -> dict:
    out = {}
    for name in SHOWN:
        values = np.array([f[name] for f in features])
        rho, p = spearmanr(labels, values)
        out[name] = {
            "spearman_rho_with_damage_level": round(float(rho), 3),
            "p_value": float(f"{p:.3g}"),
            "per_class": {
                code: {q: round(float(np.percentile(values[labels == i], pct)), 4)
                       for q, pct in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90))}
                for i, code in enumerate(config.CATEGORIES)
            },
        }
    return out


def plot(summary: dict, path: Path, n_images: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), dpi=150)
    x = np.arange(4)
    for ax, (name, title) in zip(axes.ravel(), SHOWN.items()):
        s = summary[name]
        pc = [s["per_class"][c] for c in config.CATEGORIES]
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.vlines(x, [q["p10"] for q in pc], [q["p90"] for q in pc], color=BLUE, linewidth=1, alpha=0.45)
        ax.vlines(x, [q["p25"] for q in pc], [q["p75"] for q in pc], color=BLUE, linewidth=4)
        ax.plot(x, [q["median"] for q in pc], color=BLUE, linewidth=1, alpha=0.6)
        ax.plot(x, [q["median"] for q in pc], "o", color=BLUE, markersize=8, markeredgecolor="white",
                markeredgewidth=2)
        ax.set_xticks(x, list(config.CATEGORIES))
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        rising = s["spearman_rho_with_damage_level"] > 0  # label goes in the empty bottom corner
        ax.text(0.98 if rising else 0.02, 0.04, f"ρ = {s['spearman_rho_with_damage_level']:+.2f}",
                transform=ax.transAxes, ha="right" if rising else "left", fontsize=8, color=INK_2)
    fig.suptitle(f"Seed measurements by damage class ({n_images} images): dot = median, thick bar = middle 50%, "
                 "thin line = middle 80%; ρ = rank correlation with damage level", color=INK_2, fontsize=8,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR)
    ap.add_argument("--docs-dir", type=Path, default=config.DOCS_DIR)
    args = ap.parse_args()

    items, dup = remove_duplicates(scan_dataset(args.data_dir))
    data = prepare(items)
    keep = [i for i, f in enumerate(data["features"]) if f]
    features = [data["features"][i] for i in keep]
    labels = data["labels"][keep]
    summary = summarize(features, labels)

    (args.docs_dir / "figures").mkdir(parents=True, exist_ok=True)
    (args.docs_dir / "class_features.json").write_text(json.dumps(
        {"images": len(labels), "duplicates_removed": dup["duplicates_dropped"],
         "class_counts": dict(zip(config.CATEGORIES, np.bincount(labels, minlength=4).tolist())),
         "features": summary}, indent=2))
    plot(summary, args.docs_dir / "figures" / "class_features.png", len(labels))
    for name, s in summary.items():
        meds = "  ".join(f"{c} {s['per_class'][c]['median']:g}" for c in config.CATEGORIES)
        print(f"{name:15s} rho {s['spearman_rho_with_damage_level']:+.2f}   medians: {meds}")


if __name__ == "__main__":
    main()
