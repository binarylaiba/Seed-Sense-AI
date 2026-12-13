"""Copy a few test-set images to data/samples/ with the model's expected output.

Member 6 uses these as fixed inputs for tests and demos.

    python -m image_analysis.samples          # 2 random test images per class
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from image_analysis import config
from image_analysis.predict import analyze_image

SAMPLES_DIR = config.PROJECT_ROOT / "data" / "samples"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    split = json.loads((config.MODEL_DIR / "split.json").read_text())
    rng = random.Random(args.seed)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    expected = []
    for code in config.CATEGORIES:
        pool = sorted(p for p in split["test"] if Path(p).parent.name == code)
        for rel in rng.sample(pool, args.per_class):
            src = config.PROJECT_ROOT / rel
            dst = SAMPLES_DIR / src.name
            shutil.copy2(src, dst)
            r = analyze_image(dst)
            expected.append({
                "file": dst.name,
                "true_category": code,
                "expected_category": r["category"],
                "expected_confidence": r["confidence"],
                "expected_needs_review": r["needs_review"],
            })
            print(f"{dst.name}: true {code}, predicted {r['category']} ({r['confidence']:.2f})"
                  f"{', needs review' if r['needs_review'] else ''}")
    (SAMPLES_DIR / "expected.json").write_text(json.dumps(
        {"model_version": r["model_version"], "samples": expected}, indent=2))


if __name__ == "__main__":
    main()
