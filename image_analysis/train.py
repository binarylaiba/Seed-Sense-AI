"""Fine-tune an ImageNet-pretrained CNN on the canola X-ray dataset.

    python -m image_analysis.train                 # efficientnet_b0, 60 epochs, GPU if available
    python -m image_analysis.train --arch resnet50 # another backbone

Writes models/seed_classifier.pt (+ .json settings, split.json) and the
metrics report in docs/.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from image_analysis import config
from image_analysis.data import CropDataset, prepare, remove_duplicates, scan_dataset, split_items, train_augment
from image_analysis.evaluate import compute_metrics, write_report
from image_analysis.features import feature_reference
from image_analysis.model import ARCHS, build_model, predict_logits, save_weights, to_input
from image_analysis.predict import Predictor, softmax

WEIGHTS_FILE = "seed_classifier.pt"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling: one number that makes confidences match accuracy."""
    log_t = torch.zeros(1, requires_grad=True)
    z, y = torch.as_tensor(logits, dtype=torch.float32), torch.as_tensor(labels)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def relative(p: str) -> str:
    try:
        return str(Path(p).resolve().relative_to(config.PROJECT_ROOT))
    except ValueError:
        return p


def add_training_args(ap: argparse.ArgumentParser) -> None:
    """Options shared by train.py and cross_validate.py."""
    ap.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_network(arch: str, train: dict, val: dict, args, device: torch.device, verbose: bool = True) -> dict:
    """Fine-tune one network; keeps the epoch with the best validation macro-F1."""
    loader = DataLoader(CropDataset(train["crops"], train["labels"], train_augment()),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    model = build_model(arch, pretrained=True).to(device)
    counts = np.bincount(train["labels"], minlength=4)
    class_weights = torch.tensor(len(train["labels"]) / (4 * counts), dtype=torch.float32)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, pct_start=0.1,
                                                    total_steps=args.epochs * len(loader))
    use_amp = device.type == "cuda"

    history, best_f1, best_state, best_epoch, stale = [], -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep, total, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = to_input(x.to(device, non_blocking=True), device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(y)
            n += len(y)
        val_logits = predict_logits(model, val["crops"], device)
        val_loss = float(F.cross_entropy(torch.as_tensor(val_logits), torch.as_tensor(val["labels"])))
        val_f1 = float(f1_score(val["labels"], val_logits.argmax(1), average="macro"))
        val_acc = float((val_logits.argmax(1) == val["labels"]).mean())
        history.append({"epoch": epoch, "train_loss": round(total / n, 4), "val_loss": round(val_loss, 4),
                        "val_macro_f1": round(val_f1, 4), "val_accuracy": round(val_acc, 4)})
        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if verbose:
            log(f"epoch {epoch:2d}  train loss {total / n:.4f}  val loss {val_loss:.4f}  val acc {val_acc:.3f}  "
                f"val macro-F1 {val_f1:.3f}{'  *' if improved else ''}  ({time.time() - t_ep:.0f}s)")
        if stale >= args.patience:
            if verbose:
                log(f"no improvement for {args.patience} epochs; stopping")
            break

    model.load_state_dict(best_state)
    return {"model": model.eval(), "history": history, "best_epoch": best_epoch, "best_f1": best_f1,
            "class_weights": class_weights}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    ap.add_argument("--docs-dir", type=Path, default=config.DOCS_DIR)
    ap.add_argument("--arch", default="efficientnet_b0", choices=sorted(ARCHS),
                    help="efficientnet_b0 scored best in 5-fold cross-validation")
    ap.add_argument("--test", type=float, default=0.15)
    add_training_args(ap)
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = pick_device(args.device)
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                               f" ({torch.get_num_threads()} CPU threads)"))

    # ---- data
    items = scan_dataset(args.data_dir)
    items, dup_report = remove_duplicates(items)
    log(f"images: {dup_report['images_found']} found, {dup_report['images_kept']} kept "
        f"({dup_report['duplicates_dropped']} duplicates, {dup_report['conflicting_images_dropped']} conflicting)")
    split = split_items(items, args.val, args.test, args.seed)
    data = {name: prepare(part) for name, part in split.items()}
    for name, d in data.items():
        counts = np.bincount(d["labels"], minlength=4).tolist()
        log(f"{name}: {len(d['labels'])} images {dict(zip(config.CATEGORIES, counts))}; "
            f"preprocessing warnings: {d['warnings'] or 'none'}")

    train, val, test = data["train"], data["val"], data["test"]
    result = train_network(args.arch, train, val, args, device)
    model, history = result["model"], result["history"]
    best_epoch, best_f1, class_weights = result["best_epoch"], result["best_f1"], result["class_weights"]

    args.model_dir.mkdir(parents=True, exist_ok=True)
    save_weights(model, args.model_dir / WEIGHTS_FILE)

    # ---- settings saved next to the weights
    created = datetime.now(timezone.utc)
    meta = {
        "model_version": f"{args.arch}-ft-{created:%Y%m%d}",
        "arch": args.arch,
        "weights_file": WEIGHTS_FILE,
        "created_at": created.isoformat(timespec="seconds"),
        "categories": list(config.CATEGORIES),
        "category_names": config.CATEGORY_NAMES,
        "expected_size": config.EXPECTED_SIZE,
        "crop_size": config.CROP_SIZE,
        "input_size": config.INPUT_SIZE,
        "tta": "8 views (4 rotations x horizontal flip), logits averaged",
        "temperature": 1.0,
        "review_confidence_threshold": config.REVIEW_CONFIDENCE_THRESHOLD,
        "review_margin_threshold": config.REVIEW_MARGIN_THRESHOLD,
        "dataset": {
            "source": "https://github.com/divyanthlg/canola_radiography_dataset",
            "duplicates": dup_report,
            "split": {name: dict(zip(config.CATEGORIES, np.bincount(d["labels"], minlength=4).tolist()))
                      for name, d in data.items()},
            "split_seed": args.seed,
            "preprocessing_warnings": {name: d["warnings"] for name, d in data.items()},
        },
        "training": {
            "epochs_run": len(history), "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
            "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
            "class_weights": dict(zip(config.CATEGORIES, [round(float(w), 3) for w in class_weights])),
            "device": str(device), "torch": torch.__version__,
        },
        "feature_reference": feature_reference(train["features"], train["labels"].tolist()),
    }
    meta_path = args.model_dir / config.MODEL_META_FILE
    meta_path.write_text(json.dumps(meta, indent=2))

    # ---- calibrate and test exactly what was saved (float16 weights, TTA)
    predictor = Predictor(args.model_dir, device=str(device))
    val_tta = predictor.logits(val["crops"], tta=True)
    meta["temperature"] = round(fit_temperature(val_tta, val["labels"]), 4)
    predictor.temperature = meta["temperature"]
    log(f"temperature: {meta['temperature']}")

    test_logits = predictor.logits(test["crops"], tta=True)
    metrics = compute_metrics(softmax(test_logits / predictor.temperature), test["labels"], softmax(test_logits))
    meta["test_metrics"] = {k: metrics[k] for k in
                            ("n_test", "accuracy", "macro_f1", "quadratic_kappa", "within_one_class",
                             "ece_uncalibrated", "ece_calibrated")}
    meta["training"]["minutes"] = round((time.time() - t0) / 60, 1)
    meta_path.write_text(json.dumps(meta, indent=2))
    (args.model_dir / "split.json").write_text(json.dumps(
        {name: [relative(p) for p in d["paths"]] for name, d in data.items()}, indent=1))
    write_report(metrics, meta, history, args.docs_dir)

    log(f"test: accuracy {metrics['accuracy']:.3f}  macro-F1 {metrics['macro_f1']:.3f}  "
        f"kappa {metrics['quadratic_kappa']:.3f}  ECE {metrics.get('ece_uncalibrated'):.3f} -> "
        f"{metrics['ece_calibrated']:.3f}")
    log(f"saved {args.model_dir / WEIGHTS_FILE} "
        f"({os.path.getsize(args.model_dir / WEIGHTS_FILE) / 1e6:.1f} MB); report in {args.docs_dir}")


if __name__ == "__main__":
    main()
