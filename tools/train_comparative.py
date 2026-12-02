#!/usr/bin/env python3
"""Train comparative seven-class HAM10000 image classifiers.

Splits are grouped by lesion_id. Validation macro-F1 selects checkpoints and
controls early stopping; the test partition is evaluated exactly once after
training. This is a research benchmark, not a diagnostic model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import CLASS_NAMES, HAM10000Dataset
from src.data.splits import create_splits, validate_no_group_leakage, save_splits
from src.models.model_factory import create_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    names = [str(i) for i in range(len(CLASS_NAMES))]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
                                             target_names=CLASS_NAMES, output_dict=True,
                                             zero_division=0),
    }


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    all_true, all_pred = [], []
    total_loss = 0.0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += float(loss.detach()) * labels.size(0)
            all_true.extend(labels.detach().cpu().tolist())
            all_pred.extend(logits.detach().argmax(1).cpu().tolist())
    result = metrics(all_true, all_pred)
    result["loss"] = total_loss / max(1, len(loader.dataset))
    return result


def train_one(model_name: str, splits: dict[str, pd.DataFrame], output_dir: Path,
              epochs: int, patience: int, batch_size: int, workers: int,
              image_size: int, seed: int) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    datasets = {
        "train": HAM10000Dataset(splits["train"], train_transform),
        "validation": HAM10000Dataset(splits["validation"], eval_transform),
        "test": HAM10000Dataset(splits["test"], eval_transform),
    }
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                             num_workers=workers, pin_memory=device.type == "cuda"),
        "validation": DataLoader(datasets["validation"], batch_size=batch_size, shuffle=False,
                                 num_workers=workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda"),
    }
    model = create_model(model_name, num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    counts = splits["train"]["label"].value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0).to_numpy()
    class_weights = np.sqrt(counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1)))
    class_weights = np.clip(class_weights, 0.25, 4.0)
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
                                    label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_name}_best.pt"
    history = []
    best_score, best_epoch, stale = -1.0, 0, 0
    start = time.perf_counter()
    print(f"\n[{model_name}] device={device} train={len(datasets['train'])} "
          f"validation={len(datasets['validation'])} test={len(datasets['test'])}", flush=True)
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_metrics = run_epoch(model, loaders["validation"], criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "train": train_metrics, "validation": val_metrics,
               "learning_rate": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        score = val_metrics["macro_f1"]
        elapsed = time.perf_counter() - epoch_start
        print(f"[{model_name}] epoch {epoch}/{epochs} train_loss={train_metrics['loss']:.4f} "
              f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={score:.4f} "
              f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} epoch_s={elapsed:.1f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            # Keep best checkpoint in FP32 while training; compress on final export.
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation": val_metrics,
                        "metadata": {"model": model_name, "classes": CLASS_NAMES,
                                     "image_size": image_size, "pretrained": True,
                                     "seed": seed}}, checkpoint_path)
        else:
            stale += 1
            if stale >= patience:
                print(f"[{model_name}] early stop at epoch {epoch}; best epoch={best_epoch}", flush=True)
                break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Test set remains untouched until final model selection is complete.
    test_metrics = run_epoch(model, loaders["test"], criterion, device)
    elapsed_total = time.perf_counter() - start
    # Save the production artifact in FP16 to limit deployment footprint.
    fp16_path = output_dir / f"{model_name}.pt"
    torch.save({key: value.detach().cpu().half() for key, value in model.state_dict().items()}, fp16_path)
    summary = {
        "model": model_name,
        "classes": CLASS_NAMES,
        "image_size": image_size,
        "seed": seed,
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "class_counts_train": {CLASS_NAMES[i]: int(counts[i]) for i in range(len(CLASS_NAMES))},
        "selection_metric": "validation macro-F1",
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "test": test_metrics,
        "training_seconds": elapsed_total,
        "device": str(device),
        "history": history,
        "checkpoint": fp16_path.name,
        "weights_precision": "float16 storage; loader casts to model dtype",
    }
    (output_dir / f"{model_name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    checkpoint_path.unlink(missing_ok=True)
    print(f"[{model_name}] DONE test_acc={test_metrics['accuracy']:.4f} "
          f"test_macro_f1={test_metrics['macro_f1']:.4f} best_epoch={best_epoch} "
          f"elapsed_s={elapsed_total:.1f} artifact={fp16_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/raw/HAM10000_metadata.csv")
    parser.add_argument("--image-dir", default="data/raw/images")
    parser.add_argument("--output-dir", default="results/comparative")
    parser.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"],
                        choices=["resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(6, torch.get_num_threads())))
    torch.set_num_interop_threads(2)
    metadata_path = Path(args.metadata)
    frame = pd.read_csv(metadata_path)
    image_dir = Path(args.image_dir)
    frame["image_path"] = frame["image_id"].map(lambda image_id: str(image_dir / f"{image_id}.jpg"))
    if not frame["image_path"].map(lambda p: Path(p).is_file()).all():
        missing = int((~frame["image_path"].map(lambda p: Path(p).is_file())).sum())
        raise FileNotFoundError(f"There are {missing} missing images. Run tools/download_ham10000.py first.")
    frame = frame[frame["dx"].isin(CLASS_NAMES)].copy()
    frame["label"] = frame["dx"].map({name: index for index, name in enumerate(CLASS_NAMES)}).astype(int)
    split_dir = Path("data/splits/ham10000_grouped")
    split_files = {name: split_dir / f"{name}.csv" for name in ["train", "validation", "test"]}
    if all(path.is_file() for path in split_files.values()):
        splits = {name: pd.read_csv(path) for name, path in split_files.items()}
        for name, part in splits.items():
            part["image_path"] = part["image_id"].map(lambda image_id: str(image_dir / f"{image_id}.jpg"))
            if "label" not in part:
                part["label"] = part["dx"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(int)
    else:
        splits = create_splits(frame, test_size=0.15, validation_size=0.15, seed=args.seed)
        validate_no_group_leakage(splits, "lesion_id")
        split_dir.mkdir(parents=True, exist_ok=True)
        save_splits(splits, split_dir)
        for name, part in splits.items():
            part["label"] = part["dx"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(int)
            part.to_csv(split_files[name], index=False)
        # Read the newly saved files back to retain numeric labels and fixed paths.
        splits = {name: pd.read_csv(path) for name, path in split_files.items()}
        for name, part in splits.items():
            part["label"] = part["dx"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(int)
            splits[name] = part
    validate_no_group_leakage(splits, "lesion_id")
    print("HAM10000 split sizes:", {k: len(v) for k, v in splits.items()}, flush=True)
    results = {}
    for model_name in args.models:
        results[model_name] = train_one(model_name, splits, Path(args.output_dir), args.epochs,
                                        args.patience, args.batch_size, args.workers,
                                        args.image_size, args.seed)
    Path(args.output_dir, "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
