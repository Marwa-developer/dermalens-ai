#!/usr/bin/env python3
"""Train eight-class ResNet50/EfficientNet-B0 models on HAM10000 + BCN20000.

All split boundaries are lesion-grouped, exact duplicate files across sources
are removed, model selection uses validation macro-F1, and final test metrics
are reported both overall and separately for HAM10000 and BCN20000.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
BCN_LABEL_MAP = {"AK": "akiec", "BCC": "bcc", "BKL": "bkl", "DF": "df",
                 "MEL": "mel", "NV": "nv", "SCC": "scc", "VASC": "vasc"}


class ManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            image = image.convert("RGB")
        return self.transform(image), int(row.label)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_manifest(ham_csv: Path, ham_images: Path, bcn_csv: Path, bcn_images: Path) -> pd.DataFrame:
    ham = pd.read_csv(ham_csv)
    ham["image_path"] = ham["image_id"].map(lambda name: str(ham_images / f"{name}.jpg"))
    ham["source"] = "HAM10000"
    ham["group_id"] = "HAM10000:" + ham["lesion_id"].astype(str)
    bcn = pd.read_csv(bcn_csv)
    bcn["image_path"] = bcn["bcn_filename"].map(lambda name: str(bcn_images / name))
    if not bcn["image_path"].map(lambda value: Path(value).is_file()).all():
        print("Resolving BCN20000 archive paths recursively...", flush=True)
        lookup = {path.name: str(path) for path in bcn_images.rglob("*.jpg")}
        bcn["image_path"] = bcn["bcn_filename"].map(lookup)
    bcn["source"] = "BCN20000"
    bcn["group_id"] = "BCN20000:" + bcn["lesion_id"].astype(str)
    bcn["dx"] = bcn["diagnosis"].map(BCN_LABEL_MAP)
    if bcn["dx"].isna().any():
        raise ValueError(f"Unmapped BCN20000 labels: {sorted(bcn.loc[bcn.dx.isna(), 'diagnosis'].unique())}")
    required = pd.concat([ham, bcn], ignore_index=True)
    missing = ~required["image_path"].map(lambda value: Path(str(value)).is_file())
    if missing.any():
        examples = required.loc[missing, "image_path"].head(5).tolist()
        raise FileNotFoundError(f"{int(missing.sum())} images are missing, examples: {examples}")
    required["dx"] = required["dx"].astype(str)
    required["label"] = required["dx"].map(CLASS_TO_INDEX).astype(int)
    required["stratum"] = required["source"] + "|" + required["dx"]
    return required.reset_index(drop=True)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def remove_exact_cross_source_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print(f"Hashing {len(frame):,} files for exact byte-level duplicates...", flush=True)
    frame = frame.copy()
    frame["sha256"] = [sha256(path) for path in frame["image_path"]]
    duplicate_rows = frame[frame.duplicated("sha256", keep=False)]
    duplicate_hashes = set(duplicate_rows["sha256"])
    cross_source_hashes = sum(group["source"].nunique() > 1
                              for _, group in duplicate_rows.groupby("sha256"))
    conflicts = 0
    drop_indexes = []
    for digest in duplicate_hashes:
        group = frame[frame.sha256 == digest]
        if group["dx"].nunique() > 1:
            conflicts += len(group)
            drop_indexes.extend(group.index.tolist())
        else:
            # Keep one canonical HAM10000 instance where available; otherwise keep the first row.
            keep = group.index[group.source == "HAM10000"]
            keep_index = int(keep[0] if len(keep) else group.index[0])
            drop_indexes.extend(index for index in group.index if index != keep_index)
    cleaned = frame.drop(index=drop_indexes).drop(columns="sha256").reset_index(drop=True)
    return cleaned, {"exact_duplicate_hashes": len(duplicate_hashes),
                     "cross_source_exact_duplicate_hashes": int(cross_source_hashes),
                     "rows_removed": len(drop_indexes), "label_conflict_rows_removed": conflicts,
                     "method": "exact SHA-256 byte identity only; not a perceptual near-duplicate detector"}


def make_splits(frame: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    def holdout(data: pd.DataFrame, folds: int, fold_seed: int):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=fold_seed)
        train_idx, holdout_idx = next(splitter.split(data, y=data.stratum, groups=data.group_id))
        return data.iloc[train_idx].copy(), data.iloc[holdout_idx].copy()
    train_validation, test = holdout(frame, 7, seed)
    train, validation = holdout(train_validation, 6, seed + 1)
    splits = {"train": train.reset_index(drop=True),
              "validation": validation.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    seen = {}
    for split, part in splits.items():
        for group in part.group_id.astype(str):
            if group in seen and seen[group] != split:
                raise AssertionError(f"Lesion group leakage: {group} is in {seen[group]} and {split}")
            seen.setdefault(group, split)
    return splits


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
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


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[dict, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    all_true, all_pred = [], []
    loss_total = 0.0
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
            loss_total += float(loss.detach()) * labels.size(0)
            all_true.extend(labels.detach().cpu().tolist())
            all_pred.extend(logits.detach().argmax(1).cpu().tolist())
    result = metrics(all_true, all_pred)
    result["loss"] = loss_total / max(1, len(loader.dataset))
    return result, all_true, all_pred


def train_one(architecture: str, splits: dict[str, pd.DataFrame], output_dir: Path,
              epochs: int, patience: int, batch_size: int, workers: int,
              image_size: int, seed: int) -> dict:
    from src.models.model_factory import create_model
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    datasets = {"train": ManifestDataset(splits["train"], train_transform),
                "validation": ManifestDataset(splits["validation"], eval_transform),
                "test": ManifestDataset(splits["test"], eval_transform)}
    loaders = {name: DataLoader(dataset, batch_size=batch_size, shuffle=name == "train",
                                num_workers=workers, pin_memory=device.type == "cuda")
               for name, dataset in datasets.items()}
    model = create_model(architecture, num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    counts = splits["train"].label.value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0).to_numpy()
    weights = np.sqrt(counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1)))
    weights = np.clip(weights, 0.25, 4.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                    label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{architecture}_bcn20000"
    best_path = output_dir / f"{stem}_best.pt"
    history = []
    best_score, best_epoch, stale = -1.0, 0, 0
    start = time.perf_counter()
    print(f"\n[{stem}] device={device}, rows=" + repr({k: len(v) for k, v in splits.items()}), flush=True)
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        validation_metrics, _, _ = run_epoch(model, loaders["validation"], criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics,
                        "learning_rate": float(optimizer.param_groups[0]["lr"])})
        elapsed = time.perf_counter() - epoch_start
        score = validation_metrics["macro_f1"]
        print(f"[{stem}] epoch {epoch}/{epochs} train_loss={train_metrics['loss']:.4f} "
              f"val_acc={validation_metrics['accuracy']:.4f} val_macro_f1={score:.4f} "
              f"val_bal_acc={validation_metrics['balanced_accuracy']:.4f} epoch_s={elapsed:.1f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation": validation_metrics,
                        "metadata": {"model": stem, "architecture": architecture,
                                     "classes": CLASS_NAMES, "image_size": image_size,
                                     "pretrained": True, "seed": seed}}, best_path)
        else:
            stale += 1
            if stale >= patience:
                print(f"[{stem}] early stop; best epoch={best_epoch}", flush=True)
                break
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, y_true, y_pred = run_epoch(model, loaders["test"], criterion, device)
    by_source = {}
    test_frame = splits["test"].reset_index(drop=True)
    for source in sorted(test_frame.source.unique()):
        indexes = np.flatnonzero(test_frame.source.to_numpy() == source)
        source_loader = DataLoader(ManifestDataset(test_frame.iloc[indexes], eval_transform),
                                   batch_size=batch_size, shuffle=False, num_workers=workers)
        source_metric, _, _ = run_epoch(model, source_loader, criterion, device)
        by_source[source] = {key: value for key, value in source_metric.items() if key != "loss"}
    fp16_path = output_dir / f"{stem}.pt"
    torch.save({key: value.detach().cpu().half() for key, value in model.state_dict().items()}, fp16_path)
    summary = {
        "model": stem, "architecture": architecture, "classes": CLASS_NAMES,
        "image_size": image_size, "seed": seed,
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "class_counts_train": {CLASS_NAMES[i]: int(counts[i]) for i in range(len(CLASS_NAMES))},
        "source_counts": {name: part.source.value_counts().to_dict() for name, part in splits.items()},
        "selection_metric": "validation macro-F1", "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score, "test": test_metrics,
        "test_by_source": by_source,
        "training_seconds": time.perf_counter() - start,
        "device": str(device), "history": history, "checkpoint": fp16_path.name,
        "weights_precision": "float16 storage; loader casts to model dtype",
        "scope": "Eight dermoscopic diagnostic categories represented in labeled HAM10000 and BCN20000 data; not arbitrary clinical/phone photographs.",
    }
    (output_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    best_path.unlink(missing_ok=True)
    print(f"[{stem}] DONE test_acc={test_metrics['accuracy']:.4f} "
          f"test_macro_f1={test_metrics['macro_f1']:.4f} best_epoch={best_epoch} "
          f"elapsed_s={summary['training_seconds']:.1f} artifact={fp16_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ham-metadata", default="data/raw/HAM10000_metadata.csv")
    parser.add_argument("--ham-image-dir", default="data/raw/images")
    parser.add_argument("--bcn-metadata", default="data/raw/bcn20000/bcn_20k_train.csv")
    parser.add_argument("--bcn-image-dir", default="data/raw/bcn20000/images")
    parser.add_argument("--output-dir", default="results/expanded")
    parser.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"],
                        choices=["resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-splits", action="store_true", help="Reuse the existing checked combined manifests")
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(6, torch.get_num_threads())))
    torch.set_num_interop_threads(2)
    manifest = load_manifest(Path(args.ham_metadata), Path(args.ham_image_dir),
                             Path(args.bcn_metadata), Path(args.bcn_image_dir))
    manifest, duplicate_report = remove_exact_cross_source_duplicates(manifest)
    split_dir = ROOT / "data" / "splits" / "ham_bcn_grouped"
    split_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_splits and all((split_dir / f"{name}.csv").exists() for name in ["train", "validation", "test"]):
        splits = {name: pd.read_csv(split_dir / f"{name}.csv") for name in ["train", "validation", "test"]}
        current_paths = {}
        for row in manifest.itertuples(index=False):
            image_key = str(row.image_id) if row.source == "HAM10000" else str(row.bcn_filename)
            current_paths[(row.source, image_key)] = row.image_path
        for part in splits.values():
            def current_path(row):
                image_key = str(row.image_id) if row.source == "HAM10000" else str(row.bcn_filename)
                return current_paths[(row.source, image_key)]
            part["image_path"] = part.apply(current_path, axis=1)
        seen = set()
        for name, part in splits.items():
            current = set(part.group_id.astype(str))
            if seen & current:
                raise AssertionError(f"Lesion group leakage found in cached {name} split")
            seen |= current
    else:
        splits = make_splits(manifest, args.seed)
        for name, part in splits.items():
            part.to_csv(split_dir / f"{name}.csv", index=False)
    split_report = {
        "seed": args.seed, "group_column": "group_id",
        "group_prefixes": "source-prefixed lesion IDs; lesion IDs remain within one split",
        "duplicate_check": duplicate_report,
        "sizes": {name: len(part) for name, part in splits.items()},
        "sources": {name: part.source.value_counts().to_dict() for name, part in splits.items()},
        "class_counts": {name: part.dx.value_counts().to_dict() for name, part in splits.items()},
        "group_overlap": {"train_validation": 0, "train_test": 0, "validation_test": 0},
        "limits": "Exact SHA-256 duplicates removed; perceptual near-duplicates not exhaustively screened. BCN20000 official test labels are unavailable.",
    }
    (split_dir / "split_report.json").write_text(json.dumps(split_report, indent=2) + "\n", encoding="utf-8")
    print("Combined lesion-grouped splits:", json.dumps(split_report, indent=2), flush=True)
    results = {}
    for architecture in args.models:
        results[f"{architecture}_bcn20000"] = train_one(
            architecture, splits, ROOT / args.output_dir, args.epochs, args.patience,
            args.batch_size, args.workers, args.image_size, args.seed)
    out = ROOT / args.output_dir
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
