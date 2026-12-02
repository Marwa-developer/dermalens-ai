#!/usr/bin/env python3
"""Register completed comparative runs in the website's measured artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ["resnet50", "efficientnet_b0"]
FIELDS = ["experiment", "family", "model", "strategy", "accuracy", "macro_f1",
          "balanced_accuracy", "weighted_f1", "training_seconds", "status",
          "validation_macro_f1"]


def load_result(name: str) -> dict:
    path = RESULTS / "comparative" / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing completed run: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    rows = []
    for name in MODELS:
        item = load_result(name)
        test = item["test"]
        rows.append({
            "experiment": f"{name}_centralized",
            "family": "centralized",
            "model": name,
            "strategy": "centralized",
            "accuracy": test["accuracy"],
            "macro_f1": test["macro_f1"],
            "balanced_accuracy": test["balanced_accuracy"],
            "weighted_f1": test["weighted_f1"],
            "training_seconds": item["training_seconds"],
            "status": "valid",
            "validation_macro_f1": item["best_validation_macro_f1"],
        })
    comparison_path = RESULTS / "experiment_comparison.csv"
    existing = {}
    if comparison_path.exists():
        with comparison_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing[row["experiment"]] = row
    for row in rows:
        existing[row["experiment"]] = {key: str(value) for key, value in row.items()}
    with comparison_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in existing.values():
            writer.writerow({key: row.get(key, "") for key in FIELDS})

    report = [
        "# Comparative model training results",
        "",
        "All metrics below are from held-out lesion-grouped HAM10000 test data. Checkpoints were selected by validation macro-F1; the test set was evaluated after selection.",
        "",
        "| Model | Best epoch | Test accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 | Best validation macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        item = load_result(name)
        test = item["test"]
        report.append(
            f"| {item['model']} | {item['best_epoch']} | {test['accuracy']:.4f} | "
            f"{test['balanced_accuracy']:.4f} | {test['macro_f1']:.4f} | "
            f"{test['weighted_f1']:.4f} | {item['best_validation_macro_f1']:.4f} |"
        )
    report.extend(["", "## Per-class test scores", "", "| Model | Class | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"])
    labels = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    for name in MODELS:
        item = load_result(name)
        for label in labels:
            scores = item["test"]["per_class"][label]
            report.append(f"| {name} | {label} | {scores['precision']:.4f} | {scores['recall']:.4f} | {scores['f1-score']:.4f} | {int(scores['support'])} |")
    report.extend([
        "",
        "## Protocol and limits",
        "",
        "The source set contains 10,015 dermatoscopic images with the original seven HAM10000 labels. Splits were grouped by `lesion_id` (7,152 train, 1,432 validation, 1,431 test); no lesion groups cross partitions. Training used ImageNet-pretrained weights, 224 × 224 RGB inputs, ImageNet normalization, training-only augmentation, class-weighted cross-entropy, and validation-macro-F1 early stopping. See `split_report.json` for class supports and leakage checks.",
        "",
        "HAM10000 is a non-commercial research dataset. This seven-class taxonomy does not cover all skin lesions, and the models are not clinically validated. Scores do not establish diagnosis, rule out disease, or guarantee performance on other cameras, populations, or settings. Rare-class estimates have limited test support.",
        "",
        "## Sources",
        "",
        "- [HAM10000 at Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T), CC BY-NC 4.0.",
        "- [HAM10000 dataset paper](https://www.nature.com/articles/sdata2018161).",
        "- [ISIC Archive](https://www.isic-archive.com/).",
    ])
    report_path = RESULTS / "comparative" / "training_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Updated {comparison_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
