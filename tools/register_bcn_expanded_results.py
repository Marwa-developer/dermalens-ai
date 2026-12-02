#!/usr/bin/env python3
"""Register completed combined-source metrics and write their report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "expanded"
MODELS = ["resnet50_bcn20000", "efficientnet_b0_bcn20000"]
FIELDS = ["experiment", "family", "model", "strategy", "accuracy", "macro_f1",
          "balanced_accuracy", "weighted_f1", "training_seconds", "status",
          "validation_macro_f1"]
CLASS_LABELS = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
    "scc": "Squamous cell carcinoma",
}


def load_result(name: str) -> dict:
    path = RESULT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing completed run: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    results = {name: load_result(name) for name in MODELS}
    comparison_path = ROOT / "results" / "experiment_comparison.csv"
    existing = {}
    if comparison_path.exists():
        with comparison_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing[row["experiment"]] = row
    for name, item in results.items():
        test = item["test"]
        existing[name] = {
            "experiment": name,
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
        }
    with comparison_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in existing.values():
            writer.writerow({key: row.get(key, "") for key in FIELDS})

    report = [
        "# Expanded HAM10000 + BCN20000 model results",
        "",
        "This report summarizes held-out, lesion-grouped partitions drawn only from diagnosis-labeled HAM10000 and BCN20000 training records. BCN20000's official challenge test images are not scored because their diagnostic labels are not released.",
        "",
        "## Overall held-out results",
        "",
        "| Model | Best epoch | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 | Validation macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in results.items():
        test = item["test"]
        report.append(f"| {name} | {item['best_epoch']} | {test['accuracy']:.4f} | {test['balanced_accuracy']:.4f} | {test['macro_f1']:.4f} | {test['weighted_f1']:.4f} | {item['best_validation_macro_f1']:.4f} |")
    report.extend(["", "## Held-out results by source", "", "Scores are computed separately for each source within the combined lesion-grouped test split. Neither source-specific score is a fully independent external validation because that source also contributes training examples.", "", "| Model | Source | Test images | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---|---:|---:|---:|---:|"])
    for name, item in results.items():
        for source, metrics in item["test_by_source"].items():
            count = item["source_counts"]["test"].get(source, 0)
            report.append(f"| {name} | {source} | {count} | {metrics['accuracy']:.4f} | {metrics['balanced_accuracy']:.4f} | {metrics['macro_f1']:.4f} |")
    report.extend(["", "## Overall per-class test scores", "", "| Model | Code | Category | Precision | Recall | F1 | Support |", "|---|---|---|---:|---:|---:|---:|"])
    for name, item in results.items():
        for code, title in CLASS_LABELS.items():
            scores = item["test"]["per_class"][code]
            report.append(f"| {name} | {code.upper()} | {title} | {scores['precision']:.4f} | {scores['recall']:.4f} | {scores['f1-score']:.4f} | {int(scores['support'])} |")
    report.extend([
        "",
        "## Protocol and limits",
        "",
        "The combined source contains up to 10,015 HAM10000 images and 12,413 BCN20000 training images. BCN20000 `AK` was coarsely mapped into HAM10000's `akiec` label; BCN20000 adds SCC. The official BCN20000 6,533-image test set has no diagnosis labels and is not used for training or scoring.",
        "",
        "Exact SHA-256 duplicates are checked across image bytes, and all identical image bytes are reduced to a single row; label-conflicting duplicate records are excluded. This is not a perceptual near-duplicate detector. Lesion IDs are prefixed by source and each lesion group is kept wholly within one split. The test split is held out from training and validation but is not an independent clinical cohort.",
        "",
        "These are dermoscopic image classification results for eight represented categories, not a guarantee for arbitrary skin-lesion images, phone photographs, other modalities, or unseen populations. The models are not clinically validated or calibrated, and softmax scores are not medical probabilities. The OOD/unknown class in BCN20000's unreleased-label test data is not covered.",
        "",
        "HAM10000 is CC BY-NC 4.0 and BCN20000 is CC BY 4.0. Since the combined data includes HAM10000, retain its non-commercial restriction for the project and derived dataset uses; raw images are excluded from the distributable project archive.",
        "",
        "## Sources",
        "",
        "- [HAM10000 source and terms](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T).",
        "- [BCN20000 data paper](https://www.nature.com/articles/s41597-024-03387-w).",
        "- [BCN20000 official files and license](https://api.figshare.com/v2/articles/24140028).",
        "- [Dataset-overlap study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/).",
    ])
    report_path = RESULT_DIR / "training_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Updated {comparison_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
