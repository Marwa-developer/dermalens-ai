from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def classification_metrics(y_true, y_pred, labels: list[str] | None = None) -> dict:
    target_names = labels if labels is not None else sorted(set(map(str, y_true)) | set(map(str, y_pred)))
    label_values = labels if labels is not None else None
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=label_values)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=label_values)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=label_values)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=label_values)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_values).tolist(),
    }
    report = classification_report(y_true, y_pred, labels=label_values, target_names=target_names, output_dict=True, zero_division=0)
    result["per_class"] = {name: {metric: float(value) for metric, value in values.items() if isinstance(value, (int, float))} for name, values in report.items() if name in target_names}
    return result


def measure_inference_time_seconds(values: list[float]) -> dict:
    if not values:
        raise ValueError("At least one timing measurement is required")
    arr = np.asarray(values, dtype=float)
    return {"mean_seconds": float(arr.mean()), "median_seconds": float(np.median(arr)), "p95_seconds": float(np.percentile(arr, 95))}
