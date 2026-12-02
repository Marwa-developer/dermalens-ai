from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from src.evaluation.metrics import classification_metrics


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    metrics = classification_metrics(y_true, y_pred, labels=list(range(model.fc.out_features if hasattr(model, 'fc') else logits.shape[1])))
    metrics["loss"] = total_loss / max(1, len(loader.dataset))
    return metrics


def evaluate(model, loader, criterion, device, num_classes: int = 7):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            total_loss += criterion(logits, targets).item() * inputs.size(0)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
    metrics = classification_metrics(y_true, y_pred, labels=list(range(num_classes)))
    metrics["loss"] = total_loss / max(1, len(loader.dataset))
    return metrics


def fit(model, train_loader, validation_loader, optimizer, criterion, device, epochs: int, checkpoint_path: str | Path, metadata: dict | None = None):
    history = []
    best_score = float("-inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        validation_metrics = evaluate(model, validation_loader, criterion, device)
        row = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        history.append(row)
        score = validation_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch, "validation": validation_metrics, "metadata": metadata or {}}
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, checkpoint_path)
    elapsed = time.perf_counter() - start
    result = {"history": history, "best_validation_macro_f1": best_score, "training_seconds": elapsed, "metadata": metadata or {}}
    return result


def save_history(result: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
