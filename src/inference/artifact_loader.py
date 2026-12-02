from __future__ import annotations

import json
from pathlib import Path


def available_checkpoints(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in {".pt", ".pth", ".ckpt"} and p.is_file())


def load_json(path: str | Path) -> dict:
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value
