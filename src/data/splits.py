from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split


def _grouped_holdout(frame: pd.DataFrame, holdout_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < holdout_size < 1:
        raise ValueError("holdout_size must be between 0 and 1")
    groups = frame["lesion_id"].astype(str)
    try:
        n_splits = max(2, round(1 / holdout_size))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, holdout_idx = next(splitter.split(frame, frame["dx"], groups))
    except (ValueError, StopIteration):
        splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
        train_idx, holdout_idx = next(splitter.split(frame, frame["dx"], groups))
    return frame.iloc[train_idx].copy(), frame.iloc[holdout_idx].copy()


def create_splits(frame: pd.DataFrame, test_size: float = 0.15, validation_size: float = 0.15, seed: int = 42) -> dict[str, pd.DataFrame]:
    if frame.empty:
        raise ValueError("Cannot split an empty dataframe")
    if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than 1")
    frame = frame.loc[frame["image_path"].notna()].copy()
    if frame.empty:
        raise ValueError("No rows have valid image paths")
    frame = frame.reset_index(drop=True)
    if "lesion_id" in frame.columns and frame["lesion_id"].notna().all():
        train_valid, test = _grouped_holdout(frame, test_size, seed)
        relative_validation = validation_size / (1 - test_size)
        train, validation = _grouped_holdout(train_valid, relative_validation, seed + 1)
    else:
        train_valid, test = train_test_split(frame, test_size=test_size, stratify=frame["dx"], random_state=seed)
        relative_validation = validation_size / (1 - test_size)
        train, validation = train_test_split(train_valid, test_size=relative_validation, stratify=train_valid["dx"], random_state=seed + 1)
    return {k: v.reset_index(drop=True) for k, v in {"train": train, "validation": validation, "test": test}.items()}


def validate_no_group_leakage(splits: dict[str, pd.DataFrame], group_column: str = "lesion_id") -> None:
    if group_column not in next(iter(splits.values())).columns:
        return
    seen: dict[str, str] = {}
    for split_name, frame in splits.items():
        for group in frame[group_column].dropna().astype(str):
            previous = seen.setdefault(group, split_name)
            if previous != split_name:
                raise AssertionError(f"Group {group} occurs in both {previous} and {split_name}")


def save_splits(splits: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(output / f"{name}.csv", index=False)
