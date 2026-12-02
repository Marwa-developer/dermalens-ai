from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DatasetInspection:
    metadata_path: str
    image_root: str
    rows: int
    matched_images: int
    missing_images: int
    missing_metadata_values: dict[str, int]
    class_counts: dict[str, int]
    duplicate_image_ids: int
    duplicate_lesion_ids: int
    has_lesion_id: bool

    def as_dict(self) -> dict:
        return {
            "metadata_path": self.metadata_path,
            "image_root": self.image_root,
            "rows": self.rows,
            "matched_images": self.matched_images,
            "missing_images": self.missing_images,
            "missing_metadata_values": self.missing_metadata_values,
            "class_counts": self.class_counts,
            "duplicate_image_ids": self.duplicate_image_ids,
            "duplicate_lesion_ids": self.duplicate_lesion_ids,
            "has_lesion_id": self.has_lesion_id,
        }


def find_metadata_file(data_root: str | Path) -> Path:
    root = Path(data_root)
    candidates = sorted(root.rglob("*.csv"))
    preferred = [p for p in candidates if "metadata" in p.name.lower()]
    if preferred:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not uniquely identify metadata CSV under {root}. "
        f"Found: {[str(p) for p in candidates]}"
    )


def discover_images(data_root: str | Path) -> dict[str, Path]:
    root = Path(data_root)
    images = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_id = path.stem
            if image_id in images:
                raise ValueError(f"Duplicate image stem detected: {image_id}")
            images[image_id] = path
    return images


def load_metadata(metadata_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(metadata_path)
    required = {"image_id", "dx"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    frame = frame.copy()
    frame["image_id"] = frame["image_id"].astype(str)
    frame["dx"] = frame["dx"].astype(str)
    return frame


def attach_image_paths(frame: pd.DataFrame, images: dict[str, Path]) -> pd.DataFrame:
    result = frame.copy()
    result["image_path"] = result["image_id"].map(lambda x: str(images[x]) if x in images else None)
    return result


def inspect_dataset(data_root: str | Path) -> tuple[pd.DataFrame, DatasetInspection]:
    metadata_path = find_metadata_file(data_root)
    frame = load_metadata(metadata_path)
    images = discover_images(data_root)
    matched = attach_image_paths(frame, images)
    missing_values = {k: int(v) for k, v in matched.isna().sum().items() if int(v) > 0}
    lesion_column = "lesion_id" if "lesion_id" in matched.columns else None
    report = DatasetInspection(
        metadata_path=str(metadata_path),
        image_root=str(Path(data_root)),
        rows=len(matched),
        matched_images=int(matched["image_path"].notna().sum()),
        missing_images=int(matched["image_path"].isna().sum()),
        missing_metadata_values=missing_values,
        class_counts={str(k): int(v) for k, v in matched["dx"].value_counts().sort_index().items()},
        duplicate_image_ids=int(matched["image_id"].duplicated().sum()),
        duplicate_lesion_ids=(int(matched[lesion_column].duplicated().sum()) if lesion_column else 0),
        has_lesion_id=lesion_column is not None,
    )
    return matched, report
