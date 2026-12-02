from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_manifest(path: str | Path, require_images: bool = True) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"image_id", "dx", "image_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if require_images:
        missing_paths = frame["image_path"].map(lambda value: not Path(str(value)).is_file())
        if missing_paths.any():
            raise FileNotFoundError(f"Manifest contains {int(missing_paths.sum())} missing image paths")
    unknown = sorted(set(frame["dx"].astype(str)) - set(CLASS_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown HAM10000 labels: {unknown}")
    result = frame.copy()
    result["label"] = result["dx"].map(CLASS_TO_INDEX).astype(int)
    return result


def build_transforms(image_size: int = 224, train: bool = False):
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("Install torch and torchvision to build image transforms") from exc
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class HAM10000Dataset:
    def __init__(self, manifest: pd.DataFrame, transform=None):
        try:
            from torch.utils.data import Dataset
        except ImportError as exc:
            raise RuntimeError("Install torch to use HAM10000Dataset") from exc
        self._dataset_base = Dataset
        self.frame = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row.label)
