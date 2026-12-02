#!/usr/bin/env python3
"""Download HAM10000 metadata and its original ISIC Archive JPEGs.

HAM10000 is available for academic/non-commercial use under CC BY-NC 4.0.
The script retrieves metadata from Harvard Dataverse and image files from the
public ISIC Archive S3 bucket. Raw images are intentionally not committed.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

DATAVERSE_METADATA = "https://dataverse.harvard.edu/api/access/datafile/4338392"
ISIC_IMAGE_URL = "https://isic-archive.s3.amazonaws.com/images/{image_id}.jpg"


def download_metadata(path: Path) -> list[dict[str, str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size < 1000:
        request = urllib.request.Request(DATAVERSE_METADATA, headers={"User-Agent": "DermaLens-research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            raw = response.read()
        # Harvard's source is tab-delimited even when exported through the API.
        text = raw.decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
        if not rows:
            raise RuntimeError("Harvard Dataverse returned an empty HAM10000 metadata file")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 10015:
        raise RuntimeError(f"Expected 10,015 HAM10000 metadata rows; found {len(rows)}")
    return rows


def _download_one(image_id: str, output_dir: Path, retries: int = 4) -> tuple[str, str | None]:
    target = output_dir / f"{image_id}.jpg"
    if target.exists() and target.stat().st_size > 1000:
        try:
            with Image.open(target) as image:
                image.verify()
            return image_id, None
        except Exception:
            target.unlink(missing_ok=True)
    url = ISIC_IMAGE_URL.format(image_id=image_id)
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "DermaLens-research/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                content_type = response.headers.get("Content-Type", "")
                data = response.read()
            if not content_type.startswith("image/") or len(data) < 1000:
                raise ValueError(f"unexpected response: {content_type}, {len(data)} bytes")
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            target.write_bytes(data)
            return image_id, None
        except Exception as exc:
            if attempt + 1 == retries:
                return image_id, f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 + attempt * 1.5)
    return image_id, "download failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw", help="Dataset root (default: data/raw)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = Path(args.output)
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = download_metadata(root / "HAM10000_metadata.csv")
    image_ids = [row["image_id"] for row in rows]
    if len(set(image_ids)) != 10015:
        raise RuntimeError("Expected 10,015 unique image IDs in HAM10000 metadata")
    print(f"Metadata ready: {len(rows)} images; downloading from the official ISIC S3 image archive.", flush=True)
    errors: list[tuple[str, str]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_download_one, image_id, image_dir) for image_id in image_ids]
        for future in as_completed(futures):
            image_id, error = future.result()
            completed += 1
            if error:
                errors.append((image_id, error))
            if completed % 250 == 0 or completed == len(futures):
                print(f"Downloaded/checked {completed}/{len(futures)}; failures={len(errors)}", flush=True)
    if errors:
        error_path = root / "download_errors.csv"
        with error_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "error"])
            writer.writerows(errors)
        raise SystemExit(f"{len(errors)} source images failed; details in {error_path}")
    print(f"Complete: {len(image_ids)} validated JPEG images in {image_dir}", flush=True)


if __name__ == "__main__":
    main()
