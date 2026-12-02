#!/usr/bin/env python3
"""Download the public, labeled BCN20000 training partition from Figshare."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/24140028"
TRAIN_CSV = "https://ndownloader.figshare.com/files/49291684"
TRAIN_ZIP = "https://ndownloader.figshare.com/files/45833178"
ZIP_MD5 = "2293c9c654a3f76d6506a57ad17cddd1"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "DermaLensResearch/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length") or 0)
        copied = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            copied += len(block)
            if total:
                pct = 100 * copied / total
                print(f"\rDownloading {destination.name}: {pct:5.1f}% ({copied/1e9:.2f}/{total/1e9:.2f} GB)", end="", flush=True)
        print()
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f"Download failed or returned an empty file: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw/bcn20000", help="Output directory")
    parser.add_argument("--keep-archive", action="store_true", help="Keep the downloaded zip after extraction")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "bcn_20k_train.csv"
    archive = root / "BCN_20k_train.zip"
    image_dir = root / "images"
    if not metadata.exists():
        download(TRAIN_CSV, metadata)
    if not (image_dir.exists() and any(image_dir.rglob("*.jpg"))):
        if not archive.exists():
            download(TRAIN_ZIP, archive)
        digest = hashlib.md5(usedforsecurity=False)
        with archive.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != ZIP_MD5:
            raise RuntimeError(f"BCN20000 archive MD5 mismatch: expected {ZIP_MD5}, got {actual}")
        image_dir.mkdir(parents=True, exist_ok=True)
        base = image_dir.resolve()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                destination = (image_dir / member.filename).resolve()
                if destination != base and base not in destination.parents:
                    raise RuntimeError(f"Unsafe path in archive: {member.filename}")
            zipped.extractall(image_dir)
        print(f"Extracted BCN20000 training archive to {image_dir}")
        if not args.keep_archive:
            archive.unlink()
    record = urllib.request.urlopen(ARTICLE_API, timeout=30).read().decode("utf-8")
    article = json.loads(record)
    license_info = {
        "dataset": "BCN20000 labeled training partition",
        "citation": article.get("citation"),
        "doi": article.get("doi"),
        "license": article.get("license"),
        "source": article.get("url_public_html"),
        "partition": "12,413 training images with diagnosis labels; test labels are unavailable",
    }
    (root / "ATTRIBUTION.json").write_text(json.dumps(license_info, indent=2) + "\n", encoding="utf-8")
    print(f"Metadata: {metadata}")
    print(f"Images: {image_dir}")
    print("License: CC BY 4.0; cite the dataset and respect its license terms.")


if __name__ == "__main__":
    main()
