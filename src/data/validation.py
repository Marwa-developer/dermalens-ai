from __future__ import annotations

from pathlib import Path


def validate_image_file(path: str | Path) -> tuple[bool, str]:
    path = Path(path)
    if not path.exists():
        return False, "file does not exist"
    if not path.is_file():
        return False, "path is not a file"
    if path.stat().st_size == 0:
        return False, "file is empty"
    return True, "ok"
