from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import analyze_image  # noqa: E402

APP = FastAPI(title="DermaLens AI API", version="1.0.0")
APP.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

LEGACY_CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
EXPANDED_CLASS_NAMES = LEGACY_CLASS_NAMES + ["scc"]
CLASS_INFO = {
    "akiec": {"name": "Actinic keratosis / intraepithelial carcinoma", "short": "AKIEC", "group": "concerning", "note": "A sun-related keratinizing lesion category."},
    "bcc": {"name": "Basal cell carcinoma", "short": "BCC", "group": "concerning", "note": "A common non-melanoma skin cancer category."},
    "bkl": {"name": "Benign keratosis-like lesion", "short": "BKL", "group": "benign-like", "note": "A category containing several benign keratotic lesion types."},
    "df": {"name": "Dermatofibroma", "short": "DF", "group": "benign-like", "note": "A usually benign fibrous skin lesion category."},
    "mel": {"name": "Melanoma", "short": "MEL", "group": "concerning", "note": "A malignant melanocytic lesion category."},
    "nv": {"name": "Melanocytic nevus", "short": "NV", "group": "benign-like", "note": "A mole / nevus category in the HAM10000 label set."},
    "vasc": {"name": "Vascular lesion", "short": "VASC", "group": "benign-like", "note": "A lesion category associated with blood-vessel features."},
    "scc": {"name": "Squamous cell carcinoma", "short": "SCC", "group": "concerning", "note": "A malignant keratinocyte skin cancer category represented in BCN20000."},
}
MODEL_FILES = {
    "mobilenet_v2": {"name": "MobileNetV2 (HAM10000)", "path": "models/mobilenet_v2_centralized.pt", "best_for": "seven-class HAM10000 legacy baseline", "architecture": "mobilenet_v2", "classes": LEGACY_CLASS_NAMES, "image_size": 128, "dataset": "HAM10000"},
    "resnet50": {"name": "ResNet50 (HAM10000)", "path": "results/comparative/resnet50.pt", "best_for": "seven-class HAM10000 comparison", "architecture": "resnet50", "classes": LEGACY_CLASS_NAMES, "image_size": 224, "dataset": "HAM10000"},
    "efficientnet_b0": {"name": "EfficientNet-B0 (HAM10000)", "path": "results/comparative/efficientnet_b0.pt", "best_for": "seven-class HAM10000 comparison", "architecture": "efficientnet_b0", "classes": LEGACY_CLASS_NAMES, "image_size": 224, "dataset": "HAM10000"},
    "resnet50_bcn20000": {"name": "ResNet50 (HAM10000 + BCN20000)", "path": "results/expanded/resnet50_bcn20000.pt", "best_for": "expanded eight-class, multi-source dermoscopy", "architecture": "resnet50", "classes": EXPANDED_CLASS_NAMES, "image_size": 224, "dataset": "HAM10000 + BCN20000"},
    "efficientnet_b0_bcn20000": {"name": "EfficientNet-B0 (HAM10000 + BCN20000)", "path": "results/expanded/efficientnet_b0_bcn20000.pt", "best_for": "expanded eight-class, multi-source dermoscopy", "architecture": "efficientnet_b0", "classes": EXPANDED_CLASS_NAMES, "image_size": 224, "dataset": "HAM10000 + BCN20000"},
}


def read_json(path: Path, fallback: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


CHECKPOINT_MANIFEST = ROOT / "weights" / "manifest.json"


def _checkpoint_parts(relative_path: str) -> tuple[dict[str, Any], list[Path]] | None:
    manifest = read_json(CHECKPOINT_MANIFEST, {})
    record = manifest.get(relative_path) if isinstance(manifest, dict) else None
    if not isinstance(record, dict) or not isinstance(record.get("parts"), list):
        return None
    paths = []
    for name in record["parts"]:
        if not isinstance(name, str):
            return None
        path = (ROOT / name).resolve()
        if ROOT.resolve() not in path.parents:
            return None
        paths.append(path)
    if not paths or not all(path.is_file() for path in paths):
        return None
    if sum(path.stat().st_size for path in paths) != record.get("size_bytes"):
        return None
    if not isinstance(record.get("sha256"), str) or len(record["sha256"]) != 64:
        return None
    return record, paths


def checkpoint_available(relative_path: str) -> bool:
    if (ROOT / relative_path).is_file():
        return True
    return _checkpoint_parts(relative_path) is not None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_checkpoint(relative_path: str) -> Path | None:
    original = ROOT / relative_path
    if original.is_file():
        return original
    entry = _checkpoint_parts(relative_path)
    if entry is None:
        return None
    record, parts = entry
    cache_dir = Path(tempfile.gettempdir()) / "dermalens-checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    assembled = cache_dir / Path(relative_path).name
    if assembled.is_file() and assembled.stat().st_size == record["size_bytes"]:
        if _sha256(assembled) == record["sha256"]:
            return assembled
    with tempfile.NamedTemporaryFile(mode="wb", dir=cache_dir, delete=False) as handle:
        temporary = Path(handle.name)
        digest = hashlib.sha256()
        size = 0
        for part in parts:
            with part.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    handle.write(block)
                    digest.update(block)
                    size += len(block)
    if size != record["size_bytes"] or digest.hexdigest() != record["sha256"]:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Checkpoint shard verification failed for {relative_path}.")
    temporary.replace(assembled)
    return assembled


def model_catalog() -> list[dict[str, Any]]:
    rows = []
    for key, config in MODEL_FILES.items():
        rows.append({"key": key, "name": config["name"], "available": checkpoint_available(config["path"]),
                     "best_for": config["best_for"], "dataset": config["dataset"],
                     "classes": config["classes"], "class_count": len(config["classes"])})
    return rows


def encode_image(array: np.ndarray, heatmap: bool = False) -> str:
    if array.ndim == 2:
        normalized = np.clip(array, 0, 1)
        if heatmap:
            red = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0.0, 1.0)
            green = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0.0, 1.0)
            blue = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0.0, 1.0)
            array = np.stack([red, green, blue], axis=-1)
        else:
            array = np.repeat(normalized[..., None], 3, axis=-1)
    array = np.clip(array, 0, 1)
    image = Image.fromarray((array * 255).astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def public_result(result: dict[str, Any]) -> dict[str, Any]:
    safe = {key: value for key, value in result.items() if key not in {"processed_image", "heatmap", "overlay"}}
    safe["processed_image"] = encode_image(result["processed_image"])
    safe["heatmap"] = encode_image(result["heatmap"], heatmap=True)
    safe["overlay"] = encode_image(result["overlay"])
    safe["predicted_name"] = CLASS_INFO[result["predicted_class"]]["name"]
    safe["predicted_note"] = CLASS_INFO[result["predicted_class"]]["note"]
    safe["class_info"] = CLASS_INFO
    return safe


def experiment_summary() -> dict[str, Any]:
    comparison = []
    csv_path = ROOT / "results" / "experiment_comparison.csv"
    if csv_path.exists():
        import csv
        with csv_path.open(newline="", encoding="utf-8") as handle:
            comparison = list(csv.DictReader(handle))
            for row in comparison:
                for key, value in list(row.items()):
                    if key not in {"experiment", "family", "model", "strategy"}:
                        try:
                            row[key] = float(value) if value else None
                        except ValueError:
                            pass
    centralized = []
    model_result_paths = list(sorted((ROOT / "results" / "centralized").glob("*.json")))
    model_result_paths.extend(sorted((ROOT / "results" / "comparative").glob("resnet50.json")))
    model_result_paths.extend(sorted((ROOT / "results" / "comparative").glob("efficientnet_b0.json")))
    model_result_paths.extend(sorted((ROOT / "results" / "expanded").glob("*_bcn20000.json")))
    for path in model_result_paths:
        item = read_json(path, {})
        test = item.get("test", {})
        history = item.get("history", [])
        validation = history[-1].get("validation", {}) if history else {}
        if not validation and item.get("best_validation_macro_f1") is not None:
            validation = {"macro_f1": item["best_validation_macro_f1"]}
        centralized.append({"model": item.get("model", item.get("metadata", {}).get("model", path.stem)), "artifact": path.name, "test": test, "validation": validation})
    federated = []
    for path in sorted((ROOT / "results" / "federated").glob("*.json")):
        item = read_json(path, {})
        federated.append({"strategy": item.get("metadata", {}).get("strategy", path.stem), "artifact": path.name, "metadata": item.get("metadata", {}), "history": item.get("history", []), "test": item.get("test", {})})
    inspection = read_json(ROOT / "results" / "dataset" / "inspection.json", {})
    expanded_split = read_json(ROOT / "data" / "splits" / "ham_bcn_grouped" / "split_report.json", {})
    split_sizes = expanded_split.get("sizes", {}) if isinstance(expanded_split, dict) else {}
    if split_sizes and all(isinstance(value, int) for value in split_sizes.values()):
        inspection["combined_verified_rows"] = sum(split_sizes.values())
    client_counts = []
    assignments = ROOT / "data" / "splits" / "client_assignments.csv"
    if assignments.exists():
        import csv
        from collections import defaultdict
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        with assignments.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                counts[row.get("client_id", "unknown")][row.get("dx", "unknown")] += 1
        client_counts = [{"client": client, "classes": dict(values), "total": sum(values.values())} for client, values in sorted(counts.items())]
    return {"comparison": comparison, "centralized": centralized, "federated": federated, "inspection": inspection, "client_counts": client_counts}


@APP.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "dermalens-api"}


@APP.get("/api/models")
def models() -> dict[str, Any]:
    return {"models": model_catalog(), "classes": CLASS_INFO}


@APP.get("/api/site-data")
def site_data() -> dict[str, Any]:
    return {"models": model_catalog(), "classes": CLASS_INFO, "experiments": experiment_summary()}


@APP.post("/api/analyze")
async def analyze(file: UploadFile = File(...), model: str = Form("mobilenet_v2")) -> JSONResponse:
    if model not in MODEL_FILES:
        raise HTTPException(status_code=400, detail="Unknown model. Select an architecture listed by /api/models.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WebP image.")
    config = MODEL_FILES[model]
    checkpoint = resolve_checkpoint(config["path"])
    if checkpoint is None:
        raise HTTPException(status_code=503, detail=f"The {config['name']} checkpoint is unavailable.")
    payload = await file.read()
    if len(payload) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Please upload an image smaller than 12 MB.")
    try:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
        result = analyze_image(config["architecture"], checkpoint, image,
                               image_size=config["image_size"], class_names=config["classes"])
        response = public_result(result)
        response["model_name"] = config["name"]
        response["dataset_scope"] = config["dataset"]
        response["model"] = model
        response["filename"] = file.filename
        return JSONResponse(response)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc


frontend_dist = ROOT / "frontend" / "dist"
if frontend_dist.exists():
    APP.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")
research_assets = ROOT / "results"
if research_assets.exists():
    APP.mount("/research-assets", StaticFiles(directory=research_assets), name="research-assets")


@APP.get("/manus-routes.json")
def route_manifest():
    return FileResponse(frontend_dist / "manus-routes.json")


@APP.get("/robots.txt")
def robots():
    return FileResponse(frontend_dist / "robots.txt", media_type="text/plain")


@APP.get("/sitemap.xml")
def sitemap():
    return FileResponse(frontend_dist / "sitemap.xml", media_type="application/xml")


@APP.get("/{full_path:path}")
def frontend(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")
    index = frontend_dist / "index.html"
    if not index.exists():
        return JSONResponse({"status": "building", "message": "Run the frontend build first."}, status_code=503)
    return FileResponse(index)
