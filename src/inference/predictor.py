from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

LEGACY_CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
EXPANDED_CLASS_NAMES = LEGACY_CLASS_NAMES + ["scc"]
BENIGN_LIKE_CLASSES = {"bkl", "df", "nv", "vasc"}
CONCERNING_CLASSES = {"akiec", "bcc", "mel", "scc"}


def _load_model(model_name, checkpoint, device, num_classes):
    from src.models.model_factory import create_model
    import torch
    model = create_model(model_name, num_classes=num_classes, pretrained=False).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    # Disable in-place activations so Grad-CAM backward hooks remain safe.
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    model.eval()
    return model


def _quality_notes(image: Image.Image) -> list[str]:
    array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    brightness = float(array.mean())
    contrast = float(array.std())
    notes = []
    if min(image.size) < 256:
        notes.append("The uploaded image is relatively small; a closer, sharper image may be more informative.")
    if brightness < 0.18:
        notes.append("The image appears dark; use even lighting and avoid shadows when possible.")
    elif brightness > 0.88:
        notes.append("The image appears very bright; avoid glare and overexposure when possible.")
    if contrast < 0.08:
        notes.append("The image has low contrast; a clearer dermoscopic capture may improve reliability.")
    if not notes:
        notes.append("No basic brightness or size warning was detected. This does not establish clinical image quality.")
    return notes


def _jet_colormap(values: np.ndarray) -> np.ndarray:
    """Render a compact Jet-style heatmap without importing Matplotlib."""
    values = np.clip(values.astype(np.float32), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def analyze_image(model_name: str, checkpoint: str | Path, image: Image.Image,
                  image_size: int = 224, class_names: list[str] | None = None) -> dict:
    import torch
    from torchvision import transforms
    from src.explainability.gradcam import generate_gradcam
    from src.models.model_factory import gradcam_target_layer

    class_names = class_names or LEGACY_CLASS_NAMES
    device = torch.device("cpu")
    model = _load_model(model_name, checkpoint, device, num_classes=len(class_names))
    pipeline = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = pipeline(image.convert("RGB")).unsqueeze(0)
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted = int(np.argmax(probabilities))
    cam = generate_gradcam(model, gradcam_target_layer(model_name, model), tensor, predicted).numpy()
    elapsed = time.perf_counter() - start

    processed = np.asarray(image.convert("RGB").resize((image_size, image_size))).astype(float) / 255.0
    heatmap = _jet_colormap(cam)
    overlay = np.clip(0.55 * processed + 0.45 * heatmap, 0, 1)
    pairs = sorted(zip(class_names, probabilities.tolist()), key=lambda item: item[1], reverse=True)
    benign_score = float(sum(probabilities[class_names.index(name)] for name in BENIGN_LIKE_CLASSES if name in class_names))
    concerning_score = float(sum(probabilities[class_names.index(name)] for name in CONCERNING_CLASSES if name in class_names))
    return {
        "predicted_class": class_names[predicted],
        "predicted_index": predicted,
        "top_confidence": float(probabilities[predicted]),
        "benign_like_score": benign_score,
        "concerning_score": concerning_score,
        "model_grouping": "Concerning / needs professional review" if concerning_score >= 0.60 else ("Mixed signal / review recommended" if concerning_score >= 0.35 else "Benign-like pattern in this model grouping"),
        "top_predictions": [{"label": label, "confidence": float(score)} for label, score in pairs[:3]],
        "probabilities": {name: float(value) for name, value in zip(class_names, probabilities)},
        "class_names": class_names,
        "quality_notes": _quality_notes(image),
        "processing_time_seconds": elapsed,
        "input_size": list(image.size),
        "processed_size": [image_size, image_size],
        "processed_image": processed,
        "heatmap": cam,
        "overlay": overlay,
    }


def predict_image(model_name: str, checkpoint: str | Path, image: Image.Image,
                  image_size: int = 224, class_names: list[str] | None = None) -> dict:
    result = analyze_image(model_name, checkpoint, image, image_size, class_names)
    return {key: value for key, value in result.items() if key not in {"processed_image", "heatmap", "overlay"}}


def predict_with_gradcam(model_name: str, checkpoint: str | Path, image: Image.Image,
                         image_size: int = 224, class_names: list[str] | None = None) -> dict:
    result = analyze_image(model_name, checkpoint, image, image_size, class_names)
    return {key: result[key] for key in ["processed_image", "heatmap", "overlay", "predicted_index"] if key in result}
