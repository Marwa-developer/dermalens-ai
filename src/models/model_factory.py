from __future__ import annotations

SUPPORTED_MODELS = ("mobilenet_v2", "resnet50", "efficientnet_b0")


def create_model(name: str, num_classes: int = 7, pretrained: bool = True):
    """Create a supported seven-class torchvision model with a replaceable head."""
    name = name.lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model {name!r}; supported models: {', '.join(SUPPORTED_MODELS)}")
    try:
        import torch
        import torchvision.models as models
    except ImportError as exc:
        raise RuntimeError("Install torch and torchvision to create neural models") from exc

    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def gradcam_target_layer(model_name: str, model):
    """Return the last convolutional block used by the given architecture."""
    name = model_name.lower()
    if name == "mobilenet_v2":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Grad-CAM is not configured for {model_name!r}")
