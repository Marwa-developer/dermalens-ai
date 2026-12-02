from __future__ import annotations


def generate_gradcam(model, target_layer, input_tensor, class_index: int | None = None):
    """Generate a normalized Grad-CAM map for one input tensor.

    This function requires torch and is intentionally separate from image rendering.
    It does not claim that the highlighted area is a clinically correct lesion mask.
    """
    import torch
    import torch.nn.functional as F

    activations = []
    gradients = []

    def save_activation(_, __, output):
        activations.append(output)

    def save_gradient(_, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(save_activation)
    backward_handle = target_layer.register_full_backward_hook(save_gradient)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        logits[:, class_index].sum().backward()
        feature = activations[-1]
        gradient = gradients[-1]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * feature).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        denominator = cam.max().clamp_min(1e-8)
        return (cam / denominator).detach().cpu()
    finally:
        forward_handle.remove()
        backward_handle.remove()
