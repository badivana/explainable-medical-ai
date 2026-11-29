"""
Minimal Grad-CAM implementation (Selvaraju et al., 2017), written by hand
(no external XAI library) so it's easy to read and adapt.

Grad-CAM answers: "which pixels made the model predict this class?" It
hooks the last convolutional layer, runs a forward + backward pass for the
target class, and combines the channel activations with their gradients
into a heatmap over the input image.
"""
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.models.classifier import get_target_layer


class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.target_layer = get_target_layer(model)
        self.activations = None
        self.gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Returns a (H, W) heatmap in [0, 1] for the given class index."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        # Global-average-pool the gradients per channel -> importance weight per channel.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def _colorize(heatmap: np.ndarray) -> np.ndarray:
    """Simple blue->red colormap without needing matplotlib/opencv as a hard dependency."""
    heatmap = np.clip(heatmap, 0, 1)
    r = np.clip(1.5 * heatmap - 0.5, 0, 1)
    g = np.clip(1.5 * (1 - np.abs(heatmap - 0.5) * 2), 0, 1)
    b = np.clip(1.5 * (0.5 - heatmap) + 0.5, 0, 1) * (heatmap < 0.5)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def colorize_heatmap(heatmap: np.ndarray, size) -> Image.Image:
    """The heatmap as a blue->red RGB image of `size` (width, height)."""
    return Image.fromarray(_colorize(heatmap)).resize(size)


def overlay_heatmap(original_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    original_img = original_img.convert("RGB")
    heatmap_rgb = colorize_heatmap(heatmap, original_img.size)
    base = np.asarray(original_img).astype(np.float32)
    overlay = np.asarray(heatmap_rgb).astype(np.float32)
    blended = base * (1 - alpha) + overlay * alpha
    return Image.fromarray(blended.astype(np.uint8))


def heatmap_region_summary(heatmap: np.ndarray) -> str:
    """
    Turn the raw heatmap into a short, human-readable description of WHERE
    the model focused (e.g. "right lower lung field"). This text is what
    gets fed into the LLM explanation layer, so clinicians/patients/students
    get a spatial description rather than just a picture.
    """
    h, w = heatmap.shape
    # A flat heatmap (GradCAM.__call__ zeroes it when there is no signal)
    # has no focus; without this check every pixel passes the threshold
    # below and the centroid lands in the middle, inventing a "central" focus.
    if heatmap.max() <= heatmap.min():
        return "a diffuse area with no strongly localized focus"
    # Threshold to the hottest 20% of activation, find its centroid.
    # Grad-CAM's ReLU often zeroes most pixels, so the 80th percentile can be
    # the minimum itself; only count pixels that are actually above it, or a
    # small focus in a corner gets reported as "mid central".
    thresh = np.quantile(heatmap, 0.8)
    ys, xs = np.where((heatmap >= thresh) & (heatmap > heatmap.min()))

    cy, cx = ys.mean() / h, xs.mean() / w  # normalized 0..1

    vertical = "upper" if cy < 0.4 else ("lower" if cy > 0.6 else "mid")
    horizontal = "left" if cx < 0.4 else ("right" if cx > 0.6 else "central")

    # Image is displayed as the patient's chest; radiological convention is
    # mirrored (patient's right lung appears on the image's left side).
    lung_side = {
        "left": "right lung field (image left)",
        "right": "left lung field (image right)",
        "central": "central/perihilar region",
    }[horizontal]

    if horizontal == "central":
        return f"the {vertical} {lung_side}"
    return f"the {vertical} zone of the {lung_side}"

