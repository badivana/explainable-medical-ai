"""
Pneumonia vs. Normal chest X-ray classifier.

Transfer-learning setup: a torchvision ResNet18 backbone pretrained on
ImageNet, with its final layer replaced by a 2-class head. ResNet18 is used
(rather than something bigger) because this project trains on a very small,
CPU-only dataset -- a bigger backbone would just overfit faster.
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ["normal", "pneumonia"]
IMG_SIZE = 224


def build_model(pretrained: bool = True) -> nn.Module:
    """
    Build a ResNet18 with a 2-class head.

    If `pretrained` is True, tries to download ImageNet weights (needs
    internet access to download.pytorch.org). Falls back to random
    initialization with a warning if that download isn't reachable --
    which is expected in network-restricted environments. Random-init
    training works with this pipeline but needs a much larger dataset
    than the small sample bundled here to reach useful accuracy.
    """
    model = None
    if pretrained:
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            model = models.resnet18(weights=weights)
        except Exception as exc:  # noqa: BLE001
            print(f"[classifier] Could not download ImageNet weights ({exc}); "
                  f"falling back to random initialization.")
    if model is None:
        model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def load_model(checkpoint_path: Path, device: str = "cpu") -> nn.Module:
    model = build_model(pretrained=False)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def get_target_layer(model: nn.Module):
    """The last conv block of ResNet18 -- what Grad-CAM hooks into."""
    return model.layer4[-1]


def get_best_device() -> str:
    """
    cuda > mps > cpu. MPS is Apple Silicon's GPU backend (e.g. the M-series
    chip in a MacBook) -- meaningfully faster than CPU for a bigger
    dataset, and picked up automatically here with no config needed.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
