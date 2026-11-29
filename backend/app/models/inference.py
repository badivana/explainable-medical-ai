"""
End-to-end inference: image bytes -> (predicted class, confidence, Grad-CAM
overlay image, plain-English region description).
"""
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from app.models.classifier import CLASS_NAMES, IMG_SIZE, get_best_device, load_model
from app.models.gradcam import GradCAM, colorize_heatmap, heatmap_region_summary, overlay_heatmap

BACKEND_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = BACKEND_DIR / "artifacts" / "checkpoint.pt"

_preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass
class PredictionResult:
    label: str
    confidence: float
    probabilities: dict
    region_summary: str
    overlay_image: Image.Image
    heatmap_image: Image.Image  # colour heatmap alone, same size as the input image


class PneumoniaExplainer:
    """Loads the checkpoint once; call .predict() per image."""

    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH, device: str = None):
        device = device or get_best_device()
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {checkpoint_path}. Run "
                f"`python -m app.training.train` first."
            )
        self.device = device
        self.model = load_model(checkpoint_path, device=device)
        # Grad-CAM hooks see every forward pass on the shared model, so two
        # requests running at once would read each other's activations.
        # One prediction at a time keeps each heatmap tied to its own image.
        self._lock = threading.Lock()

    def predict(self, image_bytes: bytes) -> PredictionResult:
        original = Image.open(BytesIO(image_bytes)).convert("RGB")
        input_tensor = _preprocess(original).unsqueeze(0).to(self.device)

        with self._lock:
            # Grad-CAM needs gradients flowing through the input's activations,
            # so we run a fresh forward pass inside the cam wrapper (not no_grad).
            cam = GradCAM(self.model)
            try:
                logits = self.model(input_tensor)
                probs = F.softmax(logits, dim=1).detach().cpu().squeeze().tolist()
                pred_idx = int(torch.tensor(probs).argmax())
                heatmap = cam(input_tensor, class_idx=pred_idx)
            finally:
                cam.close()

        overlay = overlay_heatmap(original, heatmap)
        region = heatmap_region_summary(heatmap)

        return PredictionResult(
            label=CLASS_NAMES[pred_idx],
            confidence=probs[pred_idx],
            probabilities=dict(zip(CLASS_NAMES, probs)),
            region_summary=region,
            overlay_image=overlay,
            heatmap_image=colorize_heatmap(heatmap, original.size),
        )
