"""Minimal modern adapter for the official CNNDetection checkpoint."""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import resnet50
from torchvision.transforms.functional import pil_to_tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CNNDetectionAdapter:
    """CNNDetection Blur+JPEG detector with a continuous synthetic score.

    The original model is a ResNet-50 with one output logit. Images are kept
    uncropped and unresized, converted to ``[0, 1]``, and normalized with the
    ImageNet statistics used by the official implementation.
    """

    name = "cnndetection_blur_jpg_prob0.5"
    source_batch_size = 4
    _pixel_batch_budget = 2 * 1024 * 1024
    _maximum_batch_size = 8

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device | None = None,
        use_amp: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint_path).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CNNDetection checkpoint not found: {checkpoint}")

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        if use_amp and self.device.type != "cuda":
            raise ValueError("mixed-precision inference requires a CUDA device")
        self.use_amp = use_amp
        self.model = resnet50(weights=None, num_classes=1)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state_dict = payload.get("model") if isinstance(payload, dict) else None
        if not isinstance(state_dict, dict):
            raise TypeError("CNNDetection checkpoint must contain a 'model' state_dict")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def image_to_tensor(self, image: Image.Image) -> Tensor:
        tensor = pil_to_tensor(image.convert("RGB")).to(
            device=self.device,
            dtype=torch.float32,
        )
        return tensor.div_(255.0).unsqueeze(0)

    def forward_logits(self, image_tensor: Tensor) -> Tensor:
        """Return logits for a differentiable tensor in the ``[0, 1]`` range."""

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError("image_tensor must have shape [B, 3, H, W] or [3, H, W]")
        normalized = (
            image_tensor.to(device=self.device, dtype=torch.float32) - self._mean
        ) / self._std
        return self.model(normalized).flatten()

    def score_many(self, images: list[Image.Image]) -> list[float]:
        """Batch equal-sized variants while keeping large originals memory-safe."""

        grouped: dict[tuple[int, int], list[tuple[int, Image.Image]]] = defaultdict(list)
        for index, image in enumerate(images):
            grouped[image.size].append((index, image))
        scores = [0.0] * len(images)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            for (width, height), indexed_images in grouped.items():
                batch_size = max(
                    1,
                    min(
                        self._maximum_batch_size,
                        self._pixel_batch_budget // (width * height),
                    ),
                )
                for start in range(0, len(indexed_images), batch_size):
                    chunk = indexed_images[start : start + batch_size]
                    batch = torch.cat([self.image_to_tensor(image) for _, image in chunk])
                    probabilities = torch.sigmoid(self.forward_logits(batch)).detach().cpu().tolist()
                    for (index, _), probability in zip(chunk, probabilities, strict=True):
                        scores[index] = float(probability)
        return scores

    def score(self, image: Image.Image) -> float:
        return self.score_many([image])[0]


def build_compatible_checkpoint(path: str | Path, model: nn.Module) -> None:
    """Write a CNNDetection-shaped checkpoint for local adapter tests only."""

    torch.save({"model": model.state_dict()}, Path(path))
