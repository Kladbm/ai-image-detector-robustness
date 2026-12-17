"""Adapter for the official UniversalFakeDetect CLIP ViT-L/14 linear probe."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import clip
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.transforms.functional import center_crop, pil_to_tensor

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_FEATURE_DIMENSION = 768
OFFICIAL_CROP_SIZE = 224


class UniversalFakeDetectAdapter:
    """Frozen OpenAI CLIP ViT-L/14 backbone with the official linear head."""

    name = "universalfakedetect_clip_vitl14"
    source_batch_size = 4

    def __init__(
        self,
        checkpoint_path: str | Path,
        backbone_checkpoint_path: str | Path,
        *,
        device: str | torch.device | None = None,
        use_amp: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint_path).resolve()
        backbone_checkpoint = Path(backbone_checkpoint_path).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"UniversalFakeDetect checkpoint not found: {checkpoint}")
        if not backbone_checkpoint.is_file():
            raise FileNotFoundError(f"CLIP backbone checkpoint not found: {backbone_checkpoint}")

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        if use_amp and self.device.type != "cuda":
            raise ValueError("mixed-precision inference requires a CUDA device")
        self.use_amp = use_amp

        clip_model, _ = clip.load(str(backbone_checkpoint), device="cpu", jit=False)
        self.visual = clip_model.visual.float()
        del clip_model
        self.head = nn.Linear(CLIP_FEATURE_DIMENSION, 1)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise TypeError("UniversalFakeDetect checkpoint must be a linear-head state_dict")
        self.head.load_state_dict(payload, strict=True)

        self.visual.eval().requires_grad_(False).to(self.device)
        self.head.eval().requires_grad_(False).to(self.device)
        self._mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)

    def image_to_tensor(self, image: Image.Image) -> Tensor:
        tensor = pil_to_tensor(image.convert("RGB")).to(
            device=self.device,
            dtype=torch.float32,
        )
        return tensor.div_(255.0).unsqueeze(0)

    def forward_logits(self, image_tensor: Tensor) -> Tensor:
        """Return logits while preserving gradients for future attacks."""

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError("image_tensor must have shape [B, 3, H, W] or [3, H, W]")
        cropped = center_crop(
            image_tensor.to(device=self.device, dtype=torch.float32),
            [OFFICIAL_CROP_SIZE, OFFICIAL_CROP_SIZE],
        )
        normalized = (cropped - self._mean) / self._std
        features = self.visual(normalized)
        return self.head(features.float()).flatten()

    def score_many(self, images: list[Image.Image], *, batch_size: int = 52) -> list[float]:
        """Score variants in conservative microbatches for 4 GB GPUs."""

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        cropped_tensors = []
        for image in images:
            tensor = self.image_to_tensor(image)
            cropped = center_crop(tensor, [OFFICIAL_CROP_SIZE, OFFICIAL_CROP_SIZE])
            cropped_tensors.append(cropped.squeeze(0))
        scores: list[float] = []
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            for start in range(0, len(cropped_tensors), batch_size):
                batch = torch.stack(cropped_tensors[start : start + batch_size])
                normalized = (batch - self._mean) / self._std
                features = self.visual(normalized)
                logits = self.head(features.float()).flatten()
                scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
        return scores

    def score(self, image: Image.Image) -> float:
        return self.score_many([image])[0]
