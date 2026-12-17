"""Adapter for the official Community Forensics 224 detector."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import Tensor, nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import center_crop, pil_to_tensor, resize

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OFFICIAL_RESIZE_SIZE = 256
OFFICIAL_CROP_SIZE = 224
OFFICIAL_MODEL_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"


class CommunityForensicsAdapter:
    """End-to-end ViT-S/16 detector trained on diverse community generators."""

    name = "community_forensics_vit_small_patch16_224"
    source_batch_size = 4

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device | None = None,
        use_amp: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint_path).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Community Forensics checkpoint not found: {checkpoint}")

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        if use_amp and self.device.type != "cuda":
            raise ValueError("mixed-precision inference requires a CUDA device")
        self.use_amp = use_amp

        self.model = timm.create_model(OFFICIAL_MODEL_NAME, pretrained=False)
        self.model.head = nn.Linear(384, 1)
        state_dict = load_file(str(checkpoint), device="cpu")
        if state_dict and all(key.startswith("vit.") for key in state_dict):
            state_dict = {key.removeprefix("vit."): value for key, value in state_dict.items()}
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
        """Return logits while preserving image gradients for future attacks."""

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError("image_tensor must have shape [B, 3, H, W] or [3, H, W]")
        resized = resize(
            image_tensor.to(device=self.device, dtype=torch.float32),
            OFFICIAL_RESIZE_SIZE,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        cropped = center_crop(resized, [OFFICIAL_CROP_SIZE, OFFICIAL_CROP_SIZE])
        normalized = (cropped - self._mean) / self._std
        return self.model(normalized).flatten()

    def score_many(self, images: list[Image.Image]) -> list[float]:
        """Score transformed variants together after official preprocessing."""

        if not images:
            return []
        normalized = []
        for image in images:
            tensor = self.image_to_tensor(image)
            resized = resize(
                tensor,
                OFFICIAL_RESIZE_SIZE,
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            cropped = center_crop(resized, [OFFICIAL_CROP_SIZE, OFFICIAL_CROP_SIZE])
            normalized.append(((cropped - self._mean) / self._std).squeeze(0))
        batch = torch.stack(normalized)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            logits = self.model(batch).flatten()
            return torch.sigmoid(logits).detach().cpu().tolist()

    def score(self, image: Image.Image) -> float:
        return self.score_many([image])[0]
