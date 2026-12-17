"""Gradient-based evasion attacks for binary synthetic-image detectors.

The detector contract used here is deliberately small: ``forward_logits`` must
accept an RGB tensor in the original pixel space, with values in ``[0, 1]``,
and return one synthetic-class logit per image.  Model-specific resize, crop,
and normalization therefore remain inside the differentiable adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

AttackName = Literal["fgsm", "pgd"]
LogitFunction = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class AttackConfig:
    """Parameters for a targeted synthetic-to-real ``L-infinity`` attack."""

    method: AttackName
    epsilon: float
    steps: int = 1
    step_size: float | None = None
    random_start: bool = False
    seed: int = 20261022

    def __post_init__(self) -> None:
        if self.method not in ("fgsm", "pgd"):
            raise ValueError(f"unsupported attack method: {self.method}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in the [0, 1] pixel range")
        if self.method == "fgsm":
            if self.steps != 1:
                raise ValueError("FGSM must use exactly one step")
            if self.random_start:
                raise ValueError("FGSM does not use a random start")
        if self.steps < 1:
            raise ValueError("steps must be at least 1")
        if self.step_size is not None and self.step_size <= 0.0:
            raise ValueError("step_size must be positive")

    @property
    def resolved_step_size(self) -> float:
        if self.method == "fgsm":
            return self.epsilon
        if self.step_size is None:
            return 2.5 * self.epsilon / self.steps
        return self.step_size


def generate_evasion(
    forward_logits: LogitFunction,
    clean_image: Tensor,
    config: AttackConfig,
) -> Tensor:
    """Generate a targeted real-class adversarial image.

    The binary detector uses positive logits for ``synthetic`` and negative
    logits for ``real``.  We therefore minimize binary cross-entropy toward
    target label zero.  Every update is projected into the ``L-infinity`` ball
    around the clean image and clipped to the valid pixel range.
    """

    clean = _validated_clean_image(clean_image)
    if config.epsilon == 0.0:
        return clean.detach().clone()

    adversarial = clean.detach().clone()
    if config.method == "pgd" and config.random_start:
        generator = torch.Generator(device=clean.device)
        generator.manual_seed(config.seed)
        noise = torch.empty_like(clean).uniform_(
            -config.epsilon,
            config.epsilon,
            generator=generator,
        )
        adversarial = torch.clamp(clean + noise, 0.0, 1.0)

    lower = torch.clamp(clean - config.epsilon, 0.0, 1.0)
    upper = torch.clamp(clean + config.epsilon, 0.0, 1.0)
    step_size = config.resolved_step_size

    for _ in range(config.steps):
        adversarial = adversarial.detach().requires_grad_(True)
        logits = forward_logits(adversarial).flatten()
        if logits.numel() != adversarial.shape[0]:
            raise ValueError("forward_logits must return one logit per image")
        if not torch.isfinite(logits).all():
            raise ValueError("forward_logits returned a non-finite value")

        target_real = torch.zeros_like(logits)
        target_loss = F.binary_cross_entropy_with_logits(
            logits,
            target_real,
            reduction="sum",
        )
        (gradient,) = torch.autograd.grad(target_loss, adversarial, only_inputs=True)
        if not torch.isfinite(gradient).all():
            raise ValueError("attack gradient contains a non-finite value")

        # Targeted attack: descend the target-class loss.
        adversarial = adversarial - step_size * gradient.sign()
        adversarial = torch.maximum(torch.minimum(adversarial, upper), lower)
        adversarial = torch.clamp(adversarial, 0.0, 1.0)

    return adversarial.detach()


def linf_distance(clean_image: Tensor, adversarial_image: Tensor) -> Tensor:
    """Return the per-image maximum absolute pixel difference."""

    if clean_image.shape != adversarial_image.shape:
        raise ValueError("clean and adversarial tensors must have the same shape")
    if clean_image.ndim == 3:
        clean_image = clean_image.unsqueeze(0)
        adversarial_image = adversarial_image.unsqueeze(0)
    if clean_image.ndim != 4:
        raise ValueError("images must have shape [B, 3, H, W] or [3, H, W]")
    return (clean_image - adversarial_image).abs().flatten(1).amax(dim=1)


def _validated_clean_image(image: Tensor) -> Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("clean_image must have shape [B, 3, H, W] or [3, H, W]")
    if not image.is_floating_point():
        raise TypeError("clean_image must be a floating-point tensor")
    if not torch.isfinite(image).all():
        raise ValueError("clean_image contains a non-finite value")
    if torch.any(image < 0.0) or torch.any(image > 1.0):
        raise ValueError("clean_image values must be in the [0, 1] range")
    return image
