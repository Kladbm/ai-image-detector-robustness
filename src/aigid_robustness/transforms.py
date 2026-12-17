"""Deterministic, model-independent image corruption protocol."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from typing import Any

from PIL import Image, ImageFilter

Condition = Mapping[str, Any]


def condition_id(condition: Condition) -> str:
    """Return a stable human-readable identifier for a protocol condition."""

    name = str(condition.get("name", "")).strip()
    if name == "clean":
        return "clean"
    if name == "jpeg":
        return f"jpeg_q{int(condition['quality'])}"
    if name == "gaussian_blur":
        return f"blur_s{float(condition['sigma']):g}"
    if name == "downscale":
        return f"downscale_{int(condition['short_side'])}"
    if name == "center_crop":
        return f"crop_{float(condition['fraction']):g}"
    if name == "chain":
        steps = condition.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("A chain condition requires a non-empty steps list")
        return "__".join(condition_id(step) for step in steps)
    raise ValueError(f"Unsupported condition: {name!r}")


def apply_condition(image: Image.Image, condition: Condition) -> Image.Image:
    """Apply one condition while preserving the input image object."""

    working = image.convert("RGB")
    name = str(condition.get("name", "")).strip()

    if name == "clean":
        return working.copy()
    if name == "jpeg":
        return _jpeg_roundtrip(working, int(condition["quality"]))
    if name == "gaussian_blur":
        sigma = float(condition["sigma"])
        if sigma < 0:
            raise ValueError("Gaussian blur sigma must be non-negative")
        return working.filter(ImageFilter.GaussianBlur(radius=sigma))
    if name == "downscale":
        return _downscale(working, int(condition["short_side"]))
    if name == "center_crop":
        return _center_crop(working, float(condition["fraction"]))
    if name == "chain":
        steps = condition.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("A chain condition requires a non-empty steps list")
        for step in steps:
            working = apply_condition(working, step)
        return working
    raise ValueError(f"Unsupported condition: {name!r}")


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    if quality < 1 or quality > 100:
        raise ValueError("JPEG quality must be in [1, 100]")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=2, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def _downscale(image: Image.Image, short_side: int) -> Image.Image:
    if short_side < 1:
        raise ValueError("short_side must be positive")
    width, height = image.size
    scale = short_side / min(width, height)
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    if target[0] >= width and target[1] >= height:
        return image.copy()
    return image.resize(target, Image.Resampling.BICUBIC)


def _center_crop(image: Image.Image, fraction: float) -> Image.Image:
    if fraction <= 0 or fraction > 1:
        raise ValueError("Crop fraction must be in (0, 1]")
    width, height = image.size
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))
