"""Class-symmetric source-image preprocessing for confound controls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PIL import Image

SourcePreprocess = Mapping[str, Any]


def validate_source_preprocess(config: SourcePreprocess | None) -> dict[str, Any] | None:
    """Validate and normalize an optional source preprocessing configuration."""

    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError("source_preprocess must be a JSON object or null")

    normalized = dict(config)
    allowed = {"name", "size", "interpolation"}
    unexpected = sorted(set(normalized) - allowed)
    if unexpected:
        raise ValueError(f"unexpected source_preprocess fields: {unexpected}")
    if normalized.get("name") != "center_square_resize":
        raise ValueError("source_preprocess name must be 'center_square_resize'")
    size = normalized.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("source_preprocess size must be a positive integer")
    if normalized.get("interpolation") != "bicubic":
        raise ValueError("source_preprocess interpolation must be 'bicubic'")
    return {
        "name": "center_square_resize",
        "size": size,
        "interpolation": "bicubic",
    }


def source_preprocess_id(config: SourcePreprocess | None) -> str:
    """Return a stable human-readable identifier for a preprocessing configuration."""

    normalized = validate_source_preprocess(config)
    if normalized is None:
        return "none"
    return f"center_square_resize_{normalized['size']}_bicubic"


def apply_source_preprocess(
    image: Image.Image,
    config: SourcePreprocess | None,
) -> Image.Image:
    """Apply a deterministic center-square crop and bicubic resize in RGB space."""

    normalized = validate_source_preprocess(config)
    rgb = image.convert("RGB")
    if normalized is None:
        return rgb.copy()

    width, height = rgb.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    square = rgb.crop((left, top, left + side, top + side))
    size = int(normalized["size"])
    return square.resize((size, size), Image.Resampling.BICUBIC)
