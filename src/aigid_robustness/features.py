"""Classical image features inspired by the previous PixelProfile project."""

from __future__ import annotations

import numpy as np
from PIL import Image


def extract_classical_features(image: Image.Image) -> dict[str, float]:
    """Extract compact RGB, gradient, and frequency-domain descriptors."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = _to_gray(rgb)
    laplacian = _laplacian(gray)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    power = np.abs(spectrum) ** 2
    high_frequency_ratio = _high_frequency_energy_ratio(power)

    features: dict[str, float] = {
        "rgb_r_mean": float(rgb[..., 0].mean()),
        "rgb_g_mean": float(rgb[..., 1].mean()),
        "rgb_b_mean": float(rgb[..., 2].mean()),
        "rgb_r_std": float(rgb[..., 0].std()),
        "rgb_g_std": float(rgb[..., 1].std()),
        "rgb_b_std": float(rgb[..., 2].std()),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "laplacian_variance": float(laplacian.var()),
        "high_frequency_energy_ratio": float(high_frequency_ratio),
    }
    return features


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _laplacian(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="reflect")
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )


def _high_frequency_energy_ratio(power: np.ndarray) -> float:
    height, width = power.shape
    y, x = np.ogrid[:height, :width]
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    radius = np.sqrt((y - center_y) ** 2 + (x - center_x) ** 2)
    cutoff = 0.25 * min(height, width)
    total = float(power.sum())
    if total == 0:
        return 0.0
    return float(power[radius >= cutoff].sum() / total)
