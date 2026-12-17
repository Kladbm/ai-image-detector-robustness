"""Plot per-generator clean-baseline metrics from a benchmark CSV file."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

DISPLAY_NAMES = {
    "dalle2": "DALL-E 2",
    "dalle3": "DALL-E 3",
    "glide": "GLIDE",
    "midjourney-v5": "Midjourney v5",
    "stable-diffusion-1-3": "Stable Diffusion 1.3",
    "stable-diffusion-1-4": "Stable Diffusion 1.4",
    "stable-diffusion-2": "Stable Diffusion 2",
    "stable-diffusion-xl": "Stable Diffusion XL",
}
DETECTOR_NAMES = {
    "cnndetection_blur_jpg_prob0.5": "CNNDetection",
    "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
    "community_forensics_vit_small_patch16_224": "Community Forensics 224",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    with arguments.metrics.open(encoding="utf-8", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["generator"] not in {"all", "macro"}
        ]
    if not rows:
        raise RuntimeError("metrics file has no per-generator rows")
    detector_ids = {row["detector"] for row in rows}
    if len(detector_ids) != 1:
        raise RuntimeError("metrics file must contain exactly one detector")
    detector_id = next(iter(detector_ids))

    labels = [DISPLAY_NAMES.get(row["generator"], row["generator"]) for row in rows]
    roc_auc = [float(row["roc_auc"]) for row in rows]
    balanced_accuracy = [float(row["balanced_accuracy"]) for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for axis, values, title in zip(
        axes,
        (roc_auc, balanced_accuracy),
        ("ROC-AUC", "Збалансована точність"),
        strict=True,
    ):
        bars = axis.barh(labels, values, color="#3268a8")
        axis.axvline(0.5, color="#a33a32", linestyle="--", linewidth=1.2)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel(title)
        axis.grid(axis="x", alpha=0.25)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    axes[0].invert_yaxis()
    detector_name = DETECTOR_NAMES.get(detector_id, detector_id)
    figure.suptitle(f"{detector_name}: clean baseline за генераторами (FP32)")
    figure.tight_layout()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote figure to {arguments.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
