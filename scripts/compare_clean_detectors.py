"""Create a compact comparison table and ROC-AUC figure for clean baselines."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DISPLAY_GENERATORS = {
    "all": "all",
    "dalle2": "DALL-E 2",
    "dalle3": "DALL-E 3",
    "glide": "GLIDE",
    "midjourney-v5": "Midjourney v5",
    "stable-diffusion-1-3": "Stable Diffusion 1.3",
    "stable-diffusion-1-4": "Stable Diffusion 1.4",
    "stable-diffusion-2": "Stable Diffusion 2",
    "stable-diffusion-xl": "Stable Diffusion XL",
    "macro": "macro",
}
DISPLAY_DETECTORS = {
    "cnndetection_blur_jpg_prob0.5": "CNNDetection",
    "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
    "community_forensics_vit_small_patch16_224": "Community Forensics 224",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    detector_rows: dict[str, dict[str, dict[str, str]]] = {}
    generator_order: list[str] | None = None
    for path in arguments.metrics:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        detector_ids = {row["detector"] for row in rows}
        if len(detector_ids) != 1:
            raise RuntimeError(f"expected one detector in {path}")
        detector_id = next(iter(detector_ids))
        by_generator = {row["generator"]: row for row in rows if row["condition"] == "clean"}
        current_order = [row["generator"] for row in rows if row["condition"] == "clean"]
        if generator_order is None:
            generator_order = current_order
        elif current_order != generator_order:
            raise RuntimeError("detector metric files have different generator rows")
        detector_rows[detector_id] = by_generator
    if generator_order is None or len(detector_rows) < 2:
        raise RuntimeError("at least two detector metric files are required")

    _write_markdown(arguments.markdown, detector_rows, generator_order)
    _write_figure(arguments.figure, detector_rows, generator_order)
    print(f"wrote comparison to {arguments.markdown.resolve()}")
    print(f"wrote figure to {arguments.figure.resolve()}")
    return 0


def _write_markdown(
    path: Path,
    detector_rows: dict[str, dict[str, dict[str, str]]],
    generator_order: list[str],
) -> None:
    detector_ids = list(detector_rows)
    header = ["Генератор"]
    for detector_id in detector_ids:
        name = DISPLAY_DETECTORS.get(detector_id, detector_id)
        header.extend([f"{name} ROC-AUC", f"{name} Bal. acc.", f"{name} F1"])
    lines = [
        "# Порівняння clean baseline",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---", *(["---:"] * (len(header) - 1))]) + " |",
    ]
    for generator in generator_order:
        values = [DISPLAY_GENERATORS.get(generator, generator)]
        for detector_id in detector_ids:
            row = detector_rows[detector_id][generator]
            values.extend(
                [
                    f"{float(row['roc_auc']):.4f}",
                    f"{float(row['balanced_accuracy']):.4f}",
                    f"{float(row['f1']):.4f}",
                ]
            )
        lines.append("| " + " | ".join(values) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_figure(
    path: Path,
    detector_rows: dict[str, dict[str, dict[str, str]]],
    generator_order: list[str],
) -> None:
    generators = [generator for generator in generator_order if generator not in {"all", "macro"}]
    positions = np.arange(len(generators))
    detector_ids = list(detector_rows)
    width = 0.8 / len(detector_ids)
    figure, axis = plt.subplots(figsize=(14, 6))
    for index, detector_id in enumerate(detector_ids):
        values = [float(detector_rows[detector_id][generator]["roc_auc"]) for generator in generators]
        offset = (index - (len(detector_ids) - 1) / 2) * width
        bars = axis.bar(
            positions + offset,
            values,
            width,
            label=DISPLAY_DETECTORS.get(detector_id, detector_id),
        )
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, rotation=90)
    axis.axhline(0.5, color="#a33a32", linestyle="--", linewidth=1.2)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("ROC-AUC")
    axis.set_xticks(positions, [DISPLAY_GENERATORS.get(item, item) for item in generators])
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axis.set_title("Порівняння clean baseline за генераторами (FP32)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
