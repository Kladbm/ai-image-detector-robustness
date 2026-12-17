"""Create a reproducible cross-detector summary for the robustness protocol."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DISPLAY_DETECTORS = {
    "cnndetection_blur_jpg_prob0.5": "CNNDetection",
    "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
    "community_forensics_vit_small_patch16_224": "Community Forensics 224",
}

DISPLAY_CONDITIONS = {
    "clean": "Без оброблення",
    "jpeg_q90": "JPEG Q=90",
    "jpeg_q65": "JPEG Q=65",
    "jpeg_q30": "JPEG Q=30",
    "blur_s1": "Розмиття за Гаусом σ=1",
    "blur_s3": "Розмиття за Гаусом σ=3",
    "blur_s5": "Розмиття за Гаусом σ=5",
    "downscale_112": "Зменшення до 112 пкс",
    "downscale_64": "Зменшення до 64 пкс",
    "crop_0.9": "Центральне кадрування 0,9",
    "crop_0.7": "Центральне кадрування 0,7",
    "downscale_112__jpeg_q65": "Зменшення до 112 пкс + JPEG Q=65",
    "crop_0.7__downscale_112__jpeg_q30": (
        "Кадрування 0,7 + зменшення до 112 пкс + JPEG Q=30"
    ),
}
EXPECTED_METRIC_ROWS = len(DISPLAY_CONDITIONS) * 10


def _signed_roc_auc_delta(row: dict[str, str]) -> float:
    """Return processed ROC-AUC minus clean ROC-AUC for reporting."""

    value = -float(row["roc_auc_degradation"])
    return 0.0 if abs(value) < 5e-13 else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    detector_rows: dict[str, dict[str, dict[str, str]]] = {}
    condition_order: list[str] | None = None

    for path in arguments.metrics:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != EXPECTED_METRIC_ROWS:
            raise RuntimeError(
                f"expected {EXPECTED_METRIC_ROWS} metric rows in {path}, got {len(rows)}"
            )
        detector_ids = {row["detector"] for row in rows}
        if len(detector_ids) != 1:
            raise RuntimeError(f"expected exactly one detector in {path}")
        detector_id = next(iter(detector_ids))
        if detector_id in detector_rows:
            raise RuntimeError(f"duplicate detector {detector_id}")

        macro_rows = [row for row in rows if row["generator"] == "macro"]
        current_order = [row["condition"] for row in macro_rows]
        if len(current_order) != len(set(current_order)):
            raise RuntimeError(f"duplicate macro conditions in {path}")
        if current_order != list(DISPLAY_CONDITIONS):
            raise RuntimeError(f"unexpected condition set or order in {path}")
        for row in macro_rows:
            if row["split"] != "test" or int(row["count"]) != 7200:
                raise RuntimeError(f"unexpected macro test population in {path}")
            checked_values = (
                row["roc_auc"],
                row["roc_auc_degradation"],
                row["balanced_accuracy"],
                row["f1"],
            )
            if not all(math.isfinite(float(value)) for value in checked_values):
                raise RuntimeError(f"non-finite macro metric in {path}")
        if condition_order is None:
            condition_order = current_order
        elif current_order != condition_order:
            raise RuntimeError("detector metric files have different condition rows")
        detector_rows[detector_id] = {row["condition"]: row for row in macro_rows}

    if condition_order is None or len(detector_rows) < 2:
        raise RuntimeError("at least two detector metric files are required")

    _write_markdown(arguments.markdown, detector_rows, condition_order)
    _write_figure(arguments.figure, detector_rows, condition_order)
    print(f"wrote comparison to {arguments.markdown.resolve()}")
    print(f"wrote figure to {arguments.figure.resolve()}")
    return 0


def _write_markdown(
    path: Path,
    detector_rows: dict[str, dict[str, dict[str, str]]],
    condition_order: list[str],
) -> None:
    detector_ids = list(detector_rows)
    header = ["Умова"]
    for detector_id in detector_ids:
        name = DISPLAY_DETECTORS.get(detector_id, detector_id)
        header.extend([f"{name} ROC-AUC", f"{name} ΔROC-AUC"])
    lines = [
        "# Порівняння стійкості до післяоброблення",
        "",
        (
            "Значення наведено як макроусереднення за вісьмома генераторами. "
            "ΔROC-AUC = ROC-AUC після оброблення − ROC-AUC на вихідних даних: "
            "від'ємне значення означає зниження, додатне — зростання."
        ),
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---", *(["---:"] * (len(header) - 1))]) + " |",
    ]
    for condition in condition_order:
        values = [DISPLAY_CONDITIONS.get(condition, condition)]
        for detector_id in detector_ids:
            row = detector_rows[detector_id][condition]
            values.extend(
                [
                    f"{float(row['roc_auc']):.4f}",
                    f"{_signed_roc_auc_delta(row):+.4f}",
                ]
            )
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(["", "## Метрики за порогом, зафіксованим на вихідних даних", ""])
    threshold_header = ["Умова"]
    for detector_id in detector_ids:
        name = DISPLAY_DETECTORS.get(detector_id, detector_id)
        threshold_header.extend([f"{name} збалансована точність", f"{name} F1"])
    lines.extend(
        [
            "| " + " | ".join(threshold_header) + " |",
            "| "
            + " | ".join(["---", *(["---:"] * (len(threshold_header) - 1))])
            + " |",
        ]
    )
    for condition in condition_order:
        values = [DISPLAY_CONDITIONS.get(condition, condition)]
        for detector_id in detector_ids:
            row = detector_rows[detector_id][condition]
            values.extend(
                [
                    f"{float(row['balanced_accuracy']):.4f}",
                    f"{float(row['f1']):.4f}",
                ]
            )
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(["", "## Автоматична перевірка крайніх значень", ""])
    for detector_id in detector_ids:
        rows = detector_rows[detector_id]
        processed_conditions = [item for item in condition_order if item != "clean"]
        lowest_delta = max(
            processed_conditions,
            key=lambda item: float(rows[item]["roc_auc_degradation"]),
        )
        lowest_balanced_accuracy = min(
            processed_conditions,
            key=lambda item: float(rows[item]["balanced_accuracy"]),
        )
        improved_count = sum(
            float(rows[item]["roc_auc_degradation"]) < 0 for item in processed_conditions
        )
        name = DISPLAY_DETECTORS.get(detector_id, detector_id)
        lines.append(
            f"- {name}: найменше ΔROC-AUC "
            f"{_signed_roc_auc_delta(rows[lowest_delta]):+.4f} за умови "
            f"{DISPLAY_CONDITIONS.get(lowest_delta, lowest_delta)}; "
            f"мінімальна збалансована точність "
            f"{float(rows[lowest_balanced_accuracy]['balanced_accuracy']):.4f} за умови "
            f"{DISPLAY_CONDITIONS.get(lowest_balanced_accuracy, lowest_balanced_accuracy)}; "
            f"ROC-AUC покращився у {improved_count} з {len(processed_conditions)} умов."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_figure(
    path: Path,
    detector_rows: dict[str, dict[str, dict[str, str]]],
    condition_order: list[str],
) -> None:
    positions = np.arange(len(condition_order))
    labels = [DISPLAY_CONDITIONS.get(item, item) for item in condition_order]
    figure, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)

    for detector_id, rows in detector_rows.items():
        name = DISPLAY_DETECTORS.get(detector_id, detector_id)
        axes[0].plot(
            positions,
            [float(rows[condition]["roc_auc"]) for condition in condition_order],
            marker="o",
            linewidth=2,
            label=name,
        )
        axes[1].plot(
            positions,
            [float(rows[condition]["balanced_accuracy"]) for condition in condition_order],
            marker="o",
            linewidth=2,
            label=name,
        )

    for axis, ylabel in zip(
        axes,
        ["Макроусереднена ROC-AUC", "Макроусереднена збалансована точність"],
        strict=True,
    ):
        axis.axhline(0.5, color="#a33a32", linestyle="--", linewidth=1.2)
        axis.set_ylim(0.0, 1.02)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")

    axes[0].set_title("Стійкість детекторів до післяоброблення")
    axes[1].set_xticks(positions, labels, rotation=32, ha="right")
    axes[1].set_xlabel("Умова")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
