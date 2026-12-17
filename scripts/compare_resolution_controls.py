"""Validate and summarize the fixed 256/512-pixel resolution controls."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    model: str
    size: int
    directory: Path


RUNS = [
    Run("CNNDetection", 256, Path("outputs/cnndetection-resolution-control-256-fp32")),
    Run("CNNDetection", 512, Path("outputs/cnndetection-resolution-control-512-fp32")),
    Run(
        "UniversalFakeDetect",
        256,
        Path("outputs/universalfakedetect-resolution-control-256-fp32"),
    ),
    Run(
        "UniversalFakeDetect",
        512,
        Path("outputs/universalfakedetect-resolution-control-512-fp32"),
    ),
    Run(
        "Community Forensics 224",
        256,
        Path("outputs/community-forensics-224-resolution-control-256-fp32"),
    ),
    Run(
        "Community Forensics 224",
        512,
        Path("outputs/community-forensics-224-resolution-control-512-fp32"),
    ),
]


def load_macro(run: Run) -> dict[str, str | int]:
    metadata = json.loads((run.directory / "metadata.json").read_text(encoding="utf-8"))
    expected_id = f"center_square_resize_{run.size}_bicubic"
    if metadata.get("source_preprocess_id") != expected_id:
        raise ValueError(f"unexpected preprocessing for {run.directory}")
    if metadata.get("automatic_mixed_precision") is not False:
        raise ValueError(f"resolution control must use FP32: {run.directory}")
    if int(metadata.get("dataset_image_count", -1)) != 9000:
        raise ValueError(f"incomplete dataset: {run.directory}")

    with (run.directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row for row in rows if row["condition"] == "clean" and row["generator"] == "macro"
    ]
    if len(selected) != 1:
        raise ValueError(f"expected one clean macro row: {run.directory}")
    row = selected[0]
    return {
        "model": run.model,
        "source_size": run.size,
        "threshold": row["threshold"],
        "roc_auc": row["roc_auc"],
        "average_precision": row["average_precision"],
        "balanced_accuracy": row["balanced_accuracy"],
        "f1": row["f1"],
        "output_directory": str(run.directory),
    }


def main() -> int:
    rows = [load_macro(run) for run in RUNS]
    destination = Path("outputs/resolution-control-comparison.csv")
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown = [
        "# Контроль вихідної роздільної здатності",
        "",
        (
            "Для обох класів застосовано центральне квадратне кадрування і бікубічне "
            "масштабування до фіксованого розміру. Кожен поріг повторно відкалібровано "
            "на відповідній validation-частині; test-частина не використовувалася для вибору."
        ),
        "",
        "| Модель | Розмір | ROC-AUC | AP | Balanced accuracy | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['model']} | {row['source_size']}×{row['source_size']} | "
            f"{float(row['roc_auc']):.4f} | {float(row['average_precision']):.4f} | "
            f"{float(row['balanced_accuracy']):.4f} | {float(row['f1']):.4f} |"
        )
    markdown.extend(
        [
            "",
            (
                "Цей контроль усуває лише пряму відмінність масштабу на вході. Він не "
                "вирівнює джерела даних, семантичний зміст, aspect ratio до кадрування або "
                "історію попереднього оброблення."
            ),
            "",
        ]
    )
    Path("outputs/resolution-control-comparison.md").write_text(
        "\n".join(markdown), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
