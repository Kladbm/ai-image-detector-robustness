"""Render benchmark metrics as a thesis-ready Markdown table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = (
    ("condition", "Умова"),
    ("generator", "Генератор"),
    ("count", "N"),
    ("roc_auc", "ROC-AUC"),
    ("average_precision", "AP"),
    ("balanced_accuracy", "Bal. acc."),
    ("f1", "F1"),
    ("false_positive_rate", "FPR"),
    ("false_negative_rate", "FNR"),
    ("tpr_at_fpr_5_percent", "TPR@5%FPR"),
    ("roc_auc_degradation", "Погіршення ROC-AUC"),
    ("balanced_accuracy_degradation", "Погіршення Bal. acc."),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    metrics_path = arguments.metrics.resolve()
    output_path = arguments.output.resolve()
    with metrics_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("metrics CSV is empty")
    missing = [field for field, _ in COLUMNS if field not in rows[0]]
    if missing:
        raise ValueError(f"metrics CSV is missing columns: {missing}")

    metadata_path = metrics_path.with_name("metadata.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    )
    lines = ["# Таблиця результатів", ""]
    if metadata.get("allow_smoke_leakage"):
        lines.extend(
            [
                (
                    "> **Технічний smoke-test. Не використовувати як науковий "
                    "результат:** у метаданих дозволено перетин validation/test."
                ),
                "",
            ]
        )
    lines.extend(
        [
            f"Детектор: `{rows[0].get('detector', 'unknown')}`.",
            "",
            "| " + " | ".join(title for _, title in COLUMNS) + " |",
            "| " + " | ".join("---" for _ in COLUMNS) + " |",
        ]
    )
    for row in rows:
        lines.append(
            "| " + " | ".join(_format_cell(field, row[field]) for field, _ in COLUMNS) + " |"
        )
    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {output_path}")
    return 0


def _format_cell(field: str, value: str) -> str:
    if field in {"condition", "generator", "count"}:
        return value
    return f"{float(value):.4f}"


if __name__ == "__main__":
    sys.exit(main())
