"""Compare two benchmark runs, for example FP32 and AMP audit outputs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path, help="first benchmark output directory")
    parser.add_argument("second", type=Path, help="second benchmark output directory")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    first = arguments.first.resolve()
    second = arguments.second.resolve()
    first_metadata = _load_json(first / "metadata.json")
    second_metadata = _load_json(second / "metadata.json")
    first_scores = _load_indexed_csv(first / "scores.csv", ("image_id", "condition"))
    second_scores = _load_indexed_csv(second / "scores.csv", ("image_id", "condition"))
    _require_same_keys(first_scores, second_scores, "score")

    differences = [
        abs(float(first_scores[key]["score"]) - float(second_scores[key]["score"]))
        for key in first_scores
    ]
    first_threshold = float(first_metadata["threshold"])
    second_threshold = float(second_metadata["threshold"])
    test_keys = [key for key, row in first_scores.items() if row["split"] == "test"]
    disagreements = sum(
        (float(first_scores[key]["score"]) >= first_threshold)
        != (float(second_scores[key]["score"]) >= second_threshold)
        for key in test_keys
    )

    first_metrics = _load_indexed_csv(first / "metrics.csv", ("condition", "generator", "split"))
    second_metrics = _load_indexed_csv(second / "metrics.csv", ("condition", "generator", "split"))
    _require_same_keys(first_metrics, second_metrics, "metric")
    metric_fields = ("roc_auc", "average_precision", "balanced_accuracy", "f1")
    maximum_metric_differences = {
        field: max(
            abs(float(first_metrics[key][field]) - float(second_metrics[key][field]))
            for key in first_metrics
        )
        for field in metric_fields
    }

    summary = {
        "first": str(first),
        "second": str(second),
        "score_count": len(differences),
        "maximum_absolute_score_difference": max(differences),
        "mean_absolute_score_difference": statistics.fmean(differences),
        "first_threshold": first_threshold,
        "second_threshold": second_threshold,
        "test_decision_count": len(test_keys),
        "test_decision_disagreements": disagreements,
        "maximum_metric_differences": maximum_metric_differences,
    }
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if arguments.output is not None:
        output = arguments.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(f"wrote comparison to {output}")
    print(rendered, end="")
    return 0


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_indexed_csv(
    path: Path, key_fields: tuple[str, ...]
) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[field] for field in key_fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate comparison keys in {path}")
    return result


def _require_same_keys(
    first: dict[tuple[str, ...], object],
    second: dict[tuple[str, ...], object],
    label: str,
) -> None:
    if set(first) != set(second):
        raise ValueError(f"{label} keys differ between runs")


if __name__ == "__main__":
    sys.exit(main())
