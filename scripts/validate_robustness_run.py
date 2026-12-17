"""Validate the structural integrity of one completed robustness run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

EXPECTED_CONDITIONS = (
    "clean",
    "jpeg_q90",
    "jpeg_q65",
    "jpeg_q30",
    "blur_s1",
    "blur_s3",
    "blur_s5",
    "downscale_112",
    "downscale_64",
    "crop_0.9",
    "crop_0.7",
    "downscale_112__jpeg_q65",
    "crop_0.7__downscale_112__jpeg_q30",
)
EXPECTED_SCORE_COUNT = 117_000
EXPECTED_METRIC_COUNT = 130


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    arguments = parser.parse_args()
    run_directory = arguments.run_directory.resolve()

    scores = _read_csv(run_directory / "scores.csv")
    metrics = _read_csv(run_directory / "metrics.csv")
    metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))

    if len(scores) != EXPECTED_SCORE_COUNT:
        raise RuntimeError(f"expected {EXPECTED_SCORE_COUNT} scores, got {len(scores)}")
    score_keys = {(row["image_id"], row["condition"]) for row in scores}
    if len(score_keys) != len(scores):
        raise RuntimeError("duplicate (image_id, condition) score keys")
    condition_counts = Counter(row["condition"] for row in scores)
    expected_counts = {condition: 9_000 for condition in EXPECTED_CONDITIONS}
    if dict(condition_counts) != expected_counts:
        raise RuntimeError(f"unexpected condition counts: {dict(condition_counts)}")
    if not all(math.isfinite(float(row["score"])) for row in scores):
        raise RuntimeError("scores contain NaN or infinity")
    split_counts = Counter(row["split"] for row in scores)
    if split_counts != {"validation": 23_400, "test": 93_600}:
        raise RuntimeError(f"unexpected split counts: {dict(split_counts)}")

    if len(metrics) != EXPECTED_METRIC_COUNT:
        raise RuntimeError(f"expected {EXPECTED_METRIC_COUNT} metrics, got {len(metrics)}")
    metric_condition_counts = Counter(row["condition"] for row in metrics)
    if metric_condition_counts != {condition: 10 for condition in EXPECTED_CONDITIONS}:
        raise RuntimeError("unexpected metric condition counts")
    metric_fields = (
        "roc_auc",
        "average_precision",
        "balanced_accuracy",
        "f1",
        "roc_auc_degradation",
    )
    if not all(
        math.isfinite(float(row[field])) for row in metrics for field in metric_fields
    ):
        raise RuntimeError("metrics contain NaN or infinity")

    if int(metadata["record_count"]) != EXPECTED_SCORE_COUNT:
        raise RuntimeError("metadata record_count does not match scores")
    if int(metadata["evaluation_count"]) != EXPECTED_METRIC_COUNT:
        raise RuntimeError("metadata evaluation_count does not match metrics")
    if int(metadata["dataset_image_count"]) != 9_000:
        raise RuntimeError("metadata dataset_image_count is not 9000")

    summary = {
        "run": str(run_directory),
        "detector": metadata["detector"],
        "automatic_mixed_precision": metadata["automatic_mixed_precision"],
        "threshold": metadata["threshold"],
        "scores": len(scores),
        "metrics": len(metrics),
        "condition_counts": dict(condition_counts),
        "all_values_finite": True,
        "manifest_sha256": metadata["manifest_sha256"],
        "dataset_sha256": metadata["dataset_sha256"],
        "protocol_sha256": metadata["protocol_sha256"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    raise SystemExit(main())
