"""Diagnose black padding after small-image UFD downscale conditions.

The original robustness outputs remain immutable. This script evaluates a
separate diagnostic branch that first applies the original downscale and then
upsamples the short side to 224 before the unchanged UniversalFakeDetect
CenterCrop(224) preprocessing.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image

from aigid_robustness.adapters.universalfakedetect import UniversalFakeDetectAdapter
from aigid_robustness.manifest import file_sha256, load_manifest
from aigid_robustness.metrics import BinaryMetrics, compute_binary_metrics
from aigid_robustness.transforms import apply_condition

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "universalfakedetect_downscale_padding_control.json"


@dataclass(frozen=True, slots=True)
class ControlScore:
    image_id: str
    path: str
    label: int
    generator: str
    split: str
    dataset: str
    original_condition: str
    control_condition: str
    original_width: int
    original_height: int
    downscaled_width: int
    downscaled_height: int
    control_width: int
    control_height: int
    geometric_padding_fraction: float
    original_padded_score: float
    control_no_padding_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def upscale_short_side(image: Image.Image, short_side: int) -> Image.Image:
    width, height = image.size
    scale = short_side / min(width, height)
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(target, Image.Resampling.BICUBIC)


def geometric_padding_fraction(width: int, height: int, crop_size: int) -> float:
    content_width = min(width, crop_size)
    content_height = min(height, crop_size)
    return 1.0 - (content_width * content_height) / float(crop_size * crop_size)


def read_original_scores(
    path: Path,
    *,
    split: str,
    expected_conditions: set[str],
) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split or row["condition"] not in expected_conditions:
                continue
            key = (row["image_id"], row["condition"])
            if key in scores:
                raise RuntimeError(f"duplicate original score: {key}")
            scores[key] = float(row["score"])
    return scores


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_dict(metrics: BinaryMetrics) -> dict[str, int | float]:
    return asdict(metrics)


def mean_metrics(metrics: list[BinaryMetrics]) -> dict[str, float]:
    names = (
        "roc_auc",
        "average_precision",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
        "tpr_at_fpr_5_percent",
    )
    return {
        name: float(np.mean([float(getattr(item, name)) for item in metrics]))
        for name in names
    }


def evaluate_condition(
    records: list[ControlScore],
    *,
    threshold: float,
    score_field: str,
) -> dict[str, BinaryMetrics | dict[str, float]]:
    labels = [record.label for record in records]
    scores = [float(getattr(record, score_field)) for record in records]
    result: dict[str, BinaryMetrics | dict[str, float]] = {
        "all": compute_binary_metrics(labels, scores, threshold=threshold)
    }
    real = [record for record in records if record.label == 0]
    generator_metrics: list[BinaryMetrics] = []
    for generator in sorted({record.generator for record in records if record.label == 1}):
        subset = [*real, *[record for record in records if record.generator == generator]]
        metrics = compute_binary_metrics(
            (record.label for record in subset),
            (float(getattr(record, score_field)) for record in subset),
            threshold=threshold,
        )
        result[generator] = metrics
        generator_metrics.append(metrics)
    result["macro"] = mean_metrics(generator_metrics)
    return result


def comparison_rows(
    records: list[ControlScore],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_condition: dict[str, list[ControlScore]] = defaultdict(list)
    for record in records:
        by_condition[record.original_condition].append(record)
    for condition, condition_records in by_condition.items():
        original = evaluate_condition(
            condition_records,
            threshold=threshold,
            score_field="original_padded_score",
        )
        control = evaluate_condition(
            condition_records,
            threshold=threshold,
            score_field="control_no_padding_score",
        )
        for group in ["all", "macro", *sorted(key for key in original if key not in {"all", "macro"})]:
            left = original[group]
            right = control[group]
            left_values = metric_dict(left) if isinstance(left, BinaryMetrics) else left
            right_values = metric_dict(right) if isinstance(right, BinaryMetrics) else right
            row: dict[str, Any] = {
                "condition": condition,
                "group": group,
                "count": len(condition_records) if group in {"all", "macro"} else int(left_values["count"]),
                "threshold": threshold,
            }
            for name in (
                "roc_auc",
                "average_precision",
                "balanced_accuracy",
                "f1",
                "false_positive_rate",
                "false_negative_rate",
            ):
                original_value = float(left_values[name])
                control_value = float(right_values[name])
                row[f"original_padded_{name}"] = original_value
                row[f"control_no_padding_{name}"] = control_value
                row[f"control_minus_original_{name}"] = control_value - original_value
            rows.append(row)
    return rows


def geometry_rows(records: list[ControlScore]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition in sorted({record.original_condition for record in records}):
        condition_records = [record for record in records if record.original_condition == condition]
        for group in ("all", "real", "synthetic"):
            subset = condition_records
            if group == "real":
                subset = [record for record in subset if record.label == 0]
            elif group == "synthetic":
                subset = [record for record in subset if record.label == 1]
            values = np.asarray(
                [record.geometric_padding_fraction for record in subset],
                dtype=np.float64,
            )
            both_small = sum(
                record.downscaled_width < 224 and record.downscaled_height < 224
                for record in subset
            )
            rows.append(
                {
                    "condition": condition,
                    "group": group,
                    "count": len(subset),
                    "both_dimensions_below_224": both_small,
                    "mean_padding_fraction": float(values.mean()),
                    "median_padding_fraction": float(np.median(values)),
                    "min_padding_fraction": float(values.min()),
                    "max_padding_fraction": float(values.max()),
                }
            )
    return rows


def write_report(
    path: Path,
    comparison: list[dict[str, Any]],
    geometry: list[dict[str, Any]],
) -> None:
    macro = {row["condition"]: row for row in comparison if row["group"] == "macro"}
    overall_geometry = {row["condition"]: row for row in geometry if row["group"] == "all"}
    lines = [
        "# UniversalFakeDetect downscale padding control",
        "",
        "The original robustness outputs were not modified. The control keeps the downscaled image content, bicubically upsamples its short side to 224, and then uses the unchanged UniversalFakeDetect CenterCrop(224) preprocessing.",
        "",
        "| Condition | Mean black padding | Original macro ROC-AUC | No-padding control macro ROC-AUC | Difference |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for condition in ("downscale_112", "downscale_64"):
        metric = macro[condition]
        padding = overall_geometry[condition]["mean_padding_fraction"]
        lines.append(
            f"| {condition} | {padding:.4f} | "
            f"{metric['original_padded_roc_auc']:.4f} | "
            f"{metric['control_no_padding_roc_auc']:.4f} | "
            f"{metric['control_minus_original_roc_auc']:+.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_json(config_path)
    manifest_path = resolve_path(config["manifest"])
    original_scores_path = resolve_path(config["original_scores"])
    original_metadata_path = resolve_path(config["original_metadata"])
    checkpoint_path = resolve_path(config["checkpoint"])
    backbone_path = resolve_path(config["backbone_checkpoint"])
    output_dir = resolve_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_json(original_metadata_path)
    threshold = float(metadata["threshold"])
    evaluation_split = str(config["evaluation_split"])
    crop_size = int(config["crop_size"])
    conditions = list(config["conditions"])
    original_condition_ids = {str(item["original_condition"]) for item in conditions}

    rows = [row for row in load_manifest(manifest_path) if row.split == evaluation_split]
    original_scores = read_original_scores(
        original_scores_path,
        split=evaluation_split,
        expected_conditions=original_condition_ids,
    )
    expected_original_count = len(rows) * len(conditions)
    if len(original_scores) != expected_original_count:
        raise RuntimeError(
            f"expected {expected_original_count} original scores, got {len(original_scores)}"
        )

    detector = UniversalFakeDetectAdapter(
        checkpoint_path,
        backbone_path,
        device=str(config["device"]),
        use_amp=bool(config["use_amp"]),
    )
    started = time.perf_counter()
    control_scores: list[ControlScore] = []
    detector_batch_size = 52
    batch_size = max(1, detector_batch_size // len(conditions))
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        transformed: list[Image.Image] = []
        details: list[
            tuple[Any, dict[str, Any], tuple[int, int], tuple[int, int], tuple[int, int], float]
        ] = []
        for row in batch_rows:
            with Image.open(row.path) as source:
                source_rgb = source.convert("RGB")
                original_size = source_rgb.size
                for condition in conditions:
                    short_side = int(condition["short_side"])
                    downscaled = apply_condition(
                        source_rgb,
                        {"name": "downscale", "short_side": short_side},
                    )
                    downscaled_size = downscaled.size
                    control = upscale_short_side(downscaled, crop_size)
                    padding = geometric_padding_fraction(*downscaled_size, crop_size)
                    downscaled.close()
                    transformed.append(control)
                    details.append(
                        (row, condition, original_size, downscaled_size, control.size, padding)
                    )
                source_rgb.close()
        scores = detector.score_many(transformed, batch_size=detector_batch_size)
        if len(scores) != len(details):
            raise RuntimeError("unexpected score count")
        for (row, condition, original_size, downscaled_size, control_size, padding), score in zip(
            details,
            scores,
            strict=True,
        ):
            condition_id = str(condition["original_condition"])
            control_scores.append(
                ControlScore(
                    image_id=row.image_id,
                    path=str(row.path),
                    label=row.label,
                    generator=row.generator,
                    split=row.split,
                    dataset=row.dataset,
                    original_condition=condition_id,
                    control_condition=str(condition["control_condition"]),
                    original_width=original_size[0],
                    original_height=original_size[1],
                    downscaled_width=downscaled_size[0],
                    downscaled_height=downscaled_size[1],
                    control_width=control_size[0],
                    control_height=control_size[1],
                    geometric_padding_fraction=padding,
                    original_padded_score=original_scores[(row.image_id, condition_id)],
                    control_no_padding_score=float(score),
                )
            )
        for image in transformed:
            image.close()
        completed = min(start + len(batch_rows), len(rows))
        if completed % 260 == 0 or completed == len(rows):
            print(f"processed {completed}/{len(rows)} images", flush=True)

    if len(control_scores) != expected_original_count:
        raise RuntimeError("control score count mismatch")
    comparison = comparison_rows(control_scores, threshold=threshold)
    geometry = geometry_rows(control_scores)

    score_path = output_dir / "scores.csv"
    comparison_path = output_dir / "comparison.csv"
    geometry_path = output_dir / "padding_geometry.csv"
    report_path = output_dir / "report.md"
    write_csv(score_path, [asdict(record) for record in control_scores])
    write_csv(comparison_path, comparison)
    write_csv(geometry_path, geometry)
    write_report(report_path, comparison, geometry)

    output_metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "protocol_id": config["protocol_id"],
        "diagnostic_only": True,
        "original_results_replaced": False,
        "evaluation_split": evaluation_split,
        "image_count": len(rows),
        "condition_count": len(conditions),
        "score_count": len(control_scores),
        "threshold": threshold,
        "device": str(config["device"]),
        "automatic_mixed_precision": bool(config["use_amp"]),
        "runtime_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "inputs": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in (
                config_path,
                manifest_path,
                original_scores_path,
                original_metadata_path,
                checkpoint_path,
                backbone_path,
            )
        },
        "outputs": {
            path.name: file_sha256(path)
            for path in (score_path, comparison_path, geometry_path, report_path)
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(output_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output_metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
