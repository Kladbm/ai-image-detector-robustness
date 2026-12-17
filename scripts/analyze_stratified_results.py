"""Validate and summarize detector results by generator and source resolution."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    detector: str
    slug: str
    label: str
    short_label: str
    clean_directory: str
    robustness_directory: str


@dataclass(frozen=True)
class ResolutionBand:
    key: str
    label: str
    lower_pixels: int | None
    upper_pixels: int | None


MODELS = (
    ModelSpec(
        detector="cnndetection_blur_jpg_prob0.5",
        slug="cnndetection",
        label="CNNDetection",
        short_label="CNN",
        clean_directory="cnndetection-synthbuster-clean-fp32",
        robustness_directory="cnndetection-synthbuster-robustness-fp32",
    ),
    ModelSpec(
        detector="universalfakedetect_clip_vitl14",
        slug="universalfakedetect",
        label="UniversalFakeDetect",
        short_label="UFD",
        clean_directory="universalfakedetect-synthbuster-clean-fp32",
        robustness_directory="universalfakedetect-synthbuster-robustness-amp",
    ),
    ModelSpec(
        detector="community_forensics_vit_small_patch16_224",
        slug="community-forensics-224",
        label="Community Forensics 224",
        short_label="CF",
        clean_directory="community-forensics-224-synthbuster-clean-fp32",
        robustness_directory="community-forensics-224-synthbuster-robustness-fp32",
    ),
)

GENERATORS = (
    "dalle2",
    "dalle3",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
)

VARIABLE_RESOLUTION_GENERATORS = (
    "dalle3",
    "midjourney-v5",
    "stable-diffusion-2",
    "stable-diffusion-xl",
)

GENERATOR_LABELS = {
    "dalle2": "DALL-E 2",
    "dalle3": "DALL-E 3",
    "glide": "GLIDE",
    "midjourney-v5": "Midjourney v5",
    "stable-diffusion-1-3": "SD 1.3",
    "stable-diffusion-1-4": "SD 1.4",
    "stable-diffusion-2": "SD 2",
    "stable-diffusion-xl": "SDXL",
}

RESOLUTION_BANDS = (
    ResolutionBand("lt_0_15mp", "<0.15 MP", None, 150_000),
    ResolutionBand("0_15_0_50mp", "0.15–0.50 MP", 150_000, 500_001),
    ResolutionBand("0_50_1_30mp", "0.50–1.30 MP", 500_001, 1_300_001),
    ResolutionBand("gt_1_30mp", ">1.30 MP", 1_300_001, None),
)

ATTACK_IDS = tuple(
    f"{method}_e{epsilon}" for method in ("fgsm", "pgd") for epsilon in (1, 2, 4, 8)
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--clean-resolution-csv",
        type=Path,
        default=Path("outputs/stratified-clean-resolution.csv"),
    )
    parser.add_argument(
        "--whitebox-resolution-csv",
        type=Path,
        default=Path("outputs/stratified-whitebox-resolution.csv"),
    )
    parser.add_argument(
        "--transfer-resolution-csv",
        type=Path,
        default=Path("outputs/stratified-transfer-resolution.csv"),
    )
    parser.add_argument(
        "--within-generator-csv",
        type=Path,
        default=Path("outputs/stratified-within-generator.csv"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("outputs/stratified-analysis.md"),
    )
    parser.add_argument(
        "--generator-figure",
        type=Path,
        default=Path("outputs/stratified-generator.png"),
    )
    parser.add_argument(
        "--resolution-figure",
        type=Path,
        default=Path("outputs/stratified-resolution.png"),
    )
    return parser


def read_csv(path: Path, required: Iterable[str] = ()) -> list[dict[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"missing CSV: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or ())
    missing = set(required) - fieldnames
    if missing:
        raise RuntimeError(f"missing columns in {path}: {sorted(missing)}")
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"expected boolean text, got {value!r}")


def resolution_band(width: int, height: int) -> str:
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    pixels = width * height
    for band in RESOLUTION_BANDS:
        lower_ok = band.lower_pixels is None or pixels >= band.lower_pixels
        upper_ok = band.upper_pixels is None or pixels < band.upper_pixels
        if lower_ok and upper_ok:
            return band.key
    raise AssertionError(f"no resolution band for {width}x{height}")


def wilson_interval(successes: int, count: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if count < 0 or successes < 0 or successes > count:
        raise ValueError("invalid binomial counts")
    if count == 0:
        return math.nan, math.nan
    proportion = successes / count
    denominator = 1.0 + z * z / count
    centre = proportion + z * z / (2.0 * count)
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / count + z * z / (4.0 * count * count)
    )
    return (centre - margin) / denominator, (centre + margin) / denominator


def proportion_record(successes: int, count: int) -> dict[str, object]:
    low, high = wilson_interval(successes, count)
    return {
        "count": count,
        "success_count": successes,
        "value": successes / count if count else math.nan,
        "wilson_low": low,
        "wilson_high": high,
        "unstable_n_lt_10": count < 10,
    }


def average_ranks(values: Sequence[float]) -> list[float]:
    """Return one-based average ranks, including average ranks for ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def spearman_correlation(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    if len(x_values) != len(y_values):
        raise ValueError("Spearman inputs must have equal length")
    if len(x_values) < 2:
        return math.nan
    x_ranks = np.asarray(average_ranks(x_values), dtype=np.float64)
    y_ranks = np.asarray(average_ranks(y_values), dtype=np.float64)
    if np.ptp(x_ranks) == 0.0 or np.ptp(y_ranks) == 0.0:
        return math.nan
    return float(np.corrcoef(x_ranks, y_ranks)[0, 1])


def ensure_unique(rows: Sequence[dict[str, str]], fields: Sequence[str], context: str) -> None:
    keys = [tuple(row[field] for field in fields) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate {fields} keys in {context}")


def band_label(key: str) -> str:
    return next(item.label for item in RESOLUTION_BANDS if item.key == key)


def _load_complete_metadata(directory: Path, expected_kind: str | None = None) -> dict[str, object]:
    path = directory / "metadata.json"
    if not path.is_file():
        raise RuntimeError(f"missing metadata: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise RuntimeError(f"incomplete run: {directory}")
    if expected_kind is not None and metadata.get("kind") != expected_kind:
        raise RuntimeError(f"unexpected run kind in {path}: {metadata.get('kind')}")
    return metadata


def load_clean_and_robustness(
    root: Path,
) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[str, list[dict[str, str]]],
    dict[str, list[dict[str, str]]],
    dict[str, tuple[str, int, int]],
]:
    clean_scores: dict[str, list[dict[str, str]]] = {}
    clean_metrics: dict[str, list[dict[str, str]]] = {}
    robustness_metrics: dict[str, list[dict[str, str]]] = {}
    dimensions: dict[str, tuple[str, int, int]] = {}

    score_columns = {
        "image_id",
        "label",
        "generator",
        "split",
        "detector",
        "original_width",
        "original_height",
        "score",
    }
    metric_columns = {
        "detector",
        "condition",
        "generator",
        "split",
        "threshold",
        "roc_auc",
        "balanced_accuracy",
        "roc_auc_degradation",
    }
    reference_ids: set[str] | None = None
    for model in MODELS:
        clean_dir = root / model.clean_directory
        robust_dir = root / model.robustness_directory
        clean = read_csv(clean_dir / "scores.csv", score_columns)
        clean_metric_rows = read_csv(clean_dir / "metrics.csv", metric_columns)
        robust_scores = read_csv(robust_dir / "scores.csv", score_columns | {"condition"})
        robust_metric_rows = read_csv(robust_dir / "metrics.csv", metric_columns)
        if len(clean) != 9_000:
            raise RuntimeError(f"expected 9000 clean rows for {model.label}, got {len(clean)}")
        if len(robust_scores) != 117_000:
            raise RuntimeError(
                f"expected 117000 robustness rows for {model.label}, got {len(robust_scores)}"
            )
        if len(robust_metric_rows) != 130:
            raise RuntimeError(
                f"expected 130 robustness metric rows for {model.label}, "
                f"got {len(robust_metric_rows)}"
            )
        ensure_unique(clean, ("image_id",), f"{model.label} clean scores")
        ensure_unique(
            robust_scores,
            ("image_id", "condition"),
            f"{model.label} robustness scores",
        )
        current_ids = {row["image_id"] for row in clean}
        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise RuntimeError("clean runs do not contain identical image IDs")
        for row in clean:
            if row["detector"] != model.detector:
                raise RuntimeError(f"detector mismatch in {clean_dir / 'scores.csv'}")
            if row["label"] == "1" and row["split"] == "test":
                current = (
                    row["generator"],
                    int(row["original_width"]),
                    int(row["original_height"]),
                )
                previous = dimensions.setdefault(row["image_id"], current)
                if previous != current:
                    raise RuntimeError(f"dimension mismatch for {row['image_id']}")
        clean_scores[model.detector] = clean
        clean_metrics[model.detector] = clean_metric_rows
        robustness_metrics[model.detector] = robust_metric_rows

    if len(dimensions) != 6_400:
        raise RuntimeError(f"expected 6400 synthetic test dimensions, got {len(dimensions)}")
    audit_path = root / "universalfakedetect-robustness-amp-audit.json"
    if not audit_path.is_file():
        raise RuntimeError(f"missing UniversalFakeDetect AMP audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    metric_differences = audit.get("maximum_metric_differences", {})
    if (
        int(audit.get("test_decision_disagreements", -1)) != 0
        or float(metric_differences.get("balanced_accuracy", math.nan)) != 0.0
        or float(metric_differences.get("f1", math.nan)) != 0.0
    ):
        raise RuntimeError("UniversalFakeDetect AMP audit does not preserve test decisions")
    return clean_scores, clean_metrics, robustness_metrics, dimensions


def load_whitebox(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    directories: list[Path] = []
    for model in MODELS:
        directories.append(root / f"{model.slug}-adversarial-final-fgsm-e0-e8")
        directories.extend(
            root / f"{model.slug}-adversarial-final-pgd-e{epsilon}"
            for epsilon in (1, 2, 4, 8)
        )
    if len(directories) != 15:
        raise AssertionError("white-box directory specification must contain 15 runs")
    required = {
        "image_id",
        "generator",
        "source_detector",
        "attack_id",
        "method",
        "epsilon_255",
        "success_png",
        "original_width",
        "original_height",
    }
    for directory in directories:
        _load_complete_metadata(directory)
        current = read_csv(directory / "attack_scores.csv", required)
        rows.extend(current)
    ensure_unique(rows, ("source_detector", "attack_id", "image_id"), "white-box scores")
    actual = {(row["source_detector"], row["attack_id"]) for row in rows}
    expected = {
        (model.detector, attack_id)
        for model in MODELS
        for attack_id in ("fgsm_e0", *ATTACK_IDS)
    }
    if actual != expected:
        raise RuntimeError(
            f"unexpected white-box attack set; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return rows


def load_transfer(root: Path, dimensions: dict[str, tuple[str, int, int]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    combinations: set[tuple[str, str, str]] = set()
    required = {
        "image_id",
        "generator",
        "source_detector",
        "target_detector",
        "attack_id",
        "method",
        "epsilon_255",
        "target_clean_correct",
        "target_success",
    }
    for directory in sorted(root.glob("transfer-*-to-*")):
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("kind") != "transfer_score":
            continue
        if metadata.get("status") != "complete":
            raise RuntimeError(f"incomplete transfer run: {directory}")
        current = read_csv(directory / "transfer_scores.csv", required)
        for row in current:
            if row["image_id"] not in dimensions:
                raise RuntimeError(f"transfer image missing from clean scores: {row['image_id']}")
            combinations.add(
                (row["source_detector"], row["target_detector"], row["attack_id"])
            )
        rows.extend(current)
    ensure_unique(
        rows,
        ("source_detector", "target_detector", "attack_id", "image_id"),
        "transfer scores",
    )
    expected = {
        (source.detector, target.detector, attack_id)
        for source in MODELS
        for target in MODELS
        for attack_id in ATTACK_IDS
    }
    if combinations != expected:
        raise RuntimeError(
            f"expected 72 transfer combinations; missing={sorted(expected - combinations)}, "
            f"extra={sorted(combinations - expected)}"
        )
    return rows


def clean_resolution_rows(
    clean_scores: dict[str, list[dict[str, str]]],
    clean_metrics: dict[str, list[dict[str, str]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODELS:
        threshold_rows = [
            row
            for row in clean_metrics[model.detector]
            if row["condition"] == "clean"
            and row["generator"] == "all"
            and row["split"] == "test"
        ]
        if len(threshold_rows) != 1:
            raise RuntimeError(f"missing unique clean threshold for {model.label}")
        threshold = float(threshold_rows[0]["threshold"])
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in clean_scores[model.detector]:
            if row["label"] == "1" and row["split"] == "test":
                key = resolution_band(int(row["original_width"]), int(row["original_height"]))
                groups[key].append(row)
        for band in RESOLUTION_BANDS:
            current = groups[band.key]
            successes = sum(float(row["score"]) >= threshold for row in current)
            stats = proportion_record(successes, len(current))
            output.append(
                {
                    "detector": model.detector,
                    "model": model.label,
                    "resolution_band": band.key,
                    "resolution_label": band.label,
                    "synthetic_count": stats["count"],
                    "detected_count": stats["success_count"],
                    "synthetic_recall": stats["value"],
                    "wilson_low": stats["wilson_low"],
                    "wilson_high": stats["wilson_high"],
                    "median_score": statistics.median(float(row["score"]) for row in current)
                    if current
                    else math.nan,
                    "threshold": threshold,
                    "unstable_n_lt_10": stats["unstable_n_lt_10"],
                }
            )
    return output


def within_generator_rows(
    clean_scores: dict[str, list[dict[str, str]]],
) -> list[dict[str, object]]:
    """Describe score/resolution association without mixing generator families."""
    output: list[dict[str, object]] = []
    for model in MODELS:
        for generator in VARIABLE_RESOLUTION_GENERATORS:
            current = [
                row
                for row in clean_scores[model.detector]
                if row["label"] == "1"
                and row["split"] == "test"
                and row["generator"] == generator
            ]
            if not current:
                raise RuntimeError(f"missing clean test rows for {model.label}/{generator}")
            areas = [int(row["original_width"]) * int(row["original_height"]) for row in current]
            scores = [float(row["score"]) for row in current]
            dimensions = {
                (int(row["original_width"]), int(row["original_height"])) for row in current
            }
            output.append(
                {
                    "detector": model.detector,
                    "model": model.label,
                    "generator": generator,
                    "generator_label": GENERATOR_LABELS[generator],
                    "count": len(current),
                    "unique_resolution_count": len(dimensions),
                    "min_megapixels": min(areas) / 1_000_000,
                    "max_megapixels": max(areas) / 1_000_000,
                    "spearman_log2_area_score": spearman_correlation(
                        [math.log2(area) for area in areas], scores
                    ),
                }
            )
    return output


def whitebox_resolution_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["attack_id"] not in ATTACK_IDS:
            continue
        key = resolution_band(int(row["original_width"]), int(row["original_height"]))
        groups[(row["source_detector"], row["attack_id"], key)].append(row)
    output: list[dict[str, object]] = []
    for model in MODELS:
        for attack_id in ATTACK_IDS:
            method, epsilon = attack_id.split("_e", maxsplit=1)
            for band in RESOLUTION_BANDS:
                current = groups[(model.detector, attack_id, band.key)]
                successes = sum(parse_bool(row["success_png"]) for row in current)
                stats = proportion_record(successes, len(current))
                output.append(
                    {
                        "detector": model.detector,
                        "model": model.label,
                        "attack_id": attack_id,
                        "method": method,
                        "epsilon_255": int(epsilon),
                        "resolution_band": band.key,
                        "resolution_label": band.label,
                        "eligible_count": stats["count"],
                        "success_count": stats["success_count"],
                        "asr_png": stats["value"],
                        "wilson_low": stats["wilson_low"],
                        "wilson_high": stats["wilson_high"],
                        "unstable_n_lt_10": stats["unstable_n_lt_10"],
                    }
                )
    return output


def transfer_resolution_rows(
    rows: list[dict[str, str]],
    dimensions: dict[str, tuple[str, int, int]],
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["source_detector"] == row["target_detector"]:
            continue
        _, width, height = dimensions[row["image_id"]]
        key = resolution_band(width, height)
        groups[(row["source_detector"], row["target_detector"], row["attack_id"], key)].append(
            row
        )
    output: list[dict[str, object]] = []
    for source in MODELS:
        for target in MODELS:
            if source.detector == target.detector:
                continue
            for attack_id in ATTACK_IDS:
                method, epsilon = attack_id.split("_e", maxsplit=1)
                for band in RESOLUTION_BANDS:
                    candidates = groups[(source.detector, target.detector, attack_id, band.key)]
                    current = [row for row in candidates if parse_bool(row["target_clean_correct"])]
                    successes = sum(parse_bool(row["target_success"]) for row in current)
                    stats = proportion_record(successes, len(current))
                    output.append(
                        {
                            "source_detector": source.detector,
                            "source_model": source.label,
                            "target_detector": target.detector,
                            "target_model": target.label,
                            "attack_id": attack_id,
                            "method": method,
                            "epsilon_255": int(epsilon),
                            "resolution_band": band.key,
                            "resolution_label": band.label,
                            "intersection_count": stats["count"],
                            "success_count": stats["success_count"],
                            "transfer_asr": stats["value"],
                            "wilson_low": stats["wilson_low"],
                            "wilson_high": stats["wilson_high"],
                            "unstable_n_lt_10": stats["unstable_n_lt_10"],
                        }
                    )
    return output


def clean_generator_lookup(
    metrics: dict[str, list[dict[str, str]]],
) -> dict[tuple[str, str], float]:
    output: dict[tuple[str, str], float] = {}
    for model in MODELS:
        for row in metrics[model.detector]:
            if row["condition"] == "clean" and row["generator"] in GENERATORS:
                output[(model.detector, row["generator"])] = float(row["roc_auc"])
    expected = {(model.detector, generator) for model in MODELS for generator in GENERATORS}
    if set(output) != expected:
        raise RuntimeError("incomplete clean generator lookup")
    return output


def worst_robustness_lookup(
    metrics: dict[str, list[dict[str, str]]],
) -> dict[tuple[str, str], tuple[float, str]]:
    output: dict[tuple[str, str], tuple[float, str]] = {}
    for model in MODELS:
        for generator in GENERATORS:
            candidates = [
                row
                for row in metrics[model.detector]
                if row["generator"] == generator and row["condition"] != "clean"
            ]
            if len(candidates) != 12:
                raise RuntimeError(
                    f"expected 12 post-processing rows for {model.label}/{generator}"
                )
            worst = max(candidates, key=lambda row: float(row["roc_auc_degradation"]))
            output[(model.detector, generator)] = (
                -float(worst["roc_auc_degradation"]),
                worst["condition"],
            )
    return output


def whitebox_generator_lookup(
    rows: list[dict[str, str]], method: str, epsilon: int
) -> dict[tuple[str, str], dict[str, object]]:
    attack_id = f"{method}_e{epsilon}"
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["attack_id"] == attack_id:
            groups[(row["source_detector"], row["generator"])].append(row)
    output: dict[tuple[str, str], dict[str, object]] = {}
    for model in MODELS:
        for generator in GENERATORS:
            current = groups[(model.detector, generator)]
            successes = sum(parse_bool(row["success_png"]) for row in current)
            output[(model.detector, generator)] = proportion_record(successes, len(current))
    return output


def transfer_generator_lookup(
    rows: list[dict[str, str]], method: str, epsilon: int
) -> dict[tuple[str, str, str], dict[str, object]]:
    attack_id = f"{method}_e{epsilon}"
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["attack_id"] == attack_id and row["source_detector"] != row["target_detector"]:
            groups[(row["source_detector"], row["target_detector"], row["generator"])].append(
                row
            )
    output: dict[tuple[str, str, str], dict[str, object]] = {}
    for source in MODELS:
        for target in MODELS:
            if source.detector == target.detector:
                continue
            for generator in GENERATORS:
                candidates = groups[(source.detector, target.detector, generator)]
                current = [row for row in candidates if parse_bool(row["target_clean_correct"])]
                successes = sum(parse_bool(row["target_success"]) for row in current)
                output[(source.detector, target.detector, generator)] = proportion_record(
                    successes, len(current)
                )
    return output


def format_cell(value: float, count: int | None = None) -> str:
    if not math.isfinite(value):
        return "—" if count is None else f"— (N={count})"
    suffix = "*" if count is not None and count < 10 else ""
    return f"{value:.4f}{suffix}" if count is None else f"{value:.4f}{suffix} (N={count})"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" if index == 0 else "---:" for index in range(len(headers))) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def write_markdown(
    path: Path,
    clean_metrics: dict[str, list[dict[str, str]]],
    robustness_metrics: dict[str, list[dict[str, str]]],
    whitebox: list[dict[str, str]],
    transfer: list[dict[str, str]],
    dimensions: dict[str, tuple[str, int, int]],
    clean_resolution: list[dict[str, object]],
    whitebox_resolution: list[dict[str, object]],
    transfer_resolution: list[dict[str, object]],
    within_generator: list[dict[str, object]],
) -> None:
    clean_lookup = clean_generator_lookup(clean_metrics)
    worst_lookup = worst_robustness_lookup(robustness_metrics)
    lines = [
        "# Стратифікований аналіз за генератором і вихідною роздільною здатністю",
        "",
        (
            "Аналіз побудовано без повторного inference з індивідуальних clean, "
            "white-box і transfer score. Зірочкою позначено описові клітинки з "
            "N<10; вони не використовуються для змістовних висновків."
        ),
        "",
        "## Контроль повноти",
        "",
        "- Перевірено три clean-набори по 9000 рядків.",
        "- Перевірено три robustness-набори по 117000 score та 130 metric-рядків.",
        "- Перевірено 15 final white-box каталогів і 72 transfer-комбінації.",
        "- Усі transfer image_id приєдналися до clean-геометрії; дублікатів ключів немає.",
        (
            "- Для UniversalFakeDetect post-processing використано зафіксований AMP-run; "
            "його окремий FP32/AMP аудит збережено в outputs."
        ),
        "",
        "## Склад resolution bands",
        "",
    ]
    composition: dict[tuple[str, str], int] = defaultdict(int)
    for generator, width, height in dimensions.values():
        composition[(resolution_band(width, height), generator)] += 1
    composition_rows: list[list[str]] = []
    for band in RESOLUTION_BANDS:
        values = [composition[(band.key, generator)] for generator in GENERATORS]
        composition_rows.append(
            [band.label, str(sum(values)), *(str(value) for value in values)]
        )
    lines.extend(
        markdown_table(
            ["Band", "N", *(GENERATOR_LABELS[item] for item in GENERATORS)],
            composition_rows,
        )
    )
    lines.extend(
        [
            "",
            (
                "Групи роздільної здатності не є незалежними від генератора: нижні "
                "bands повністю визначаються окремими сімействами моделей, а >1,30 MP "
                "містить лише DALL-E 3. Тому це описова асоціація, а не причинний ефект."
            ),
            "",
            "## Clean ROC-AUC за генераторами",
            "",
        ]
    )
    lines.extend(
        markdown_table(
            ["Модель", *(GENERATOR_LABELS[item] for item in GENERATORS)],
            [
                [
                    model.label,
                    *(f"{clean_lookup[(model.detector, generator)]:.4f}" for generator in GENERATORS),
                ]
                for model in MODELS
            ],
        )
    )
    within_lookup = {
        (str(row["detector"]), str(row["generator"])): row for row in within_generator
    }
    lines.extend(
        [
            "",
            "## Зв'язок clean score з роздільною здатністю всередині генератора",
            "",
            (
                "Наведено описову рангову кореляцію Спірмена між log2 площі вихідного "
                "зображення та score детектора лише для генераторів із варіативною геометрією. "
                "Цей контроль зменшує, але не усуває змішування з контентом та aspect ratio."
            ),
            "",
        ]
    )
    lines.extend(
        markdown_table(
            ["Модель", *(GENERATOR_LABELS[item] for item in VARIABLE_RESOLUTION_GENERATORS)],
            [
                [
                    model.label,
                    *(
                        f"{float(within_lookup[(model.detector, generator)]['spearman_log2_area_score']):.4f} "
                        f"(N={int(within_lookup[(model.detector, generator)]['count'])}, "
                        f"R={int(within_lookup[(model.detector, generator)]['unique_resolution_count'])})"
                        for generator in VARIABLE_RESOLUTION_GENERATORS
                    ),
                ]
                for model in MODELS
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Найменше ΔROC-AUC = ROC-AUC після оброблення − ROC-AUC на вихідних даних",
            "",
            (
                "Від'ємне значення означає зниження ROC-AUC після оброблення. Додатне "
                "значення означає, що для цього генератора всі 12 перевірених умов дали "
                "ROC-AUC не нижчий за clean."
            ),
            "",
        ]
    )
    lines.extend(
        markdown_table(
            ["Модель", *(GENERATOR_LABELS[item] for item in GENERATORS)],
            [
                [
                    model.label,
                    *(
                        f"{worst_lookup[(model.detector, generator)][0]:.4f} "
                        f"({worst_lookup[(model.detector, generator)][1]})"
                        for generator in GENERATORS
                    ),
                ]
                for model in MODELS
            ],
        )
    )
    for method in ("fgsm", "pgd"):
        lookup = whitebox_generator_lookup(whitebox, method, 8)
        lines.extend(["", f"## White-box {method.upper()} ε=8/255 за генераторами", ""])
        lines.extend(
            markdown_table(
                ["Модель", *(GENERATOR_LABELS[item] for item in GENERATORS)],
                [
                    [
                        model.label,
                        *(
                            format_cell(
                                float(lookup[(model.detector, generator)]["value"]),
                                int(lookup[(model.detector, generator)]["count"]),
                            )
                            for generator in GENERATORS
                        ),
                    ]
                    for model in MODELS
                ],
            )
        )
    for method in ("fgsm", "pgd"):
        lookup = transfer_generator_lookup(transfer, method, 8)
        table_rows: list[list[str]] = []
        for source in MODELS:
            for target in MODELS:
                if source.detector == target.detector:
                    continue
                table_rows.append(
                    [
                        f"{source.short_label} → {target.short_label}",
                        *(
                            format_cell(
                                float(
                                    lookup[(source.detector, target.detector, generator)]["value"]
                                ),
                                int(
                                    lookup[(source.detector, target.detector, generator)]["count"]
                                ),
                            )
                            for generator in GENERATORS
                        ),
                    ]
                )
        lines.extend(["", f"## Transfer {method.upper()} ε=8/255 за генераторами", ""])
        lines.extend(
            markdown_table(
                ["Source → Target", *(GENERATOR_LABELS[item] for item in GENERATORS)],
                table_rows,
            )
        )

    clean_by_key = {
        (str(row["detector"]), str(row["resolution_band"])): row
        for row in clean_resolution
    }
    lines.extend(["", "## Clean synthetic recall за resolution bands", ""])
    clean_rows: list[list[str]] = []
    for model in MODELS:
        clean_rows.append(
            [
                model.label,
                *(
                    format_cell(
                        float(clean_by_key[(model.detector, band.key)]["synthetic_recall"]),
                        int(clean_by_key[(model.detector, band.key)]["synthetic_count"]),
                    )
                    for band in RESOLUTION_BANDS
                ),
            ]
        )
    lines.extend(
        markdown_table(["Модель", *(item.label for item in RESOLUTION_BANDS)], clean_rows)
    )

    whitebox_by_key = {
        (str(row["detector"]), str(row["attack_id"]), str(row["resolution_band"])): row
        for row in whitebox_resolution
    }
    for method in ("fgsm", "pgd"):
        lines.extend(["", f"## White-box {method.upper()} ε=8/255 за resolution bands", ""])
        table_rows = []
        for model in MODELS:
            table_rows.append(
                [
                    model.label,
                    *(
                        format_cell(
                            float(
                                whitebox_by_key[
                                    (model.detector, f"{method}_e8", band.key)
                                ]["asr_png"]
                            ),
                            int(
                                whitebox_by_key[
                                    (model.detector, f"{method}_e8", band.key)
                                ]["eligible_count"]
                            ),
                        )
                        for band in RESOLUTION_BANDS
                    ),
                ]
            )
        lines.extend(
            markdown_table(["Модель", *(item.label for item in RESOLUTION_BANDS)], table_rows)
        )

    transfer_by_key = {
        (
            str(row["source_detector"]),
            str(row["target_detector"]),
            str(row["attack_id"]),
            str(row["resolution_band"]),
        ): row
        for row in transfer_resolution
    }
    lines.extend(["", "## Transfer PGD ε=8/255 за resolution bands", ""])
    table_rows = []
    for source in MODELS:
        for target in MODELS:
            if source.detector == target.detector:
                continue
            table_rows.append(
                [
                    f"{source.short_label} → {target.short_label}",
                    *(
                        format_cell(
                            float(
                                transfer_by_key[
                                    (source.detector, target.detector, "pgd_e8", band.key)
                                ]["transfer_asr"]
                            ),
                            int(
                                transfer_by_key[
                                    (source.detector, target.detector, "pgd_e8", band.key)
                                ]["intersection_count"]
                            ),
                        )
                        for band in RESOLUTION_BANDS
                    ),
                ]
            )
    lines.extend(
        markdown_table(["Source → Target", *(item.label for item in RESOLUTION_BANDS)], table_rows)
    )
    lines.extend(
        [
            "",
            "## Обмеження інтерпретації",
            "",
            (
                "- Resolution bands змішані з генератором, aspect ratio, змістом та "
                "масштабуванням до внутрішнього входу моделі; причинні твердження неможливі."
            ),
            (
                "- ASR умовний за clean-correct. CNNDetection має малий загальний "
                "знаменник, а transfer-пари з ним часто утворюють нестабільні клітинки."
            ),
            (
                "- PGD має один random start; поза crop source-моделі випадковий шум може "
                "впливати на target-модель."
            ),
            (
                "- Transfer-v2 є окремою перевіреною PNG-лінією, а не побітною копією "
                "втрачених первинних white-box файлів."
            ),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _annotated_heatmap(
    axis: plt.Axes,
    matrix: np.ndarray,
    row_labels: Sequence[str],
    column_labels: Sequence[str],
    title: str,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    counts: np.ndarray | None = None,
) -> None:
    masked = np.ma.masked_invalid(matrix)
    image = axis.imshow(masked, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            if not math.isfinite(float(value)):
                text = "—"
            else:
                text = f"{value:.2f}"
                if counts is not None:
                    text += f"\nN={int(counts[row_index, column_index])}"
            color = "white" if not math.isfinite(float(value)) or value < (vmin + vmax) / 2 else "black"
            axis.text(column_index, row_index, text, ha="center", va="center", color=color, fontsize=7)
    axis.set_title(title)
    axis.set_xticks(range(len(column_labels)), column_labels, rotation=35, ha="right")
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)


def write_generator_figure(
    path: Path,
    clean_metrics: dict[str, list[dict[str, str]]],
    robustness_metrics: dict[str, list[dict[str, str]]],
    whitebox: list[dict[str, str]],
) -> None:
    clean = clean_generator_lookup(clean_metrics)
    worst = worst_robustness_lookup(robustness_metrics)
    fgsm = whitebox_generator_lookup(whitebox, "fgsm", 8)
    pgd = whitebox_generator_lookup(whitebox, "pgd", 8)
    figure, axes = plt.subplots(2, 2, figsize=(17, 8.5))
    row_labels = [model.short_label for model in MODELS]
    column_labels = [GENERATOR_LABELS[item] for item in GENERATORS]
    clean_matrix = np.array(
        [[clean[(model.detector, generator)] for generator in GENERATORS] for model in MODELS]
    )
    worst_matrix = np.array(
        [[worst[(model.detector, generator)][0] for generator in GENERATORS] for model in MODELS]
    )
    _annotated_heatmap(
        axes[0, 0], clean_matrix, row_labels, column_labels, "ROC-AUC на вихідних даних"
    )
    _annotated_heatmap(
        axes[0, 1],
        worst_matrix,
        row_labels,
        column_labels,
        "Найменше ΔROC-AUC",
        vmin=min(0.0, float(np.nanmin(worst_matrix))),
        vmax=max(0.01, float(np.nanmax(worst_matrix))),
    )
    for axis, lookup, title in (
        (axes[1, 0], fgsm, "FGSM із повним доступом, ε=8/255"),
        (axes[1, 1], pgd, "PGD із повним доступом, ε=8/255"),
    ):
        matrix = np.array(
            [
                [float(lookup[(model.detector, generator)]["value"]) for generator in GENERATORS]
                for model in MODELS
            ]
        )
        counts = np.array(
            [
                [int(lookup[(model.detector, generator)]["count"]) for generator in GENERATORS]
                for model in MODELS
            ]
        )
        _annotated_heatmap(axis, matrix, row_labels, column_labels, title, counts=counts)
    figure.suptitle("Стратифікація результатів за генератором")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_resolution_figure(
    path: Path,
    clean_resolution: list[dict[str, object]],
    whitebox_resolution: list[dict[str, object]],
    transfer_resolution: list[dict[str, object]],
) -> None:
    clean = {
        (str(row["detector"]), str(row["resolution_band"])): row
        for row in clean_resolution
    }
    whitebox = {
        (str(row["detector"]), str(row["attack_id"]), str(row["resolution_band"])): row
        for row in whitebox_resolution
    }
    transfer = {
        (
            str(row["source_detector"]),
            str(row["target_detector"]),
            str(row["attack_id"]),
            str(row["resolution_band"]),
        ): row
        for row in transfer_resolution
    }
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    model_rows = [model.short_label for model in MODELS]
    band_columns = [band.label for band in RESOLUTION_BANDS]
    clean_matrix = np.array(
        [
            [float(clean[(model.detector, band.key)]["synthetic_recall"]) for band in RESOLUTION_BANDS]
            for model in MODELS
        ]
    )
    clean_counts = np.array(
        [
            [int(clean[(model.detector, band.key)]["synthetic_count"]) for band in RESOLUTION_BANDS]
            for model in MODELS
        ]
    )
    _annotated_heatmap(
        axes[0, 0],
        clean_matrix,
        model_rows,
        band_columns,
        "Повнота синтетичного класу на вихідних даних",
        counts=clean_counts,
    )
    for axis, attack_id, title in (
        (axes[0, 1], "fgsm_e8", "FGSM із повним доступом, ε=8/255"),
        (axes[1, 0], "pgd_e8", "PGD із повним доступом, ε=8/255"),
    ):
        matrix = np.array(
            [
                [float(whitebox[(model.detector, attack_id, band.key)]["asr_png"]) for band in RESOLUTION_BANDS]
                for model in MODELS
            ]
        )
        counts = np.array(
            [
                [int(whitebox[(model.detector, attack_id, band.key)]["eligible_count"]) for band in RESOLUTION_BANDS]
                for model in MODELS
            ]
        )
        _annotated_heatmap(axis, matrix, model_rows, band_columns, title, counts=counts)

    pairs = [(source, target) for source in MODELS for target in MODELS if source != target]
    transfer_matrix = np.array(
        [
            [
                float(
                    transfer[(source.detector, target.detector, "pgd_e8", band.key)][
                        "transfer_asr"
                    ]
                )
                for band in RESOLUTION_BANDS
            ]
            for source, target in pairs
        ]
    )
    transfer_counts = np.array(
        [
            [
                int(
                    transfer[(source.detector, target.detector, "pgd_e8", band.key)][
                        "intersection_count"
                    ]
                )
                for band in RESOLUTION_BANDS
            ]
            for source, target in pairs
        ]
    )
    _annotated_heatmap(
        axes[1, 1],
        transfer_matrix,
        [f"{source.short_label} до {target.short_label}" for source, target in pairs],
        band_columns,
        "Перенесення PGD, ε=8/255",
        counts=transfer_counts,
    )
    figure.suptitle("Описовий аналіз за вихідною роздільною здатністю")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    arguments = build_parser().parse_args()
    clean_scores, clean_metrics, robustness_metrics, dimensions = load_clean_and_robustness(
        arguments.outputs_root
    )
    whitebox = load_whitebox(arguments.outputs_root)
    transfer = load_transfer(arguments.outputs_root, dimensions)
    clean_resolution = clean_resolution_rows(clean_scores, clean_metrics)
    whitebox_resolution = whitebox_resolution_rows(whitebox)
    transfer_resolution = transfer_resolution_rows(transfer, dimensions)
    within_generator = within_generator_rows(clean_scores)
    write_csv(arguments.clean_resolution_csv, clean_resolution)
    write_csv(arguments.whitebox_resolution_csv, whitebox_resolution)
    write_csv(arguments.transfer_resolution_csv, transfer_resolution)
    write_csv(arguments.within_generator_csv, within_generator)
    write_markdown(
        arguments.markdown,
        clean_metrics,
        robustness_metrics,
        whitebox,
        transfer,
        dimensions,
        clean_resolution,
        whitebox_resolution,
        transfer_resolution,
        within_generator,
    )
    write_generator_figure(
        arguments.generator_figure,
        clean_metrics,
        robustness_metrics,
        whitebox,
    )
    write_resolution_figure(
        arguments.resolution_figure,
        clean_resolution,
        whitebox_resolution,
        transfer_resolution,
    )
    print("validated 3x9000 clean rows and 3x117000 robustness rows")
    print("validated 15 white-box runs and 72 transfer combinations")
    print(f"wrote {len(clean_resolution)} clean resolution rows")
    print(f"wrote {len(whitebox_resolution)} white-box resolution rows")
    print(f"wrote {len(transfer_resolution)} off-diagonal transfer resolution rows")
    print(f"wrote {len(within_generator)} within-generator correlation rows")
    print(f"wrote {arguments.markdown.resolve()}")
    print(f"wrote {arguments.generator_figure.resolve()}")
    print(f"wrote {arguments.resolution_figure.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
