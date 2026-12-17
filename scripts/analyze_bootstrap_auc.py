"""Build paired stratified bootstrap intervals from saved detector scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from aigid_robustness.bootstrap_auc import macro_auc_bootstrap, percentile_interval

SEED = 20261023
REPLICATES = 5000
GENERATORS = [
    "dalle2",
    "dalle3",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
]


@dataclass(frozen=True)
class InputRun:
    key: str
    model: str
    precision: str
    kind: str
    path: Path


DEFAULT_RUNS = [
    InputRun(
        "clean_cnndetection",
        "CNNDetection",
        "FP32",
        "clean",
        Path("outputs/cnndetection-synthbuster-clean-fp32/scores.csv"),
    ),
    InputRun(
        "clean_universalfakedetect",
        "UniversalFakeDetect",
        "FP32",
        "clean",
        Path("outputs/universalfakedetect-synthbuster-clean-fp32/scores.csv"),
    ),
    InputRun(
        "clean_community_forensics_224",
        "Community Forensics 224",
        "FP32",
        "clean",
        Path("outputs/community-forensics-224-synthbuster-clean-fp32/scores.csv"),
    ),
    InputRun(
        "robustness_cnndetection",
        "CNNDetection",
        "FP32",
        "robustness",
        Path("outputs/cnndetection-synthbuster-robustness-fp32/scores.csv"),
    ),
    InputRun(
        "robustness_universalfakedetect",
        "UniversalFakeDetect",
        "AMP",
        "robustness",
        Path("outputs/universalfakedetect-synthbuster-robustness-amp/scores.csv"),
    ),
    InputRun(
        "robustness_community_forensics_224",
        "Community Forensics 224",
        "FP32",
        "robustness",
        Path("outputs/community-forensics-224-synthbuster-robustness-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_256_cnndetection",
        "CNNDetection",
        "FP32",
        "resolution_256",
        Path("outputs/cnndetection-resolution-control-256-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_512_cnndetection",
        "CNNDetection",
        "FP32",
        "resolution_512",
        Path("outputs/cnndetection-resolution-control-512-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_256_universalfakedetect",
        "UniversalFakeDetect",
        "FP32",
        "resolution_256",
        Path("outputs/universalfakedetect-resolution-control-256-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_512_universalfakedetect",
        "UniversalFakeDetect",
        "FP32",
        "resolution_512",
        Path("outputs/universalfakedetect-resolution-control-512-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_256_community_forensics_224",
        "Community Forensics 224",
        "FP32",
        "resolution_256",
        Path("outputs/community-forensics-224-resolution-control-256-fp32/scores.csv"),
    ),
    InputRun(
        "resolution_512_community_forensics_224",
        "Community Forensics 224",
        "FP32",
        "resolution_512",
        Path("outputs/community-forensics-224-resolution-control-512-fp32/scores.csv"),
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--chunk-size", type=int, default=250)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run(run: InputRun) -> pd.DataFrame:
    frame = pd.read_csv(run.path)
    required = {"image_id", "label", "generator", "split", "condition", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{run.path} is missing columns: {sorted(missing)}")
    frame = frame.loc[frame["split"] == "test", list(required)].copy()
    if frame.empty:
        raise ValueError(f"{run.path} has no test records")
    if frame.duplicated(["image_id", "condition"]).any():
        raise ValueError(f"{run.path} contains duplicate image/condition rows")
    return frame


def score_slices(
    frame: pd.DataFrame,
    condition: str,
    expected_real_ids: list[str],
    expected_synthetic_ids: dict[str, list[str]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    selected = frame.loc[frame["condition"] == condition]
    real = selected.loc[selected["label"] == 0].sort_values("image_id")
    if real["image_id"].tolist() != expected_real_ids:
        raise ValueError(f"real image IDs differ for condition {condition}")
    synthetic: dict[str, np.ndarray] = {}
    for generator in GENERATORS:
        group = selected.loc[
            (selected["label"] == 1) & (selected["generator"] == generator)
        ].sort_values("image_id")
        if group["image_id"].tolist() != expected_synthetic_ids[generator]:
            raise ValueError(f"synthetic image IDs differ for {generator}/{condition}")
        synthetic[generator] = group["score"].to_numpy(dtype=np.float64)
    return real["score"].to_numpy(dtype=np.float64), synthetic


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty result table")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_ci(point: float, low: float, high: float) -> str:
    return f"{point:.4f} [{low:.4f}; {high:.4f}]"


def main() -> int:
    arguments = parse_args()
    if arguments.replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    if arguments.chunk_size < 1:
        raise ValueError("chunk size must be positive")
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = {run.key: load_run(run) for run in DEFAULT_RUNS}
    reference = frames[DEFAULT_RUNS[0].key]
    reference_clean = reference.loc[reference["condition"] == "clean"]
    real_ids = (
        reference_clean.loc[reference_clean["label"] == 0, "image_id"].sort_values().tolist()
    )
    synthetic_ids = {
        generator: reference_clean.loc[
            (reference_clean["label"] == 1)
            & (reference_clean["generator"] == generator),
            "image_id",
        ]
        .sort_values()
        .tolist()
        for generator in GENERATORS
    }
    if len(real_ids) != 800 or any(len(ids) != 800 for ids in synthetic_ids.values()):
        raise ValueError("expected 800 real and 800 synthetic test images per generator")

    rng = np.random.Generator(np.random.PCG64(arguments.seed))
    real_indices = rng.integers(
        0, len(real_ids), size=(arguments.replicates, len(real_ids)), dtype=np.int16
    )
    synthetic_indices = {
        generator: rng.integers(
            0,
            len(synthetic_ids[generator]),
            size=(arguments.replicates, len(synthetic_ids[generator])),
            dtype=np.int16,
        )
        for generator in GENERATORS
    }

    result_rows: list[dict[str, object]] = []
    replicate_macros: dict[tuple[str, str], np.ndarray] = {}
    point_macros: dict[tuple[str, str], float] = {}
    for run in DEFAULT_RUNS:
        frame = frames[run.key]
        conditions = ["clean"] if run.kind == "clean" else sorted(frame["condition"].unique())
        for condition in conditions:
            real_scores, synthetic_scores = score_slices(
                frame, condition, real_ids, synthetic_ids
            )
            points, replicates, macro_point, macro_replicates = macro_auc_bootstrap(
                real_scores,
                synthetic_scores,
                real_indices,
                synthetic_indices,
                chunk_size=arguments.chunk_size,
            )
            for generator in GENERATORS:
                low, high = percentile_interval(replicates[generator])
                result_rows.append(
                    {
                        "run": run.key,
                        "kind": run.kind,
                        "model": run.model,
                        "precision": run.precision,
                        "condition": condition,
                        "slice": generator,
                        "real_n": len(real_ids),
                        "synthetic_n": len(synthetic_ids[generator]),
                        "roc_auc": points[generator],
                        "ci_95_low": low,
                        "ci_95_high": high,
                        "bootstrap_replicates": arguments.replicates,
                    }
                )
            low, high = percentile_interval(macro_replicates)
            result_rows.append(
                {
                    "run": run.key,
                    "kind": run.kind,
                    "model": run.model,
                    "precision": run.precision,
                    "condition": condition,
                    "slice": "macro",
                    "real_n": len(real_ids),
                    "synthetic_n": sum(len(ids) for ids in synthetic_ids.values()),
                    "roc_auc": macro_point,
                    "ci_95_low": low,
                    "ci_95_high": high,
                    "bootstrap_replicates": arguments.replicates,
                }
            )
            replicate_macros[(run.key, condition)] = macro_replicates
            point_macros[(run.key, condition)] = macro_point
            print(f"completed {run.key}/{condition}", flush=True)

    difference_rows: list[dict[str, object]] = []

    def add_difference(
        comparison: str,
        left_run: str,
        left_condition: str,
        right_run: str,
        right_condition: str,
    ) -> None:
        left = replicate_macros[(left_run, left_condition)]
        right = replicate_macros[(right_run, right_condition)]
        differences = left - right
        low, high = percentile_interval(differences)
        difference_rows.append(
            {
                "comparison": comparison,
                "left_run": left_run,
                "left_condition": left_condition,
                "right_run": right_run,
                "right_condition": right_condition,
                "macro_auc_difference": (
                    point_macros[(left_run, left_condition)]
                    - point_macros[(right_run, right_condition)]
                ),
                "ci_95_low": low,
                "ci_95_high": high,
                "bootstrap_replicates": arguments.replicates,
            }
        )

    clean_keys = [run.key for run in DEFAULT_RUNS if run.kind == "clean"]
    for left_index, left in enumerate(clean_keys):
        for right in clean_keys[left_index + 1 :]:
            add_difference("clean_model_difference", left, "clean", right, "clean")

    for run in [item for item in DEFAULT_RUNS if item.kind == "robustness"]:
        conditions = sorted(frames[run.key]["condition"].unique())
        for condition in conditions:
            if condition == "clean":
                continue
            add_difference(
                "within_run_clean_minus_condition",
                run.key,
                "clean",
                run.key,
                condition,
            )

    clean_by_model = {
        run.model: run.key for run in DEFAULT_RUNS if run.kind == "clean"
    }
    resolution_runs = [run for run in DEFAULT_RUNS if run.kind.startswith("resolution_")]
    for run in resolution_runs:
        add_difference(
            "resolution_control_minus_original_clean",
            run.key,
            "clean",
            clean_by_model[run.model],
            "clean",
        )
    for model in sorted(clean_by_model):
        by_kind = {run.kind: run.key for run in resolution_runs if run.model == model}
        add_difference(
            "resolution_512_minus_256",
            by_kind["resolution_512"],
            "clean",
            by_kind["resolution_256"],
            "clean",
        )

    main_path = output_dir / "bootstrap-macro-auc.csv"
    difference_path = output_dir / "bootstrap-macro-auc-differences.csv"
    write_csv(main_path, result_rows)
    write_csv(difference_path, difference_rows)

    clean_macro = {
        row["model"]: format_ci(
            float(row["roc_auc"]), float(row["ci_95_low"]), float(row["ci_95_high"])
        )
        for row in result_rows
        if row["kind"] == "clean" and row["slice"] == "macro"
    }
    markdown = [
        "# Bootstrap-аналіз macro ROC-AUC",
        "",
        (
            f"Протокол: {arguments.replicates} повторів, PCG64 seed {arguments.seed}, "
            "парний стратифікований 95% percentile bootstrap."
        ),
        "",
        "## Clean FP32",
        "",
        "| Модель | Macro ROC-AUC [95% ДІ] |",
        "|---|---:|",
    ]
    markdown.extend(f"| {model} | {value} |" for model, value in clean_macro.items())
    markdown.extend(
        [
            "",
            (
                "Повні generator-specific, condition-specific і попарні результати збережено "
                "у CSV. Інтервали відображають невизначеність вибірки в межах наявної пари "
                "RAISE-1k/Synthbuster і не усувають dataset shift."
            ),
            "",
        ]
    )
    analysis_path = output_dir / "bootstrap-analysis.md"
    analysis_path.write_text("\n".join(markdown), encoding="utf-8")

    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "complete",
        "protocol": "paired_stratified_generator_macro_auc_percentile_bootstrap_v1",
        "seed": arguments.seed,
        "random_generator": "NumPy PCG64",
        "replicates": arguments.replicates,
        "confidence": 0.95,
        "real_test_count": len(real_ids),
        "synthetic_test_count_per_generator": 800,
        "generators": GENERATORS,
        "inputs": {
            str(run.path): file_sha256(run.path.resolve()) for run in DEFAULT_RUNS
        },
        "outputs": {
            main_path.name: file_sha256(main_path),
            difference_path.name: file_sha256(difference_path),
            analysis_path.name: file_sha256(analysis_path),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    (output_dir / "bootstrap-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
