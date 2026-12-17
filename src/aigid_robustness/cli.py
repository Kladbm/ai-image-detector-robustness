"""Command-line entry point for reproducible benchmark runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import sklearn
import torch
import torchvision

from .adapters import CNNDetectionAdapter
from .attack_runner import (
    aggregate_attack_metrics,
    build_attack_specs,
    load_baseline_scores,
    run_attacks,
    select_attack_rows,
    write_dataclass_csv,
)
from .manifest import (
    collect_file_hashes,
    dataset_sha256,
    file_sha256,
    load_manifest,
    validate_no_cross_split_leakage,
)
from .runner import evaluate_scores, score_manifest, write_evaluation_csv, write_score_csv
from .source_preprocess import source_preprocess_id, validate_source_preprocess
from .transfer_runner import (
    aggregate_transfer_metrics,
    load_artifact_records,
    load_whitebox_attack_scores,
    regenerate_artifacts,
    score_transfer_artifacts,
)
from .transfer_runner import (
    write_dataclass_csv as write_transfer_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aigid-robustness")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="score a manifest and compute robustness metrics")
    run.add_argument(
        "--detector",
        choices=["cnndetection", "universalfakedetect", "community_forensics"],
        required=True,
    )
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument(
        "--backbone-checkpoint",
        type=Path,
        help="required local CLIP checkpoint for UniversalFakeDetect",
    )
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--data-root", type=Path)
    run.add_argument("--device", default=None)
    run.add_argument(
        "--amp",
        action="store_true",
        help="use CUDA float16 autocast for faster inference and record it in metadata",
    )
    run.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="print progress after this many source images (default: 100)",
    )
    run.add_argument(
        "--allow-smoke-leakage",
        action="store_true",
        help="allow repeated source images across splits for engineering smoke tests only",
    )
    run.add_argument(
        "--overwrite",
        action="store_true",
        help="replace result files in a non-empty output directory",
    )

    attack = subparsers.add_parser("attack", help="run white-box FGSM/PGD evasion attacks")
    attack.add_argument(
        "--detector",
        choices=["cnndetection", "universalfakedetect", "community_forensics"],
        required=True,
    )
    attack.add_argument("--checkpoint", type=Path, required=True)
    attack.add_argument("--backbone-checkpoint", type=Path)
    attack.add_argument("--manifest", type=Path, required=True)
    attack.add_argument("--baseline-dir", type=Path, required=True)
    attack.add_argument("--protocol", type=Path, required=True)
    attack.add_argument("--output-dir", type=Path, required=True)
    attack.add_argument("--phase", choices=["pilot", "final"], default="pilot")
    attack.add_argument("--data-root", type=Path)
    attack.add_argument("--device", default=None)
    attack.add_argument("--method", choices=["fgsm", "pgd"], action="append")
    attack.add_argument("--epsilon-255", type=int, action="append")
    attack.add_argument("--progress-every", type=int, default=10)
    attack.add_argument("--score-tolerance", type=float, default=1e-5)
    attack.add_argument(
        "--pilot-max-per-generator",
        type=int,
        help="thermal pre-pilot override; valid only with --phase pilot",
    )
    attack.add_argument("--overwrite", action="store_true")

    transfer_generate = subparsers.add_parser(
        "transfer-generate",
        help="regenerate and hash-verify saved white-box PNG artifacts",
    )
    _add_detector_arguments(transfer_generate)
    transfer_generate.add_argument("--manifest", type=Path, required=True)
    transfer_generate.add_argument("--whitebox-dir", type=Path, required=True)
    transfer_generate.add_argument("--protocol", type=Path, required=True)
    transfer_generate.add_argument("--output-dir", type=Path, required=True)
    transfer_generate.add_argument("--data-root", type=Path)
    transfer_generate.add_argument("--device", default=None)
    transfer_generate.add_argument("--attack-id", action="append", required=True)
    transfer_generate.add_argument("--progress-every", type=int, default=10)
    transfer_generate.add_argument("--score-tolerance", type=float, default=1e-5)
    transfer_generate.add_argument("--overwrite", action="store_true")

    transfer_score = subparsers.add_parser(
        "transfer-score",
        help="score fixed source adversarial PNGs with one target detector",
    )
    _add_detector_arguments(transfer_score)
    transfer_score.add_argument("--target-baseline-dir", type=Path, required=True)
    transfer_score.add_argument("--artifact-dir", type=Path, required=True)
    transfer_score.add_argument("--protocol", type=Path, required=True)
    transfer_score.add_argument("--output-dir", type=Path, required=True)
    transfer_score.add_argument("--device", default=None)
    transfer_score.add_argument("--progress-every", type=int, default=10)
    transfer_score.add_argument("--score-tolerance", type=float, default=1e-5)
    transfer_score.add_argument("--overwrite", action="store_true")
    return parser


def _add_detector_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--detector",
        choices=["cnndetection", "universalfakedetect", "community_forensics"],
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path)


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.progress_every < 1:
        raise ValueError("--progress-every must be at least 1")

    if arguments.command == "attack":
        return _run_attack_command(arguments)
    if arguments.command == "transfer-generate":
        return _run_transfer_generate_command(arguments)
    if arguments.command == "transfer-score":
        return _run_transfer_score_command(arguments)
    if arguments.command != "run":
        raise ValueError(f"unsupported command: {arguments.command}")

    output_dir = arguments.output_dir.resolve()
    if output_dir.is_dir() and any(output_dir.iterdir()) and not arguments.overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; pass --overwrite to replace results"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    protocol = _load_protocol(arguments.protocol)
    rows = load_manifest(arguments.manifest, data_root=arguments.data_root)
    content_hashes = collect_file_hashes(rows)
    if not arguments.allow_smoke_leakage:
        validate_no_cross_split_leakage(rows, content_hashes=content_hashes)
    detector = _build_detector(arguments, use_amp=arguments.amp)
    print(f"scoring {len(rows)} images under {len(protocol['conditions'])} conditions")

    def report_progress(completed: int, total: int) -> None:
        if completed == total or completed % arguments.progress_every == 0:
            print(f"progress: {completed}/{total} source images", flush=True)

    scores = score_manifest(
        rows,
        detector,
        protocol["conditions"],
        source_preprocess=protocol.get("source_preprocess"),
        progress=report_progress,
    )
    threshold, evaluations = evaluate_scores(scores)

    write_score_csv(scores, output_dir / "scores.csv")
    write_evaluation_csv(evaluations, output_dir / "metrics.csv")
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "detector": detector.name,
        "device": str(detector.device),
        "automatic_mixed_precision": detector.use_amp,
        "threshold": threshold,
        "manifest": str(arguments.manifest.resolve()),
        "manifest_sha256": file_sha256(arguments.manifest),
        "dataset_sha256": dataset_sha256(rows, content_hashes=content_hashes),
        "dataset_image_count": len(rows),
        "allow_smoke_leakage": arguments.allow_smoke_leakage,
        "protocol": str(arguments.protocol.resolve()),
        "protocol_sha256": file_sha256(arguments.protocol),
        "source_preprocess": protocol.get("source_preprocess"),
        "source_preprocess_id": source_preprocess_id(protocol.get("source_preprocess")),
        "checkpoint": str(arguments.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(arguments.checkpoint),
        "backbone_checkpoint": (
            str(arguments.backbone_checkpoint.resolve())
            if arguments.backbone_checkpoint is not None
            else None
        ),
        "backbone_checkpoint_sha256": (
            file_sha256(arguments.backbone_checkpoint)
            if arguments.backbone_checkpoint is not None
            else None
        ),
        "benchmark_code_sha256": _tree_sha256(Path(__file__).resolve().parent),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "scikit_learn": sklearn.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_device": (
            torch.cuda.get_device_name(detector.device) if detector.device.type == "cuda" else None
        ),
        "record_count": len(scores),
        "evaluation_count": len(evaluations),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"detector: {detector.name}")
    print(f"device: {detector.device}")
    print(f"threshold: {threshold:.8f}")
    print(f"scores: {len(scores)}")
    print(f"evaluation rows: {len(evaluations)}")
    print(f"output: {output_dir}")
    return 0


def _load_protocol(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        protocol = json.load(stream)
    conditions = protocol.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("protocol must contain a non-empty conditions list")
    protocol["source_preprocess"] = validate_source_preprocess(
        protocol.get("source_preprocess")
    )
    return protocol


def _run_attack_command(arguments: argparse.Namespace) -> int:
    if arguments.score_tolerance < 0.0:
        raise ValueError("--score-tolerance must be non-negative")
    if arguments.pilot_max_per_generator is not None:
        if arguments.phase != "pilot":
            raise ValueError("--pilot-max-per-generator is valid only for pilot")
        if arguments.pilot_max_per_generator < 1:
            raise ValueError("--pilot-max-per-generator must be at least 1")
    output_dir = arguments.output_dir.resolve()
    if output_dir.is_dir() and any(output_dir.iterdir()) and not arguments.overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; pass --overwrite to replace results"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    protocol = _load_attack_protocol(arguments.protocol)
    rows = load_manifest(arguments.manifest, data_root=arguments.data_root)
    content_hashes = collect_file_hashes(rows)
    validate_no_cross_split_leakage(rows, content_hashes=content_hashes)
    current_manifest_sha256 = file_sha256(arguments.manifest)
    current_dataset_sha256 = dataset_sha256(rows, content_hashes=content_hashes)

    baseline_dir = arguments.baseline_dir.resolve()
    baseline_metadata_path = baseline_dir / "metadata.json"
    baseline_scores_path = baseline_dir / "scores.csv"
    baseline_metadata = _load_json(baseline_metadata_path)
    baseline_scores = load_baseline_scores(baseline_scores_path)
    if set(baseline_scores) != {row.image_id for row in rows}:
        raise ValueError("baseline scores do not contain exactly the manifest image IDs")
    if baseline_metadata.get("automatic_mixed_precision") is not False:
        raise ValueError("attack baseline must be an FP32 run")
    if baseline_metadata.get("manifest_sha256") != current_manifest_sha256:
        raise ValueError("baseline manifest hash does not match the current manifest")
    if baseline_metadata.get("dataset_sha256") != current_dataset_sha256:
        raise ValueError("baseline dataset fingerprint does not match the current dataset")
    if int(baseline_metadata.get("record_count", -1)) != len(rows):
        raise ValueError("baseline record count does not match the manifest")

    detector = _build_detector(arguments, use_amp=False)
    if baseline_metadata.get("detector") != detector.name:
        raise ValueError("baseline detector does not match the selected detector")
    threshold = float(baseline_metadata["threshold"])
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("baseline threshold is invalid")
    protocol_threshold = float(protocol["fixed_clean_thresholds"][detector.name])
    if threshold != protocol_threshold:
        raise ValueError("protocol threshold does not exactly match baseline metadata")
    if baseline_metadata.get("checkpoint_sha256") != file_sha256(arguments.checkpoint):
        raise ValueError("checkpoint hash does not match the clean baseline")
    if (
        arguments.backbone_checkpoint is not None
        and baseline_metadata.get("backbone_checkpoint_sha256")
        != file_sha256(arguments.backbone_checkpoint)
    ):
        raise ValueError("backbone checkpoint hash does not match the clean baseline")

    phase_config = dict(protocol[arguments.phase])
    if arguments.pilot_max_per_generator is not None:
        phase_config["clean_correct_synthetic_images_per_generator"] = (
            arguments.pilot_max_per_generator
        )
    selected_rows, selections = select_attack_rows(
        rows,
        baseline_scores,
        threshold=threshold,
        seed=int(protocol["seed"]),
        phase=arguments.phase,
        phase_config=phase_config,
    )
    specs = build_attack_specs(
        protocol,
        methods=set(arguments.method) if arguments.method else None,
        epsilon_levels=set(arguments.epsilon_255) if arguments.epsilon_255 else None,
    )
    write_dataclass_csv(selections, output_dir / "selection.csv")

    def report_progress(completed: int, total: int) -> None:
        if completed == total or completed % arguments.progress_every == 0:
            print(f"attack progress: {completed}/{total}", flush=True)

    print(
        f"attacking {sum(row.eligible and row.selected for row in selections)} "
        f"clean-correct images with {len(specs)} configurations",
        flush=True,
    )
    attack_records = run_attacks(
        selected_rows,
        detector,
        baseline_scores,
        threshold=threshold,
        specs=specs,
        global_seed=int(protocol["seed"]),
        score_tolerance=arguments.score_tolerance,
        progress=report_progress,
    )
    metrics = aggregate_attack_metrics(attack_records, selections)
    write_dataclass_csv(attack_records, output_dir / "attack_scores.csv")
    write_dataclass_csv(metrics, output_dir / "attack_metrics.csv")

    metadata = _environment_metadata(detector)
    metadata.update(
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "status": "complete",
            "phase": arguments.phase,
            "precision": "fp32",
            "threshold": threshold,
            "manifest": str(arguments.manifest.resolve()),
            "manifest_sha256": current_manifest_sha256,
            "dataset_sha256": current_dataset_sha256,
            "protocol": str(arguments.protocol.resolve()),
            "protocol_sha256": file_sha256(arguments.protocol),
            "baseline_metadata": str(baseline_metadata_path),
            "baseline_metadata_sha256": file_sha256(baseline_metadata_path),
            "baseline_scores": str(baseline_scores_path),
            "baseline_scores_sha256": file_sha256(baseline_scores_path),
            "checkpoint_sha256": file_sha256(arguments.checkpoint),
            "backbone_checkpoint_sha256": (
                file_sha256(arguments.backbone_checkpoint)
                if arguments.backbone_checkpoint is not None
                else None
            ),
            "benchmark_code_sha256": _tree_sha256(Path(__file__).resolve().parent),
            "selection_count": sum(row.selected for row in selections),
            "eligible_count": sum(row.selected and row.eligible for row in selections),
            "attack_configuration_count": len(specs),
            "attack_record_count": len(attack_records),
            "pilot_max_per_generator_override": arguments.pilot_max_per_generator,
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"output: {output_dir}")
    return 0


def _run_transfer_generate_command(arguments: argparse.Namespace) -> int:
    if arguments.score_tolerance < 0.0:
        raise ValueError("--score-tolerance must be non-negative")
    output_dir = _prepare_output_directory(arguments.output_dir, arguments.overwrite)
    protocol = _load_json(arguments.protocol)
    require_whitebox_hash_match = _transfer_requires_whitebox_hash_match(protocol)

    rows = load_manifest(arguments.manifest, data_root=arguments.data_root)
    content_hashes = collect_file_hashes(rows)
    validate_no_cross_split_leakage(rows, content_hashes=content_hashes)
    current_manifest_sha256 = file_sha256(arguments.manifest)
    current_dataset_sha256 = dataset_sha256(rows, content_hashes=content_hashes)

    whitebox_dir = arguments.whitebox_dir.resolve()
    whitebox_metadata_path = whitebox_dir / "metadata.json"
    whitebox_scores_path = whitebox_dir / "attack_scores.csv"
    whitebox_metadata = _load_json(whitebox_metadata_path)
    if whitebox_metadata.get("status") != "complete" or whitebox_metadata.get("phase") != "final":
        raise ValueError("white-box source must be a complete final run")
    if whitebox_metadata.get("manifest_sha256") != current_manifest_sha256:
        raise ValueError("white-box manifest hash does not match")
    if whitebox_metadata.get("dataset_sha256") != current_dataset_sha256:
        raise ValueError("white-box dataset fingerprint does not match")

    detector = _build_detector(arguments, use_amp=False)
    if whitebox_metadata.get("detector") != detector.name:
        raise ValueError("white-box source detector does not match")
    if whitebox_metadata.get("checkpoint_sha256") != file_sha256(arguments.checkpoint):
        raise ValueError("source checkpoint hash does not match white-box metadata")
    if (
        arguments.backbone_checkpoint is not None
        and whitebox_metadata.get("backbone_checkpoint_sha256")
        != file_sha256(arguments.backbone_checkpoint)
    ):
        raise ValueError("source backbone hash does not match white-box metadata")

    requested_ids = set(arguments.attack_id)
    if any(attack_id.endswith("_e0") for attack_id in requested_ids):
        raise ValueError("epsilon=0 is not part of the transfer protocol")
    all_records = load_whitebox_attack_scores(whitebox_scores_path)
    records = [record for record in all_records if record.attack_id in requested_ids]
    found_ids = {record.attack_id for record in records}
    if found_ids != requested_ids:
        raise ValueError(
            f"requested attack IDs do not match white-box rows: "
            f"requested={sorted(requested_ids)}, found={sorted(found_ids)}"
        )

    def report_progress(completed: int, total: int) -> None:
        if completed == total or completed % arguments.progress_every == 0:
            print(f"artifact progress: {completed}/{total}", flush=True)

    print(
        f"regenerating {len(records)} hash-verified artifacts from {detector.name}",
        flush=True,
    )
    artifacts = regenerate_artifacts(
        rows,
        detector,
        records,
        output_dir / "artifacts",
        score_tolerance=arguments.score_tolerance,
        require_whitebox_hash_match=require_whitebox_hash_match,
        require_whitebox_score_match=require_whitebox_hash_match,
        progress=report_progress,
    )
    artifact_index = output_dir / "artifacts.csv"
    write_transfer_csv(artifacts, artifact_index)
    metadata = _environment_metadata(detector)
    metadata.update(
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "status": "complete",
            "kind": "transfer_artifact_cache",
            "precision": "fp32",
            "protocol": str(arguments.protocol.resolve()),
            "protocol_sha256": file_sha256(arguments.protocol),
            "manifest": str(arguments.manifest.resolve()),
            "manifest_sha256": current_manifest_sha256,
            "dataset_sha256": current_dataset_sha256,
            "whitebox_metadata": str(whitebox_metadata_path),
            "whitebox_metadata_sha256": file_sha256(whitebox_metadata_path),
            "whitebox_scores": str(whitebox_scores_path),
            "whitebox_scores_sha256": file_sha256(whitebox_scores_path),
            "checkpoint_sha256": file_sha256(arguments.checkpoint),
            "backbone_checkpoint_sha256": (
                file_sha256(arguments.backbone_checkpoint)
                if arguments.backbone_checkpoint is not None
                else None
            ),
            "attack_ids": sorted(requested_ids),
            "artifact_count": len(artifacts),
            "verified_artifact_count": sum(artifact.hash_verified for artifact in artifacts),
            "whitebox_hash_match_count": sum(
                artifact.whitebox_hash_match for artifact in artifacts
            ),
            "source_decision_match_count": sum(
                artifact.source_decision_matches_whitebox for artifact in artifacts
            ),
            "max_source_adversarial_score_delta": max(
                artifact.source_adversarial_score_delta for artifact in artifacts
            ),
            "requires_whitebox_hash_match": require_whitebox_hash_match,
            "requires_whitebox_score_match": require_whitebox_hash_match,
            "artifact_index_sha256": file_sha256(artifact_index),
            "benchmark_code_sha256": _tree_sha256(Path(__file__).resolve().parent),
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"output: {output_dir}")
    return 0


def _run_transfer_score_command(arguments: argparse.Namespace) -> int:
    if arguments.score_tolerance < 0.0:
        raise ValueError("--score-tolerance must be non-negative")
    output_dir = _prepare_output_directory(arguments.output_dir, arguments.overwrite)
    protocol = _load_json(arguments.protocol)
    _transfer_requires_whitebox_hash_match(protocol)

    artifact_dir = arguments.artifact_dir.resolve()
    artifact_metadata_path = artifact_dir / "metadata.json"
    artifact_index_path = artifact_dir / "artifacts.csv"
    artifact_metadata = _load_json(artifact_metadata_path)
    if (
        artifact_metadata.get("status") != "complete"
        or artifact_metadata.get("kind") != "transfer_artifact_cache"
    ):
        raise ValueError("artifact cache is not complete")
    if artifact_metadata.get("protocol_sha256") != file_sha256(arguments.protocol):
        raise ValueError("artifact cache uses a different transfer protocol")
    if artifact_metadata.get("artifact_index_sha256") != file_sha256(artifact_index_path):
        raise ValueError("artifact cache index hash does not match metadata")
    artifacts = load_artifact_records(artifact_index_path)
    if int(artifact_metadata.get("artifact_count", -1)) != len(artifacts):
        raise ValueError("artifact cache count does not match metadata")

    baseline_dir = arguments.target_baseline_dir.resolve()
    baseline_metadata_path = baseline_dir / "metadata.json"
    baseline_scores_path = baseline_dir / "scores.csv"
    baseline_metadata = _load_json(baseline_metadata_path)
    baseline_scores = load_baseline_scores(baseline_scores_path)
    if baseline_metadata.get("automatic_mixed_precision") is not False:
        raise ValueError("transfer target baseline must be an FP32 run")
    if baseline_metadata.get("manifest_sha256") != artifact_metadata.get("manifest_sha256"):
        raise ValueError("target baseline manifest differs from artifact cache")
    if baseline_metadata.get("dataset_sha256") != artifact_metadata.get("dataset_sha256"):
        raise ValueError("target baseline dataset differs from artifact cache")

    detector = _build_detector(arguments, use_amp=False)
    if baseline_metadata.get("detector") != detector.name:
        raise ValueError("target baseline detector does not match")
    if baseline_metadata.get("checkpoint_sha256") != file_sha256(arguments.checkpoint):
        raise ValueError("target checkpoint hash does not match baseline")
    if (
        arguments.backbone_checkpoint is not None
        and baseline_metadata.get("backbone_checkpoint_sha256")
        != file_sha256(arguments.backbone_checkpoint)
    ):
        raise ValueError("target backbone hash does not match baseline")
    threshold = float(baseline_metadata["threshold"])
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("target threshold is invalid")

    def report_progress(completed: int, total: int) -> None:
        if completed == total or completed % arguments.progress_every == 0:
            print(f"transfer progress: {completed}/{total}", flush=True)

    print(
        f"scoring {len(artifacts)} fixed artifacts with target {detector.name}",
        flush=True,
    )
    scores = score_transfer_artifacts(
        artifacts,
        detector,
        baseline_scores,
        target_threshold=threshold,
        score_tolerance=arguments.score_tolerance,
        progress=report_progress,
    )
    source_detectors = {artifact.source_detector for artifact in artifacts}
    if len(source_detectors) != 1:
        raise ValueError("artifact cache must contain exactly one source detector")
    source_detector = next(iter(source_detectors))
    if source_detector == detector.name:
        by_key = {(artifact.image_id, artifact.attack_id): artifact for artifact in artifacts}
        for score in scores:
            source = by_key[(score.image_id, score.attack_id)]
            if (
                abs(score.target_adversarial_score - source.source_adversarial_score)
                > arguments.score_tolerance
                or score.target_success != source.source_whitebox_success
            ):
                raise ValueError(f"diagonal transfer mismatch for {score.image_id}/{score.attack_id}")

    metrics = aggregate_transfer_metrics(scores)
    score_path = output_dir / "transfer_scores.csv"
    metric_path = output_dir / "transfer_metrics.csv"
    write_transfer_csv(scores, score_path)
    write_transfer_csv(metrics, metric_path)
    metadata = _environment_metadata(detector)
    metadata.update(
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "status": "complete",
            "kind": "transfer_score",
            "precision": "fp32",
            "source_detector": source_detector,
            "target_detector": detector.name,
            "protocol": str(arguments.protocol.resolve()),
            "protocol_sha256": file_sha256(arguments.protocol),
            "artifact_metadata": str(artifact_metadata_path),
            "artifact_metadata_sha256": file_sha256(artifact_metadata_path),
            "artifact_index": str(artifact_index_path),
            "artifact_index_sha256": file_sha256(artifact_index_path),
            "target_baseline_metadata": str(baseline_metadata_path),
            "target_baseline_metadata_sha256": file_sha256(baseline_metadata_path),
            "target_baseline_scores": str(baseline_scores_path),
            "target_baseline_scores_sha256": file_sha256(baseline_scores_path),
            "checkpoint_sha256": file_sha256(arguments.checkpoint),
            "backbone_checkpoint_sha256": (
                file_sha256(arguments.backbone_checkpoint)
                if arguments.backbone_checkpoint is not None
                else None
            ),
            "threshold": threshold,
            "attack_ids": sorted({artifact.attack_id for artifact in artifacts}),
            "score_count": len(scores),
            "metric_count": len(metrics),
            "diagonal_control": source_detector == detector.name,
            "transfer_scores_sha256": file_sha256(score_path),
            "transfer_metrics_sha256": file_sha256(metric_path),
            "benchmark_code_sha256": _tree_sha256(Path(__file__).resolve().parent),
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"output: {output_dir}")
    return 0


def _prepare_output_directory(path: Path, overwrite: bool) -> Path:
    output_dir = path.resolve()
    if output_dir.is_dir() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; pass --overwrite to replace results"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _transfer_requires_whitebox_hash_match(protocol: dict[str, Any]) -> bool:
    protocol_id = protocol.get("protocol_id")
    rule = protocol.get("artifact_identity_rule")
    if protocol_id == "aigid-transfer-evasion-v1":
        if rule != "regenerated_sha256_must_equal_whitebox_artifact_sha256":
            raise ValueError("transfer v1 requires exact white-box artifact hashes")
        return True
    if protocol_id == "aigid-transfer-evasion-v2":
        if rule != "new_saved_lineage_with_whitebox_decision_reproduction":
            raise ValueError("transfer v2 artifact identity rule is invalid")
        return False
    raise ValueError("unexpected transfer protocol ID")


def _build_detector(arguments: argparse.Namespace, *, use_amp: bool) -> Any:
    if arguments.detector == "cnndetection":
        if arguments.backbone_checkpoint is not None:
            raise ValueError("--backbone-checkpoint is not used by CNNDetection")
        return CNNDetectionAdapter(
            arguments.checkpoint,
            device=arguments.device,
            use_amp=use_amp,
        )
    if arguments.detector == "universalfakedetect":
        from .adapters.universalfakedetect import UniversalFakeDetectAdapter

        if arguments.backbone_checkpoint is None:
            raise ValueError("--backbone-checkpoint is required for UniversalFakeDetect")
        return UniversalFakeDetectAdapter(
            arguments.checkpoint,
            arguments.backbone_checkpoint,
            device=arguments.device,
            use_amp=use_amp,
        )

    from .adapters.community_forensics import CommunityForensicsAdapter

    if arguments.backbone_checkpoint is not None:
        raise ValueError("--backbone-checkpoint is not used by Community Forensics")
    return CommunityForensicsAdapter(
        arguments.checkpoint,
        device=arguments.device,
        use_amp=use_amp,
    )


def _load_attack_protocol(path: Path) -> dict[str, Any]:
    protocol = _load_json(path)
    required = {
        "seed",
        "pilot",
        "final",
        "epsilon_pixel_levels",
        "fgsm",
        "pgd",
        "fixed_clean_thresholds",
    }
    missing = required - set(protocol)
    if missing:
        raise ValueError(f"attack protocol is missing fields: {sorted(missing)}")
    return protocol


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"JSON object required: {path}")
    return payload


def _environment_metadata(detector: Any) -> dict[str, Any]:
    return {
        "detector": detector.name,
        "device": str(detector.device),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "scikit_learn": sklearn.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_device": (
            torch.cuda.get_device_name(detector.device) if detector.device.type == "cuda" else None
        ),
    }


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()
