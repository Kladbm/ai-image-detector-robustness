"""Run resumable artifact generation and source-to-target transfer scoring."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODELS = {
    "cnndetection": {
        "detector": "cnndetection",
        "checkpoint": "models/weights/cnndetection/blur_jpg_prob0.5.pth",
        "baseline": "outputs/cnndetection-synthbuster-clean-fp32",
    },
    "universalfakedetect": {
        "detector": "universalfakedetect",
        "checkpoint": "models/weights/universalfakedetect/fc_weights.pth",
        "backbone": "models/weights/clip/ViT-L-14.pt",
        "baseline": "outputs/universalfakedetect-synthbuster-clean-fp32",
    },
    "community-forensics-224": {
        "detector": "community_forensics",
        "checkpoint": "models/weights/community_forensics_224/model.safetensors",
        "baseline": "outputs/community-forensics-224-synthbuster-clean-fp32",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["fgsm", "pgd"], required=True)
    parser.add_argument("--epsilon-255", type=int, action="append", required=True)
    parser.add_argument("--source", choices=list(MODELS), action="append")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--protocol", default="configs/transfer_attack_protocol_v2.json")
    parser.add_argument("--manifest", default="data/manifests/synthbuster_raise1k.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def complete(directory: Path, kind: str) -> bool:
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return metadata.get("status") == "complete" and metadata.get("kind") == kind


def nonempty(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())


def run(command: list[str], *, dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def detector_arguments(config: dict[str, str]) -> list[str]:
    arguments = [
        "--detector",
        config["detector"],
        "--checkpoint",
        config["checkpoint"],
    ]
    if "backbone" in config:
        arguments.extend(["--backbone-checkpoint", config["backbone"]])
    return arguments


def whitebox_directory(source: str, method: str, epsilon: int) -> Path:
    if method == "fgsm":
        return Path("outputs") / f"{source}-adversarial-final-fgsm-e0-e8"
    return Path("outputs") / f"{source}-adversarial-final-pgd-e{epsilon}"


def main() -> int:
    arguments = build_parser().parse_args()
    if arguments.progress_every < 1:
        raise ValueError("--progress-every must be at least 1")
    levels = sorted(set(arguments.epsilon_255))
    if any(level not in {1, 2, 4, 8} for level in levels):
        raise ValueError("transfer epsilon must be one of 1, 2, 4, or 8")
    sources = arguments.source or list(MODELS)

    for source in sources:
        source_config = MODELS[source]
        for epsilon in levels:
            attack_id = f"{arguments.method}_e{epsilon}"
            artifact_dir = (
                Path("outputs")
                / f"transfer-artifacts-{source}-{arguments.method}-e{epsilon}"
            )
            if complete(artifact_dir, "transfer_artifact_cache") and not arguments.overwrite:
                print(f"skip complete artifact cache: {artifact_dir}", flush=True)
            else:
                command = [
                    sys.executable,
                    "-m",
                    "aigid_robustness",
                    "transfer-generate",
                    *detector_arguments(source_config),
                    "--manifest",
                    arguments.manifest,
                    "--whitebox-dir",
                    str(whitebox_directory(source, arguments.method, epsilon)),
                    "--protocol",
                    arguments.protocol,
                    "--output-dir",
                    str(artifact_dir),
                    "--device",
                    arguments.device,
                    "--attack-id",
                    attack_id,
                    "--progress-every",
                    str(arguments.progress_every),
                ]
                if arguments.overwrite or nonempty(artifact_dir):
                    command.append("--overwrite")
                run(command, dry_run=arguments.dry_run)

            for target, target_config in MODELS.items():
                score_dir = (
                    Path("outputs")
                    / f"transfer-{source}-to-{target}-{arguments.method}-e{epsilon}"
                )
                if complete(score_dir, "transfer_score") and not arguments.overwrite:
                    print(f"skip complete transfer score: {score_dir}", flush=True)
                    continue
                command = [
                    sys.executable,
                    "-m",
                    "aigid_robustness",
                    "transfer-score",
                    *detector_arguments(target_config),
                    "--target-baseline-dir",
                    target_config["baseline"],
                    "--artifact-dir",
                    str(artifact_dir),
                    "--protocol",
                    arguments.protocol,
                    "--output-dir",
                    str(score_dir),
                    "--device",
                    arguments.device,
                    "--progress-every",
                    str(arguments.progress_every),
                ]
                if arguments.overwrite or nonempty(score_dir):
                    command.append("--overwrite")
                run(command, dry_run=arguments.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
