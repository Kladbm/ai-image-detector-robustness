"""Evaluate whether transfer to CNNDetection is explained by random noise.

The control uses the exact source/target clean-correct intersections from the
completed transfer runs.  Each original image receives one deterministic
independent uniform perturbation in [-epsilon, +epsilon], followed by the same
lossless 8-bit RGB PNG roundtrip used by the transfer experiment.  Existing
attack artifacts and results are read-only inputs and are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

from aigid_robustness.adapters import CNNDetectionAdapter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "random_noise_transfer_control.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "random-noise-transfer-control-cnndetection"
EXPECTED_ATTACK_IDS = {
    *(f"fgsm_e{level}" for level in (1, 2, 4, 8)),
    *(f"pgd_e{level}" for level in (1, 2, 4, 8)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def stable_seed(base_seed: int, image_id: str, epsilon_255: int) -> int:
    payload = f"{base_seed}:{image_id}:{epsilon_255}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def random_noise_png(
    image: Image.Image,
    *,
    epsilon_255: int,
    seed: int,
) -> tuple[Image.Image, bytes, float]:
    """Apply deterministic uniform noise and return the decoded PNG image."""

    if epsilon_255 < 1:
        raise ValueError("epsilon_255 must be positive")
    original = np.asarray(image.convert("RGB"), dtype=np.uint8)
    epsilon = epsilon_255 / 255.0
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = rng.uniform(-epsilon, epsilon, size=original.shape)
    perturbed = np.clip(original.astype(np.float64) / 255.0 + noise, 0.0, 1.0)
    quantized = np.rint(perturbed * 255.0).astype(np.uint8)
    actual_levels = int(
        np.abs(quantized.astype(np.int16) - original.astype(np.int16)).max()
    )
    if actual_levels > epsilon_255:
        raise RuntimeError(
            f"quantized random noise exceeds the L-infinity budget: "
            f"{actual_levels} > {epsilon_255}"
        )
    output = io.BytesIO()
    Image.fromarray(quantized, mode="RGB").save(output, format="PNG")
    payload = output.getvalue()
    with Image.open(io.BytesIO(payload)) as decoded:
        roundtripped = decoded.convert("RGB").copy()
    if not np.array_equal(np.asarray(roundtripped), quantized):
        raise RuntimeError("PNG roundtrip changed random-noise pixels")
    return roundtripped, payload, actual_levels / 255.0


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("invalid Wilson interval counts")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_manifest_paths(path: Path) -> dict[str, tuple[Path, str]]:
    result: dict[str, tuple[Path, str]] = {}
    for row in read_csv(path):
        if row["split"] != "test" or int(row["label"]) != 1:
            continue
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = (path.parent / image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        result[row["image_id"]] = (image_path, row["generator"])
    return result


def load_baseline_scores(path: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in read_csv(path):
        if row["split"] == "test" and row["condition"] == "clean":
            result[row["image_id"]] = float(row["score"])
    if not result:
        raise ValueError("target baseline scores are empty")
    return result


def load_intersection_ids(source_slug: str, target_slug: str) -> tuple[set[str], list[Path]]:
    pattern = f"transfer-{source_slug}-to-{target_slug}-*"
    directories = sorted((ROOT / "outputs").glob(pattern))
    score_files = [directory / "transfer_scores.csv" for directory in directories]
    score_files = [path for path in score_files if path.is_file()]
    if not score_files:
        raise FileNotFoundError(f"no transfer score files match {pattern}")
    by_attack: dict[str, set[str]] = {}
    for path in score_files:
        for row in read_csv(path):
            attack_id = row["attack_id"]
            if attack_id not in EXPECTED_ATTACK_IDS:
                continue
            if parse_bool(row["source_clean_correct"]) and parse_bool(
                row["target_clean_correct"]
            ):
                by_attack.setdefault(attack_id, set()).add(row["image_id"])
            else:
                by_attack.setdefault(attack_id, set())
    if set(by_attack) != EXPECTED_ATTACK_IDS:
        raise ValueError(
            f"incomplete attack coverage for {source_slug}: "
            f"{sorted(set(by_attack) ^ EXPECTED_ATTACK_IDS)}"
        )
    reference = by_attack[min(by_attack)]
    for attack_id, image_ids in by_attack.items():
        if image_ids != reference:
            raise ValueError(
                f"clean-correct intersection changes for {source_slug}/{attack_id}"
            )
    return reference, score_files


def load_attack_metrics(
    path: Path,
    *,
    sources: set[str],
    target: str,
) -> dict[tuple[str, str, int], dict[str, float | int]]:
    result: dict[tuple[str, str, int], dict[str, float | int]] = {}
    for row in read_csv(path):
        if (
            row["source_detector"] not in sources
            or row["target_detector"] != target
            or row["generator"] != "all"
        ):
            continue
        method, raw_epsilon = row["attack_id"].split("_e", 1)
        key = (row["source_detector"], method, int(raw_epsilon))
        result[key] = {
            "intersection_n": int(row["intersection_count"]),
            "success_count": int(row["success_count"]),
            "asr": float(row["transfer_asr"]),
            "wilson_low": float(row["wilson_low"]),
            "wilson_high": float(row["wilson_high"]),
        }
    return result


def format_float(value: float) -> str:
    return f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = args.output_dir.resolve()
    if output_dir.is_dir() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; use --overwrite"
        )

    budgets = [int(value) for value in config["epsilon_pixel_levels"]]
    if budgets != [1, 2, 4, 8]:
        raise ValueError("control budgets must be exactly 1, 2, 4, and 8")
    sources = config["sources"]
    target_detector_name = config["target_detector"]
    if target_detector_name != "cnndetection_blur_jpg_prob0.5":
        raise ValueError("this control is intentionally restricted to CNNDetection")

    manifest_path = (ROOT / config["manifest"]).resolve()
    baseline_dir = (ROOT / config["target_baseline_dir"]).resolve()
    baseline_metadata_path = baseline_dir / "metadata.json"
    baseline_scores_path = baseline_dir / "scores.csv"
    checkpoint_path = (ROOT / config["target_checkpoint"]).resolve()
    transfer_overall_path = (ROOT / config["transfer_overall"]).resolve()
    baseline_metadata = json.loads(baseline_metadata_path.read_text(encoding="utf-8"))
    target_threshold = float(baseline_metadata["threshold"])
    if baseline_metadata["detector"] != target_detector_name:
        raise ValueError("target baseline detector mismatch")
    if sha256(checkpoint_path) != baseline_metadata["checkpoint_sha256"]:
        raise ValueError("CNNDetection checkpoint hash mismatch")

    manifest = load_manifest_paths(manifest_path)
    baseline_scores = load_baseline_scores(baseline_scores_path)
    intersections: dict[str, set[str]] = {}
    transfer_score_files: list[Path] = []
    source_names = {source["detector"] for source in sources}
    for source in sources:
        image_ids, score_files = load_intersection_ids(source["slug"], "cnndetection")
        expected_n = int(source["expected_intersection_n"])
        if len(image_ids) != expected_n:
            raise ValueError(
                f"unexpected intersection size for {source['slug']}: "
                f"{len(image_ids)} != {expected_n}"
            )
        intersections[source["detector"]] = image_ids
        transfer_score_files.extend(score_files)

    attack_metrics = load_attack_metrics(
        transfer_overall_path,
        sources=source_names,
        target=target_detector_name,
    )
    expected_metric_keys = {
        (source["detector"], method, epsilon)
        for source in sources
        for method in config["comparison_methods"]
        for epsilon in budgets
    }
    if set(attack_metrics) != expected_metric_keys:
        raise ValueError("existing transfer metric coverage is incomplete")

    unique_ids = sorted(set().union(*intersections.values()))
    for image_id in unique_ids:
        if image_id not in manifest or image_id not in baseline_scores:
            raise ValueError(f"missing manifest or baseline row for {image_id}")
        if baseline_scores[image_id] < target_threshold:
            raise ValueError(f"intersection includes target-incorrect image {image_id}")

    started = time.perf_counter()
    detector = CNNDetectionAdapter(checkpoint_path, device=args.device, use_amp=False)
    clean_images: list[Image.Image] = []
    for image_id in unique_ids:
        with Image.open(manifest[image_id][0]) as source:
            clean_images.append(source.convert("RGB").copy())
    current_clean_scores = [detector.score(image) for image in clean_images]
    for image_id, current_score in zip(unique_ids, current_clean_scores, strict=True):
        if abs(current_score - baseline_scores[image_id]) > 1e-5:
            raise ValueError(
                f"current CNNDetection clean score differs from baseline for {image_id}"
            )

    noisy_images: list[Image.Image] = []
    noisy_keys: list[tuple[str, int]] = []
    noise_diagnostics: dict[tuple[str, int], dict[str, Any]] = {}
    for image_id, clean_image in zip(unique_ids, clean_images, strict=True):
        for epsilon_255 in budgets:
            seed = stable_seed(int(config["seed"]), image_id, epsilon_255)
            noisy, payload, actual_linf = random_noise_png(
                clean_image,
                epsilon_255=epsilon_255,
                seed=seed,
            )
            key = (image_id, epsilon_255)
            noisy_keys.append(key)
            noisy_images.append(noisy)
            noise_diagnostics[key] = {
                "seed": seed,
                "artifact_sha256": hashlib.sha256(payload).hexdigest(),
                "actual_linf": actual_linf,
            }
    noisy_scores = [detector.score(image) for image in noisy_images]
    noisy_score_map = dict(zip(noisy_keys, noisy_scores, strict=True))

    score_rows: list[dict[str, Any]] = []
    noise_summary: dict[tuple[str, int], dict[str, Any]] = {}
    for source in sources:
        source_name = source["detector"]
        for epsilon_255 in budgets:
            subset_rows: list[dict[str, Any]] = []
            for image_id in sorted(intersections[source_name]):
                clean_score = baseline_scores[image_id]
                noisy_score = noisy_score_map[(image_id, epsilon_255)]
                success = noisy_score < target_threshold
                diagnostic = noise_diagnostics[(image_id, epsilon_255)]
                row = {
                    "image_id": image_id,
                    "generator": manifest[image_id][1],
                    "source_detector": source_name,
                    "target_detector": target_detector_name,
                    "control": "uniform_random_noise",
                    "epsilon_255": epsilon_255,
                    "seed": diagnostic["seed"],
                    "artifact_sha256": diagnostic["artifact_sha256"],
                    "actual_linf": diagnostic["actual_linf"],
                    "target_threshold": target_threshold,
                    "target_clean_score": clean_score,
                    "target_noisy_score": noisy_score,
                    "target_success": success,
                    "target_score_decrease": clean_score - noisy_score,
                }
                subset_rows.append(row)
                score_rows.append(row)
            successes = sum(bool(row["target_success"]) for row in subset_rows)
            total = len(subset_rows)
            low, high = wilson_interval(successes, total)
            decreases = [float(row["target_score_decrease"]) for row in subset_rows]
            noise_summary[(source_name, epsilon_255)] = {
                "intersection_n": total,
                "success_count": successes,
                "asr": successes / total,
                "wilson_low": low,
                "wilson_high": high,
                "mean_target_score_decrease": statistics.fmean(decreases),
                "median_target_score_decrease": statistics.median(decreases),
            }

    comparison_rows: list[dict[str, Any]] = []
    for source in sources:
        source_name = source["detector"]
        for method in config["comparison_methods"]:
            for epsilon_255 in budgets:
                attack = attack_metrics[(source_name, method, epsilon_255)]
                noise = noise_summary[(source_name, epsilon_255)]
                if attack["intersection_n"] != noise["intersection_n"]:
                    raise ValueError("attack and noise denominators differ")
                comparison_rows.append(
                    {
                        "source_detector": source_name,
                        "target_detector": target_detector_name,
                        "method": method,
                        "epsilon_255": epsilon_255,
                        "intersection_n": noise["intersection_n"],
                        "attack_success_count": attack["success_count"],
                        "attack_asr": attack["asr"],
                        "attack_wilson_low": attack["wilson_low"],
                        "attack_wilson_high": attack["wilson_high"],
                        "noise_success_count": noise["success_count"],
                        "noise_asr": noise["asr"],
                        "noise_wilson_low": noise["wilson_low"],
                        "noise_wilson_high": noise["wilson_high"],
                        "attack_minus_noise_asr": float(attack["asr"])
                        - float(noise["asr"]),
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "random_noise_scores.csv"
    comparison_path = output_dir / "comparison.csv"
    report_path = output_dir / "report.md"
    write_csv(scores_path, score_rows)
    write_csv(comparison_path, comparison_rows)

    report_lines = [
        "# Контроль перенесення випадковим шумом для CNNDetection",
        "",
        (
            "До тих самих спільних вихідно правильних підмножин додано незалежний "
            "рівномірний шум U(-epsilon, +epsilon), після чого виконано 8-бітний "
            "PNG-цикл і застосовано незмінний поріг CNNDetection."
        ),
        "",
        "| Source | Метод атаки | epsilon | N | ASR атаки | ASR випадкового шуму | Різниця |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
        "community_forensics_vit_small_patch16_224": "Community Forensics 224",
    }
    for row in comparison_rows:
        report_lines.append(
            f"| {labels[row['source_detector']]} | {str(row['method']).upper()} | "
            f"{row['epsilon_255']}/255 | {row['intersection_n']} | "
            f"{format_float(float(row['attack_asr']))} | "
            f"{format_float(float(row['noise_asr']))} | "
            f"{format_float(float(row['attack_minus_noise_asr']))} |"
        )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "complete",
        "protocol_id": config["protocol_id"],
        "seed": config["seed"],
        "distribution": config["distribution"],
        "epsilon_pixel_levels": budgets,
        "target_detector": target_detector_name,
        "target_threshold": target_threshold,
        "target_checkpoint_sha256": sha256(checkpoint_path),
        "unique_image_count": len(unique_ids),
        "noisy_inference_count": len(noisy_images),
        "pair_score_record_count": len(score_rows),
        "runtime_seconds": time.perf_counter() - started,
        "device": str(detector.device),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "inputs": {
            str(config_path.relative_to(ROOT)): sha256(config_path),
            str(manifest_path.relative_to(ROOT)): sha256(manifest_path),
            str(baseline_metadata_path.relative_to(ROOT)): sha256(baseline_metadata_path),
            str(baseline_scores_path.relative_to(ROOT)): sha256(baseline_scores_path),
            str(transfer_overall_path.relative_to(ROOT)): sha256(transfer_overall_path),
            **{
                str(path.relative_to(ROOT)): sha256(path)
                for path in sorted(set(transfer_score_files))
            },
        },
        "outputs": {
            scores_path.name: sha256(scores_path),
            comparison_path.name: sha256(comparison_path),
            report_path.name: sha256(report_path),
        },
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
