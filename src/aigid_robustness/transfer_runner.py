"""Artifact regeneration and cross-detector transfer evaluation."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .attacks import AttackConfig, generate_evasion, linf_distance
from .manifest import ManifestRow


class DifferentiableDetector(Protocol):
    name: str
    device: torch.device

    def image_to_tensor(self, image: Image.Image) -> Tensor: ...

    def forward_logits(self, image_tensor: Tensor) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class WhiteBoxAttackRecord:
    image_id: str
    generator: str
    source_detector: str
    attack_id: str
    method: str
    epsilon_255: int
    epsilon: float
    steps: int
    step_size: float
    random_start: bool
    seed: int
    threshold: float
    current_clean_score: float
    adversarial_score_png: float
    success_png: bool
    linf_png: float
    psnr_png: float
    original_width: int
    original_height: int
    artifact_sha256: str


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    image_id: str
    generator: str
    source_detector: str
    attack_id: str
    method: str
    epsilon_255: int
    artifact_path: str
    artifact_sha256: str
    expected_artifact_sha256: str
    whitebox_hash_match: bool
    hash_verified: bool
    original_path: str
    source_threshold: float
    source_clean_score: float
    source_clean_correct: bool
    expected_source_adversarial_score: float
    source_adversarial_score: float
    source_adversarial_score_delta: float
    source_whitebox_success: bool
    source_decision_matches_whitebox: bool
    linf_png: float
    psnr_png: float
    original_width: int
    original_height: int


@dataclass(frozen=True, slots=True)
class TransferScoreRecord:
    image_id: str
    generator: str
    source_detector: str
    target_detector: str
    attack_id: str
    method: str
    epsilon_255: int
    artifact_path: str
    artifact_sha256: str
    source_clean_correct: bool
    source_whitebox_success: bool
    target_threshold: float
    target_baseline_clean_score: float
    target_current_clean_score: float
    target_clean_correct: bool
    target_adversarial_logit: float
    target_adversarial_score: float
    target_success: bool
    target_score_decrease: float
    runtime_ms: float


@dataclass(frozen=True, slots=True)
class TransferMetricRecord:
    source_detector: str
    target_detector: str
    attack_id: str
    generator: str
    source_attacked_count: int
    intersection_count: int
    source_success_intersection_count: int
    success_count: int
    transfer_asr: float | None
    wilson_low: float | None
    wilson_high: float | None
    conditional_success_count: int
    conditional_transfer_rate: float | None
    mean_target_score_decrease: float | None
    median_target_score_decrease: float | None
    runtime_seconds: float


def load_whitebox_attack_scores(path: str | Path) -> list[WhiteBoxAttackRecord]:
    """Load and validate saved final white-box score rows."""

    records: list[WhiteBoxAttackRecord] = []
    seen: set[tuple[str, str]] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            key = (raw["image_id"], raw["attack_id"])
            if key in seen:
                raise ValueError(f"duplicate white-box row: {key}")
            seen.add(key)
            method = raw["method"]
            if method not in {"fgsm", "pgd"}:
                raise ValueError(f"unsupported white-box method: {method}")
            record = WhiteBoxAttackRecord(
                image_id=raw["image_id"],
                generator=raw["generator"],
                source_detector=raw["source_detector"],
                attack_id=raw["attack_id"],
                method=method,
                epsilon_255=int(raw["epsilon_255"]),
                epsilon=float(raw["epsilon"]),
                steps=int(raw["steps"]),
                step_size=float(raw["step_size"]),
                random_start=_parse_bool(raw["random_start"]),
                seed=int(raw["seed"]),
                threshold=float(raw["threshold"]),
                current_clean_score=float(raw["current_clean_score"]),
                adversarial_score_png=float(raw["adversarial_score_png"]),
                success_png=_parse_bool(raw["success_png"]),
                linf_png=float(raw["linf_png"]),
                psnr_png=float(raw["psnr_png"]),
                original_width=int(raw["original_width"]),
                original_height=int(raw["original_height"]),
                artifact_sha256=raw["artifact_sha256"].lower(),
            )
            _validate_whitebox_record(record)
            records.append(record)
    if not records:
        raise ValueError("white-box attack scores are empty")
    return records


def load_artifact_records(path: str | Path) -> list[ArtifactRecord]:
    """Load an artifact cache index written by :func:`write_dataclass_csv`."""

    records: list[ArtifactRecord] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            record = ArtifactRecord(
                image_id=raw["image_id"],
                generator=raw["generator"],
                source_detector=raw["source_detector"],
                attack_id=raw["attack_id"],
                method=raw["method"],
                epsilon_255=int(raw["epsilon_255"]),
                artifact_path=raw["artifact_path"],
                artifact_sha256=raw["artifact_sha256"].lower(),
                expected_artifact_sha256=raw["expected_artifact_sha256"].lower(),
                whitebox_hash_match=_parse_bool(raw["whitebox_hash_match"]),
                hash_verified=_parse_bool(raw["hash_verified"]),
                original_path=raw["original_path"],
                source_threshold=float(raw["source_threshold"]),
                source_clean_score=float(raw["source_clean_score"]),
                source_clean_correct=_parse_bool(raw["source_clean_correct"]),
                expected_source_adversarial_score=float(
                    raw["expected_source_adversarial_score"]
                ),
                source_adversarial_score=float(raw["source_adversarial_score"]),
                source_adversarial_score_delta=float(raw["source_adversarial_score_delta"]),
                source_whitebox_success=_parse_bool(raw["source_whitebox_success"]),
                source_decision_matches_whitebox=_parse_bool(
                    raw["source_decision_matches_whitebox"]
                ),
                linf_png=float(raw["linf_png"]),
                psnr_png=float(raw["psnr_png"]),
                original_width=int(raw["original_width"]),
                original_height=int(raw["original_height"]),
            )
            if not re.fullmatch(r"[0-9a-f]{64}", record.artifact_sha256):
                raise ValueError(f"invalid artifact SHA-256 for {record.image_id}")
            if record.whitebox_hash_match != (
                record.artifact_sha256 == record.expected_artifact_sha256
            ):
                raise ValueError(f"white-box hash-match flag is invalid for {record.image_id}")
            if not Path(record.artifact_path).is_file():
                raise FileNotFoundError(f"artifact is missing: {record.artifact_path}")
            records.append(record)
    _validate_unique_artifacts(records)
    return records


def regenerate_artifacts(
    manifest_rows: Sequence[ManifestRow],
    detector: DifferentiableDetector,
    whitebox_records: Sequence[WhiteBoxAttackRecord],
    artifact_dir: str | Path,
    *,
    score_tolerance: float = 1e-5,
    require_whitebox_hash_match: bool = True,
    require_whitebox_score_match: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> list[ArtifactRecord]:
    """Regenerate exact PNGs and accept only artifacts matching saved hashes."""

    if score_tolerance < 0.0:
        raise ValueError("score_tolerance must be non-negative")
    if not whitebox_records:
        raise ValueError("whitebox_records must not be empty")
    _validate_unique_whitebox_records(whitebox_records)
    manifest_by_id = {row.image_id: row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("manifest contains duplicate image IDs")
    destination = Path(artifact_dir)
    destination.mkdir(parents=True, exist_ok=True)

    artifacts: list[ArtifactRecord] = []
    total = len(whitebox_records)
    for index, saved in enumerate(whitebox_records, start=1):
        if saved.source_detector != detector.name:
            raise ValueError(
                f"source detector mismatch: saved={saved.source_detector}, current={detector.name}"
            )
        row = manifest_by_id.get(saved.image_id)
        if row is None:
            raise ValueError(f"manifest is missing white-box image: {saved.image_id}")
        if row.label != 1 or row.generator != saved.generator:
            raise ValueError(f"manifest metadata mismatch for {saved.image_id}")

        with Image.open(row.path) as source:
            image = source.convert("RGB")
        if image.size != (saved.original_width, saved.original_height):
            raise ValueError(f"source geometry mismatch for {saved.image_id}")
        clean = detector.image_to_tensor(image)
        clean_logits = detector.forward_logits(clean).flatten()
        if clean_logits.numel() != 1:
            raise ValueError("transfer regeneration requires batch size 1")
        clean_score = float(torch.sigmoid(clean_logits).item())
        if abs(clean_score - saved.current_clean_score) > score_tolerance:
            raise ValueError(
                f"source clean score mismatch for {saved.image_id}/{saved.attack_id}"
            )

        adversarial = generate_evasion(
            detector.forward_logits,
            clean,
            AttackConfig(
                method=saved.method,  # type: ignore[arg-type]
                epsilon=saved.epsilon,
                steps=saved.steps,
                step_size=saved.step_size if saved.epsilon > 0.0 else None,
                random_start=saved.random_start,
                seed=saved.seed,
            ),
        )
        payload, decoded = _png_roundtrip(adversarial)
        digest = hashlib.sha256(payload).hexdigest()
        if decoded.mode != "RGB" or decoded.size != image.size:
            raise RuntimeError(f"artifact geometry or mode mismatch for {saved.image_id}")
        png_tensor = detector.image_to_tensor(decoded)
        png_linf = float(linf_distance(clean, png_tensor).item())
        if png_linf > saved.epsilon + 1e-7:
            raise RuntimeError(f"artifact exceeds L-infinity budget for {saved.image_id}")
        png_logits = detector.forward_logits(png_tensor).flatten()
        png_score = float(torch.sigmoid(png_logits).item())
        score_delta = abs(png_score - saved.adversarial_score_png)
        if require_whitebox_score_match and score_delta > score_tolerance:
            raise ValueError(
                f"source adversarial score mismatch for {saved.image_id}/{saved.attack_id}: "
                f"saved={saved.adversarial_score_png}, current={png_score}, "
                f"delta={score_delta}, "
                f"tolerance={score_tolerance}"
            )
        decision_matches = (png_score < saved.threshold) == saved.success_png
        if not decision_matches:
            raise ValueError(
                f"source adversarial decision mismatch for {saved.image_id}/{saved.attack_id}"
            )
        whitebox_hash_match = digest == saved.artifact_sha256
        if require_whitebox_hash_match and not whitebox_hash_match:
            raise RuntimeError(
                f"artifact SHA-256 mismatch for {saved.image_id}/{saved.attack_id}: "
                f"expected={saved.artifact_sha256}, current={digest}"
            )

        filename = _artifact_filename(saved)
        artifact_path = destination / filename
        artifact_path.write_bytes(payload)
        artifacts.append(
            ArtifactRecord(
                image_id=saved.image_id,
                generator=saved.generator,
                source_detector=saved.source_detector,
                attack_id=saved.attack_id,
                method=saved.method,
                epsilon_255=saved.epsilon_255,
                artifact_path=str(artifact_path.resolve()),
                artifact_sha256=digest,
                expected_artifact_sha256=saved.artifact_sha256,
                whitebox_hash_match=whitebox_hash_match,
                hash_verified=True,
                original_path=str(row.path.resolve()),
                source_threshold=saved.threshold,
                source_clean_score=clean_score,
                source_clean_correct=clean_score >= saved.threshold,
                expected_source_adversarial_score=saved.adversarial_score_png,
                source_adversarial_score=png_score,
                source_adversarial_score_delta=score_delta,
                source_whitebox_success=saved.success_png,
                source_decision_matches_whitebox=decision_matches,
                linf_png=png_linf,
                psnr_png=saved.psnr_png,
                original_width=image.width,
                original_height=image.height,
            )
        )
        if progress is not None:
            progress(index, total)
        del adversarial, clean, clean_logits, png_tensor, png_logits
    return artifacts


def score_transfer_artifacts(
    artifacts: Sequence[ArtifactRecord],
    target_detector: DifferentiableDetector,
    target_baseline_scores: Mapping[str, float],
    *,
    target_threshold: float,
    score_tolerance: float = 1e-5,
    progress: Callable[[int, int], None] | None = None,
) -> list[TransferScoreRecord]:
    """Evaluate fixed source artifacts on one target detector without gradients."""

    if not math.isfinite(target_threshold) or not 0.0 <= target_threshold <= 1.0:
        raise ValueError("target_threshold must be finite and in [0, 1]")
    if score_tolerance < 0.0:
        raise ValueError("score_tolerance must be non-negative")
    _validate_unique_artifacts(artifacts)
    output: list[TransferScoreRecord] = []
    total = len(artifacts)
    for index, artifact in enumerate(artifacts, start=1):
        baseline_score = target_baseline_scores.get(artifact.image_id)
        if baseline_score is None:
            raise ValueError(f"target baseline is missing {artifact.image_id}")
        if not math.isfinite(float(baseline_score)) or not 0.0 <= float(baseline_score) <= 1.0:
            raise ValueError(f"invalid target baseline score for {artifact.image_id}")
        started = time.perf_counter()
        with Image.open(artifact.original_path) as source:
            clean_image = source.convert("RGB")
        with Image.open(artifact.artifact_path) as source:
            adversarial_image = source.convert("RGB")
        if adversarial_image.size != clean_image.size:
            raise RuntimeError(f"target artifact geometry mismatch for {artifact.image_id}")
        if hashlib.sha256(Path(artifact.artifact_path).read_bytes()).hexdigest() != (
            artifact.artifact_sha256
        ):
            raise RuntimeError(f"artifact changed on disk: {artifact.artifact_path}")

        clean_tensor = target_detector.image_to_tensor(clean_image)
        adversarial_tensor = target_detector.image_to_tensor(adversarial_image)
        with torch.inference_mode():
            clean_logits = target_detector.forward_logits(clean_tensor).flatten()
            adversarial_logits = target_detector.forward_logits(adversarial_tensor).flatten()
        if clean_logits.numel() != 1 or adversarial_logits.numel() != 1:
            raise ValueError("transfer scoring requires batch size 1")
        current_clean_score = float(torch.sigmoid(clean_logits).item())
        if abs(current_clean_score - float(baseline_score)) > score_tolerance:
            raise ValueError(f"target clean score mismatch for {artifact.image_id}")
        adversarial_logit = float(adversarial_logits.item())
        adversarial_score = float(torch.sigmoid(adversarial_logits).item())
        target_clean_correct = current_clean_score >= target_threshold
        output.append(
            TransferScoreRecord(
                image_id=artifact.image_id,
                generator=artifact.generator,
                source_detector=artifact.source_detector,
                target_detector=target_detector.name,
                attack_id=artifact.attack_id,
                method=artifact.method,
                epsilon_255=artifact.epsilon_255,
                artifact_path=artifact.artifact_path,
                artifact_sha256=artifact.artifact_sha256,
                source_clean_correct=artifact.source_clean_correct,
                source_whitebox_success=artifact.source_whitebox_success,
                target_threshold=target_threshold,
                target_baseline_clean_score=float(baseline_score),
                target_current_clean_score=current_clean_score,
                target_clean_correct=target_clean_correct,
                target_adversarial_logit=adversarial_logit,
                target_adversarial_score=adversarial_score,
                target_success=target_clean_correct and adversarial_score < target_threshold,
                target_score_decrease=current_clean_score - adversarial_score,
                runtime_ms=(time.perf_counter() - started) * 1000.0,
            )
        )
        if progress is not None:
            progress(index, total)
    return output


def aggregate_transfer_metrics(
    records: Sequence[TransferScoreRecord],
) -> list[TransferMetricRecord]:
    """Aggregate primary transfer ASR on source/target clean-correct intersections."""

    if not records:
        raise ValueError("transfer score records must not be empty")
    keys = [
        (record.source_detector, record.target_detector, record.attack_id, record.image_id)
        for record in records
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate transfer score rows")
    pair_keys = list(
        dict.fromkeys(
            (record.source_detector, record.target_detector, record.attack_id)
            for record in records
        )
    )
    output: list[TransferMetricRecord] = []
    for source, target, attack_id in pair_keys:
        attack_records = [
            record
            for record in records
            if (record.source_detector, record.target_detector, record.attack_id)
            == (source, target, attack_id)
        ]
        generators = sorted({record.generator for record in attack_records})
        for generator in ("all", *generators):
            subset = (
                attack_records
                if generator == "all"
                else [record for record in attack_records if record.generator == generator]
            )
            intersection = [
                record
                for record in subset
                if record.source_clean_correct and record.target_clean_correct
            ]
            source_success = [record for record in intersection if record.source_whitebox_success]
            successes = [record for record in intersection if record.target_success]
            conditional_successes = [
                record
                for record in source_success
                if record.target_success
            ]
            wilson = _wilson_interval(len(successes), len(intersection))
            score_decreases = [record.target_score_decrease for record in intersection]
            output.append(
                TransferMetricRecord(
                    source_detector=source,
                    target_detector=target,
                    attack_id=attack_id,
                    generator=generator,
                    source_attacked_count=len(subset),
                    intersection_count=len(intersection),
                    source_success_intersection_count=len(source_success),
                    success_count=len(successes),
                    transfer_asr=(len(successes) / len(intersection) if intersection else None),
                    wilson_low=wilson[0] if wilson else None,
                    wilson_high=wilson[1] if wilson else None,
                    conditional_success_count=len(conditional_successes),
                    conditional_transfer_rate=(
                        len(conditional_successes) / len(source_success)
                        if source_success
                        else None
                    ),
                    mean_target_score_decrease=(
                        statistics.fmean(score_decreases) if score_decreases else None
                    ),
                    median_target_score_decrease=(
                        statistics.median(score_decreases) if score_decreases else None
                    ),
                    runtime_seconds=sum(record.runtime_ms for record in subset) / 1000.0,
                )
            )
    return output


def write_dataclass_csv(records: Sequence[Any], path: str | Path) -> None:
    if not records:
        raise ValueError("records must not be empty")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _validate_whitebox_record(record: WhiteBoxAttackRecord) -> None:
    if record.attack_id != f"{record.method}_e{record.epsilon_255}":
        raise ValueError(f"attack ID mismatch for {record.image_id}/{record.attack_id}")
    if record.epsilon_255 < 0 or record.steps < 1:
        raise ValueError(f"invalid attack parameters for {record.image_id}/{record.attack_id}")
    if abs(record.epsilon - record.epsilon_255 / 255.0) > 1e-12:
        raise ValueError(f"epsilon mismatch for {record.image_id}/{record.attack_id}")
    if record.step_size < 0.0 or not math.isfinite(record.step_size):
        raise ValueError(f"invalid step size for {record.image_id}/{record.attack_id}")
    finite = (
        record.threshold,
        record.current_clean_score,
        record.adversarial_score_png,
        record.linf_png,
    )
    if not all(math.isfinite(value) for value in finite):
        raise ValueError(f"non-finite white-box value for {record.image_id}/{record.attack_id}")
    if not all(
        0.0 <= value <= 1.0
        for value in (
            record.threshold,
            record.current_clean_score,
            record.adversarial_score_png,
        )
    ):
        raise ValueError(f"white-box score outside [0, 1] for {record.image_id}")
    if record.linf_png > record.epsilon + 1e-7:
        raise ValueError(f"saved artifact exceeds budget for {record.image_id}")
    if record.success_png != (record.adversarial_score_png < record.threshold):
        raise ValueError(f"saved success flag mismatch for {record.image_id}")
    if record.original_width < 1 or record.original_height < 1:
        raise ValueError(f"invalid geometry for {record.image_id}/{record.attack_id}")
    if not re.fullmatch(r"[0-9a-f]{64}", record.artifact_sha256):
        raise ValueError(f"invalid artifact SHA-256 for {record.image_id}/{record.attack_id}")


def _validate_unique_whitebox_records(records: Sequence[WhiteBoxAttackRecord]) -> None:
    keys = [(record.image_id, record.attack_id) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate white-box records")


def _validate_unique_artifacts(records: Sequence[ArtifactRecord]) -> None:
    if not records:
        raise ValueError("artifacts must not be empty")
    keys = [(record.image_id, record.attack_id) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate artifacts")
    if any(not record.hash_verified for record in records):
        raise ValueError("all artifacts must have verified hashes")
    if any(not record.source_decision_matches_whitebox for record in records):
        raise ValueError("all source decisions must match the white-box run")


def _artifact_filename(record: WhiteBoxAttackRecord) -> str:
    image_digest = hashlib.sha256(record.image_id.encode("utf-8")).hexdigest()
    source = re.sub(r"[^A-Za-z0-9._-]+", "_", record.source_detector)
    attack = re.sub(r"[^A-Za-z0-9._-]+", "_", record.attack_id)
    return f"{image_digest}__{source}__{attack}.png"


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"invalid boolean: {value!r}")


def _png_roundtrip(image_tensor: Tensor) -> tuple[bytes, Image.Image]:
    image = image_tensor.detach().squeeze(0).clamp(0.0, 1.0)
    array = (
        image.mul(255.0)
        .round()
        .to(dtype=torch.uint8, device="cpu")
        .permute(1, 2, 0)
        .numpy()
    )
    output = io.BytesIO()
    Image.fromarray(np.asarray(array), mode="RGB").save(output, format="PNG")
    payload = output.getvalue()
    with Image.open(io.BytesIO(payload)) as decoded:
        roundtripped = decoded.convert("RGB").copy()
    return payload, roundtripped


def _wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float] | None:
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)
