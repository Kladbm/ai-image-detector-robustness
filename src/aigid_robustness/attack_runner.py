"""Reproducible white-box evasion runner for synthetic-image detectors."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import statistics
import time
from collections import defaultdict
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
class AttackSpec:
    attack_id: str
    method: str
    epsilon_255: int
    epsilon: float
    steps: int
    step_size: float
    random_start: bool


@dataclass(frozen=True, slots=True)
class SelectionRecord:
    image_id: str
    path: str
    generator: str
    split: str
    dataset: str
    baseline_score: float
    threshold: float
    clean_prediction: int
    eligible: bool
    selected: bool
    selection_rank: int | None
    exclusion_reason: str


@dataclass(frozen=True, slots=True)
class AttackScoreRecord:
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
    baseline_clean_score: float
    current_clean_logit: float
    current_clean_score: float
    adversarial_logit_float: float
    adversarial_score_float: float
    adversarial_logit_png: float
    adversarial_score_png: float
    success_float: bool
    success_png: bool
    linf_float: float
    linf_png: float
    l2_float: float
    l2_png: float
    mae_png: float
    psnr_png: float
    original_width: int
    original_height: int
    runtime_ms: float
    artifact_sha256: str


@dataclass(frozen=True, slots=True)
class AttackMetricRecord:
    source_detector: str
    attack_id: str
    generator: str
    selected_count: int
    eligible_count: int
    success_count_float: int
    success_count_png: int
    asr_float: float | None
    asr_png: float | None
    wilson_low: float | None
    wilson_high: float | None
    mean_score_decrease_png: float | None
    median_score_decrease_png: float | None
    mean_linf_png: float | None
    max_linf_png: float | None
    mean_psnr_png: float | None
    runtime_seconds: float


def load_baseline_scores(path: str | Path) -> dict[str, float]:
    """Load exactly one clean score for every image identifier."""

    scores: dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("condition") != "clean":
                raise ValueError("baseline scores must contain only condition='clean'")
            image_id = row["image_id"]
            if image_id in scores:
                raise ValueError(f"duplicate baseline image_id: {image_id}")
            score = float(row["score"])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"invalid baseline score for {image_id}: {score}")
            scores[image_id] = score
    if not scores:
        raise ValueError("baseline scores are empty")
    return scores


def build_attack_specs(
    protocol: Mapping[str, Any],
    *,
    methods: set[str] | None = None,
    epsilon_levels: set[int] | None = None,
) -> list[AttackSpec]:
    levels = [int(value) for value in protocol["epsilon_pixel_levels"]]
    selected_methods = methods or {"fgsm", "pgd"}
    specs: list[AttackSpec] = []
    for method in ("fgsm", "pgd"):
        if method not in selected_methods:
            continue
        settings = protocol[method]
        for epsilon_255 in levels:
            if epsilon_levels is not None and epsilon_255 not in epsilon_levels:
                continue
            epsilon = epsilon_255 / 255.0
            steps = int(settings["steps"])
            step_size = epsilon if method == "fgsm" else 2.5 * epsilon / steps
            specs.append(
                AttackSpec(
                    attack_id=f"{method}_e{epsilon_255}",
                    method=method,
                    epsilon_255=epsilon_255,
                    epsilon=epsilon,
                    steps=steps,
                    step_size=step_size,
                    random_start=bool(settings["random_start"]),
                )
            )
    if not specs:
        raise ValueError("attack filters selected no configurations")
    return specs


def select_attack_rows(
    rows: Sequence[ManifestRow],
    baseline_scores: Mapping[str, float],
    *,
    threshold: float,
    seed: int,
    phase: str,
    phase_config: Mapping[str, Any],
) -> tuple[list[ManifestRow], list[SelectionRecord]]:
    """Select synthetic rows deterministically without consulting attack results."""

    split = str(phase_config["split"])
    candidates = [row for row in rows if row.split == split and row.label == 1]
    if not candidates:
        raise ValueError(f"no synthetic candidates for {phase} split {split!r}")
    missing = sorted(row.image_id for row in candidates if row.image_id not in baseline_scores)
    if missing:
        raise ValueError(f"baseline is missing {len(missing)} candidate scores")

    pilot = phase == "pilot"
    limit_key = (
        "clean_correct_synthetic_images_per_generator"
        if pilot
        else "synthetic_images_per_generator"
    )
    limit = int(phase_config[limit_key])
    if limit < 1:
        raise ValueError(f"{limit_key} must be at least 1")

    groups: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in candidates:
        groups[row.generator].append(row)

    selected_ids: set[str] = set()
    ranks: dict[str, int] = {}
    for generator_rows in groups.values():
        ranked = sorted(generator_rows, key=lambda row: (_selection_digest(seed, row.image_id), row.image_id))
        if pilot:
            ranked = [row for row in ranked if baseline_scores[row.image_id] >= threshold]
        for rank, row in enumerate(ranked, start=1):
            ranks[row.image_id] = rank
            if rank <= limit:
                selected_ids.add(row.image_id)

    records: list[SelectionRecord] = []
    selected_rows: list[ManifestRow] = []
    for row in sorted(candidates, key=lambda item: (item.generator, item.image_id)):
        score = float(baseline_scores[row.image_id])
        eligible = score >= threshold
        selected = row.image_id in selected_ids
        if selected:
            selected_rows.append(row)
            reason = "" if eligible else "baseline_misclassified"
        elif pilot and not eligible:
            reason = "not_clean_correct_for_pilot"
        else:
            reason = "selection_rank_exceeds_limit"
        records.append(
            SelectionRecord(
                image_id=row.image_id,
                path=str(row.path),
                generator=row.generator,
                split=row.split,
                dataset=row.dataset,
                baseline_score=score,
                threshold=threshold,
                clean_prediction=int(eligible),
                eligible=eligible,
                selected=selected,
                selection_rank=ranks.get(row.image_id),
                exclusion_reason=reason,
            )
        )
    return selected_rows, records


def run_attacks(
    selected_rows: Sequence[ManifestRow],
    detector: DifferentiableDetector,
    baseline_scores: Mapping[str, float],
    *,
    threshold: float,
    specs: Sequence[AttackSpec],
    global_seed: int,
    score_tolerance: float = 1e-5,
    progress: Callable[[int, int], None] | None = None,
    on_record: Callable[[AttackScoreRecord], None] | None = None,
) -> list[AttackScoreRecord]:
    """Attack selected clean-correct images and validate PNG round-trips."""

    eligible_rows = [row for row in selected_rows if baseline_scores[row.image_id] >= threshold]
    total = len(eligible_rows) * len(specs)
    completed = 0
    records: list[AttackScoreRecord] = []
    for row in eligible_rows:
        with Image.open(row.path) as source:
            image = source.convert("RGB")
        clean = detector.image_to_tensor(image)
        clean_logit_tensor = detector.forward_logits(clean).flatten()
        if clean_logit_tensor.numel() != 1:
            raise ValueError("attack runner currently requires batch size 1")
        clean_logit = float(clean_logit_tensor.item())
        clean_score = float(torch.sigmoid(clean_logit_tensor).item())
        baseline_score = float(baseline_scores[row.image_id])
        if abs(clean_score - baseline_score) > score_tolerance:
            raise ValueError(
                f"clean score mismatch for {row.image_id}: current={clean_score}, "
                f"baseline={baseline_score}, tolerance={score_tolerance}"
            )

        for spec in specs:
            started = time.perf_counter()
            attack_seed = derive_attack_seed(
                global_seed,
                detector.name,
                spec.attack_id,
                row.image_id,
            )
            adversarial = generate_evasion(
                detector.forward_logits,
                clean,
                AttackConfig(
                    method=spec.method,  # type: ignore[arg-type]
                    epsilon=spec.epsilon,
                    steps=spec.steps,
                    step_size=spec.step_size if spec.epsilon > 0.0 else None,
                    random_start=spec.random_start,
                    seed=attack_seed,
                ),
            )
            adversarial_logit_tensor = detector.forward_logits(adversarial).flatten()
            adversarial_logit = float(adversarial_logit_tensor.item())
            adversarial_score = float(torch.sigmoid(adversarial_logit_tensor).item())

            png_bytes, png_image = _png_roundtrip(adversarial)
            if png_image.size != image.size or png_image.mode != "RGB":
                raise RuntimeError("PNG round-trip changed image geometry or mode")
            png_tensor = detector.image_to_tensor(png_image)
            png_logit_tensor = detector.forward_logits(png_tensor).flatten()
            png_logit = float(png_logit_tensor.item())
            png_score = float(torch.sigmoid(png_logit_tensor).item())

            linf_float = float(linf_distance(clean, adversarial).item())
            linf_png = float(linf_distance(clean, png_tensor).item())
            tolerance = 1e-7
            if linf_float > spec.epsilon + tolerance or linf_png > spec.epsilon + tolerance:
                raise RuntimeError(
                    f"epsilon violation for {row.image_id}/{spec.attack_id}: "
                    f"float={linf_float}, png={linf_png}, epsilon={spec.epsilon}"
                )
            if spec.epsilon_255 == 0 and not torch.equal(clean, png_tensor):
                raise RuntimeError(f"epsilon=0 PNG is not pixel-identical for {row.image_id}")

            difference_float = (adversarial - clean).detach().float()
            difference_png = (png_tensor - clean).detach().float()
            mse_png = float(difference_png.square().mean().item())
            record = AttackScoreRecord(
                image_id=row.image_id,
                generator=row.generator,
                source_detector=detector.name,
                attack_id=spec.attack_id,
                method=spec.method,
                epsilon_255=spec.epsilon_255,
                epsilon=spec.epsilon,
                steps=spec.steps,
                step_size=spec.step_size,
                random_start=spec.random_start,
                seed=attack_seed,
                threshold=threshold,
                baseline_clean_score=baseline_score,
                current_clean_logit=clean_logit,
                current_clean_score=clean_score,
                adversarial_logit_float=adversarial_logit,
                adversarial_score_float=adversarial_score,
                adversarial_logit_png=png_logit,
                adversarial_score_png=png_score,
                success_float=adversarial_score < threshold,
                success_png=png_score < threshold,
                linf_float=linf_float,
                linf_png=linf_png,
                l2_float=float(torch.linalg.vector_norm(difference_float).item()),
                l2_png=float(torch.linalg.vector_norm(difference_png).item()),
                mae_png=float(difference_png.abs().mean().item()),
                psnr_png=math.inf if mse_png == 0.0 else 10.0 * math.log10(1.0 / mse_png),
                original_width=image.width,
                original_height=image.height,
                runtime_ms=(time.perf_counter() - started) * 1000.0,
                artifact_sha256=hashlib.sha256(png_bytes).hexdigest(),
            )
            records.append(record)
            if on_record is not None:
                on_record(record)
            completed += 1
            if progress is not None:
                progress(completed, total)
            del adversarial, png_tensor, png_logit_tensor, adversarial_logit_tensor
        del clean, clean_logit_tensor
    return records


def aggregate_attack_metrics(
    records: Sequence[AttackScoreRecord],
    selections: Sequence[SelectionRecord],
) -> list[AttackMetricRecord]:
    """Aggregate correct-only ASR globally and by generator."""

    if not records:
        raise ValueError("attack score records must not be empty")
    selected_by_generator: dict[str, int] = defaultdict(int)
    eligible_by_generator: dict[str, int] = defaultdict(int)
    for selection in selections:
        if selection.selected:
            selected_by_generator[selection.generator] += 1
            if selection.eligible:
                eligible_by_generator[selection.generator] += 1

    output: list[AttackMetricRecord] = []
    attack_ids = list(dict.fromkeys(record.attack_id for record in records))
    generators = sorted(selected_by_generator)
    for attack_id in attack_ids:
        attack_records = [record for record in records if record.attack_id == attack_id]
        for generator in ["all", *generators]:
            subset = (
                attack_records
                if generator == "all"
                else [record for record in attack_records if record.generator == generator]
            )
            selected_count = (
                sum(selected_by_generator.values())
                if generator == "all"
                else selected_by_generator[generator]
            )
            eligible_count = (
                sum(eligible_by_generator.values())
                if generator == "all"
                else eligible_by_generator[generator]
            )
            successes_float = sum(record.success_float for record in subset)
            successes_png = sum(record.success_png for record in subset)
            wilson = _wilson_interval(successes_png, eligible_count)
            score_decreases = [
                record.current_clean_score - record.adversarial_score_png for record in subset
            ]
            output.append(
                AttackMetricRecord(
                    source_detector=records[0].source_detector,
                    attack_id=attack_id,
                    generator=generator,
                    selected_count=selected_count,
                    eligible_count=eligible_count,
                    success_count_float=successes_float,
                    success_count_png=successes_png,
                    asr_float=(successes_float / eligible_count if eligible_count else None),
                    asr_png=(successes_png / eligible_count if eligible_count else None),
                    wilson_low=wilson[0] if wilson else None,
                    wilson_high=wilson[1] if wilson else None,
                    mean_score_decrease_png=(
                        statistics.fmean(score_decreases) if score_decreases else None
                    ),
                    median_score_decrease_png=(
                        statistics.median(score_decreases) if score_decreases else None
                    ),
                    mean_linf_png=(
                        statistics.fmean(record.linf_png for record in subset) if subset else None
                    ),
                    max_linf_png=max((record.linf_png for record in subset), default=None),
                    mean_psnr_png=(
                        statistics.fmean(record.psnr_png for record in subset) if subset else None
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
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def derive_attack_seed(global_seed: int, detector: str, attack_id: str, image_id: str) -> int:
    payload = f"{global_seed}:{detector}:{attack_id}:{image_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def _selection_digest(seed: int, image_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{image_id}".encode()).digest()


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


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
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
