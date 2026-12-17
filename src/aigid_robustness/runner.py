"""Model-independent scoring and evaluation pipeline."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from PIL import Image

from .manifest import ManifestRow
from .metrics import BinaryMetrics, calibrate_threshold, compute_binary_metrics
from .models import Detector
from .source_preprocess import SourcePreprocess, apply_source_preprocess
from .transforms import Condition, apply_condition, condition_id


@dataclass(frozen=True, slots=True)
class ScoreRecord:
    image_id: str
    path: str
    label: int
    generator: str
    split: str
    dataset: str
    detector: str
    condition: str
    original_width: int
    original_height: int
    source_width: int
    source_height: int
    score: float


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    detector: str
    condition: str
    generator: str
    split: str
    metrics: BinaryMetrics
    roc_auc_degradation: float = 0.0
    average_precision_degradation: float = 0.0
    balanced_accuracy_degradation: float = 0.0
    f1_degradation: float = 0.0

    def as_dict(self) -> dict[str, str | int | float]:
        result: dict[str, str | int | float] = {
            "detector": self.detector,
            "condition": self.condition,
            "generator": self.generator,
            "split": self.split,
        }
        result.update(self.metrics.as_dict())
        result.update(
            {
                "roc_auc_degradation": self.roc_auc_degradation,
                "average_precision_degradation": self.average_precision_degradation,
                "balanced_accuracy_degradation": self.balanced_accuracy_degradation,
                "f1_degradation": self.f1_degradation,
            }
        )
        return result


def score_manifest(
    rows: Iterable[ManifestRow],
    detector: Detector,
    conditions: Sequence[Condition],
    *,
    source_preprocess: SourcePreprocess | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[ScoreRecord]:
    """Score each manifest image under every configured condition."""

    identifiers = [condition_id(condition) for condition in conditions]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("protocol contains duplicate condition identifiers")

    materialized = list(rows)
    records: list[ScoreRecord] = []
    source_batch_size = int(getattr(detector, "source_batch_size", 1))
    if source_batch_size < 1:
        raise ValueError("detector source_batch_size must be at least 1")
    score_many = getattr(detector, "score_many", None)
    if source_batch_size > 1 and not callable(score_many):
        raise TypeError("batched detectors must implement score_many")

    for batch_start in range(0, len(materialized), source_batch_size):
        source_rows = materialized[batch_start : batch_start + source_batch_size]
        dimensions: list[tuple[int, int, int, int]] = []
        transformed_images: list[Image.Image] = []
        for row in source_rows:
            with Image.open(row.path) as source:
                original_dimensions = source.size
                image = apply_source_preprocess(source, source_preprocess)
            dimensions.append((*original_dimensions, *image.size))
            transformed_images.extend(apply_condition(image, condition) for condition in conditions)

        if callable(score_many):
            batch_scores = [float(score) for score in score_many(transformed_images)]
        else:
            batch_scores = [float(detector.score(item)) for item in transformed_images]
        if len(batch_scores) != len(transformed_images):
            raise RuntimeError("detector returned an unexpected number of scores")

        for source_index, (
            row,
            (original_width, original_height, source_width, source_height),
        ) in enumerate(
            zip(source_rows, dimensions, strict=True)
        ):
            score_start = source_index * len(conditions)
            condition_scores = batch_scores[score_start : score_start + len(conditions)]
            for condition, score in zip(conditions, condition_scores, strict=True):
                records.append(
                    ScoreRecord(
                        image_id=row.image_id,
                        path=str(row.path),
                        label=row.label,
                        generator=row.generator,
                        split=row.split,
                        dataset=row.dataset,
                        detector=detector.name,
                        condition=condition_id(condition),
                        original_width=original_width,
                        original_height=original_height,
                        source_width=source_width,
                        source_height=source_height,
                        score=score,
                    )
                )
            completed = batch_start + source_index + 1
            if progress is not None:
                progress(completed, len(materialized))
    return records


def evaluate_scores(
    records: Sequence[ScoreRecord],
    *,
    validation_split: str = "validation",
    evaluation_split: str = "test",
) -> tuple[float, list[EvaluationRecord]]:
    """Calibrate on clean validation scores and evaluate every test condition.

    Results contain one pooled slice (generator ``all``) and one balanced
    real-versus-generator slice for each synthetic generator.
    """

    if not records:
        raise ValueError("score records must not be empty")
    detectors = {record.detector for record in records}
    if len(detectors) != 1:
        raise ValueError("evaluate_scores accepts records from exactly one detector")
    detector = next(iter(detectors))

    validation = [
        record
        for record in records
        if record.split == validation_split and record.condition == "clean"
    ]
    if not validation:
        raise ValueError("clean validation records are required for threshold calibration")
    threshold = calibrate_threshold(
        (record.label for record in validation),
        (record.score for record in validation),
    )

    test_records = [record for record in records if record.split == evaluation_split]
    if not test_records:
        raise ValueError(f"no records found for evaluation split {evaluation_split!r}")

    results: list[EvaluationRecord] = []
    conditions = list(dict.fromkeys(record.condition for record in test_records))
    generators = sorted({record.generator for record in test_records if record.label == 1})
    for condition in conditions:
        condition_records = [record for record in test_records if record.condition == condition]
        results.append(
            _evaluate_slice(
                detector,
                condition,
                "all",
                evaluation_split,
                condition_records,
                threshold,
            )
        )
        real_records = [record for record in condition_records if record.label == 0]
        generator_results: list[EvaluationRecord] = []
        for generator in generators:
            generator_records = [
                record
                for record in condition_records
                if record.label == 1 and record.generator == generator
            ]
            if not generator_records or not real_records:
                continue
            generator_results.append(
                _evaluate_slice(
                    detector,
                    condition,
                    generator,
                    evaluation_split,
                    [*real_records, *generator_records],
                    threshold,
                )
            )
        results.extend(generator_results)
        if generator_results:
            results.append(
                EvaluationRecord(
                    detector=detector,
                    condition=condition,
                    generator="macro",
                    split=evaluation_split,
                    metrics=_macro_average([record.metrics for record in generator_results]),
                )
            )
    return threshold, _add_clean_degradation(results)


def write_score_csv(records: Sequence[ScoreRecord], path: str | Path) -> None:
    _write_dataclass_csv(records, path)


def write_evaluation_csv(records: Sequence[EvaluationRecord], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [record.as_dict() for record in records]
    if not rows:
        raise ValueError("evaluation records must not be empty")
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_slice(
    detector: str,
    condition: str,
    generator: str,
    split: str,
    records: Sequence[ScoreRecord],
    threshold: float,
) -> EvaluationRecord:
    metrics = compute_binary_metrics(
        (record.label for record in records),
        (record.score for record in records),
        threshold=threshold,
    )
    return EvaluationRecord(detector, condition, generator, split, metrics)


def _write_dataclass_csv(records: Sequence[ScoreRecord], path: str | Path) -> None:
    if not records:
        raise ValueError("score records must not be empty")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _macro_average(metrics: Sequence[BinaryMetrics]) -> BinaryMetrics:
    if not metrics:
        raise ValueError("macro average requires at least one metric record")

    def mean(attribute: str) -> float:
        return sum(float(getattr(record, attribute)) for record in metrics) / len(metrics)

    negative_counts = {record.negative_count for record in metrics}
    if len(negative_counts) != 1:
        raise ValueError("generator slices must share the same real-image reference set")
    negative_count = next(iter(negative_counts))
    positive_count = sum(record.positive_count for record in metrics)

    return BinaryMetrics(
        count=negative_count + positive_count,
        positive_count=sum(record.positive_count for record in metrics),
        negative_count=negative_count,
        threshold=metrics[0].threshold,
        roc_auc=mean("roc_auc"),
        average_precision=mean("average_precision"),
        balanced_accuracy=mean("balanced_accuracy"),
        precision=mean("precision"),
        recall=mean("recall"),
        f1=mean("f1"),
        false_positive_rate=mean("false_positive_rate"),
        false_negative_rate=mean("false_negative_rate"),
        tpr_at_fpr_5_percent=mean("tpr_at_fpr_5_percent"),
    )


def _add_clean_degradation(records: Sequence[EvaluationRecord]) -> list[EvaluationRecord]:
    clean = {record.generator: record.metrics for record in records if record.condition == "clean"}
    missing = sorted({record.generator for record in records} - set(clean))
    if missing:
        raise ValueError(f"clean test metrics are required for: {missing}")

    enriched: list[EvaluationRecord] = []
    for record in records:
        baseline = clean[record.generator]
        enriched.append(
            replace(
                record,
                roc_auc_degradation=baseline.roc_auc - record.metrics.roc_auc,
                average_precision_degradation=(
                    baseline.average_precision - record.metrics.average_precision
                ),
                balanced_accuracy_degradation=(
                    baseline.balanced_accuracy - record.metrics.balanced_accuracy
                ),
                f1_degradation=baseline.f1 - record.metrics.f1,
            )
        )
    return enriched
