"""Binary classification metrics for detector robustness experiments."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Threshold-free and thresholded metrics for one evaluation slice."""

    count: int
    positive_count: int
    negative_count: int
    threshold: float
    roc_auc: float
    average_precision: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float
    tpr_at_fpr_5_percent: float

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def calibrate_threshold(labels: Iterable[int], scores: Iterable[float]) -> float:
    """Choose a threshold that maximizes balanced accuracy on clean validation data.

    Ties are resolved toward the larger threshold, which is the more conservative
    choice for declaring an image synthetic.
    """

    y_true, y_score = _validated_arrays(labels, scores)
    candidates = np.unique(y_score)
    thresholds = np.concatenate(([np.nextafter(candidates[-1], np.inf)], candidates[::-1]))

    best_threshold = float(thresholds[0])
    best_balanced_accuracy = -np.inf
    for threshold in thresholds:
        predictions = (y_score >= threshold).astype(np.int8)
        value = balanced_accuracy_score(y_true, predictions)
        if value > best_balanced_accuracy:
            best_balanced_accuracy = float(value)
            best_threshold = float(threshold)
    return best_threshold


def compute_binary_metrics(
    labels: Iterable[int],
    scores: Iterable[float],
    *,
    threshold: float,
) -> BinaryMetrics:
    """Compute the common metric set using a previously fixed threshold."""

    if not isfinite(threshold):
        raise ValueError("threshold must be finite")
    y_true, y_score = _validated_arrays(labels, scores)
    predictions = (y_score >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    fpr = _safe_ratio(fp, fp + tn)
    fnr = _safe_ratio(fn, fn + tp)

    return BinaryMetrics(
        count=int(y_true.size),
        positive_count=int(y_true.sum()),
        negative_count=int(y_true.size - y_true.sum()),
        threshold=float(threshold),
        roc_auc=float(roc_auc_score(y_true, y_score)),
        average_precision=float(average_precision_score(y_true, y_score)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, predictions)),
        precision=float(precision_score(y_true, predictions, zero_division=0)),
        recall=float(recall_score(y_true, predictions, zero_division=0)),
        f1=float(f1_score(y_true, predictions, zero_division=0)),
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        tpr_at_fpr_5_percent=_tpr_at_max_fpr(y_true, y_score, max_fpr=0.05),
    )


def _validated_arrays(
    labels: Iterable[int], scores: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(list(labels), dtype=np.int8)
    y_score = np.asarray(list(scores), dtype=np.float64)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if y_true.size == 0:
        raise ValueError("labels and scores must not be empty")
    if y_true.size != y_score.size:
        raise ValueError("labels and scores must have equal length")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    if np.unique(y_true).size != 2:
        raise ValueError("metrics require both real and synthetic samples")
    if not np.isfinite(y_score).all():
        raise ValueError("scores must be finite")
    return y_true, y_score


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _tpr_at_max_fpr(y_true: np.ndarray, y_score: np.ndarray, *, max_fpr: float) -> float:
    false_positive_rates, true_positive_rates, _ = roc_curve(y_true, y_score)
    eligible = true_positive_rates[false_positive_rates <= max_fpr]
    return float(eligible.max()) if eligible.size else 0.0
