"""Paired stratified bootstrap helpers for macro ROC-AUC analysis."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.stats import rankdata


def binary_auc(real_scores: np.ndarray, synthetic_scores: np.ndarray) -> float:
    """Compute ROC-AUC with synthetic images as the positive class."""

    real = np.asarray(real_scores, dtype=np.float64)
    synthetic = np.asarray(synthetic_scores, dtype=np.float64)
    if real.ndim != 1 or synthetic.ndim != 1 or not len(real) or not len(synthetic):
        raise ValueError("real and synthetic scores must be non-empty one-dimensional arrays")
    combined = np.concatenate((real, synthetic))
    ranks = rankdata(combined, method="average")
    positive_rank_sum = float(ranks[len(real) :].sum())
    return (positive_rank_sum - len(synthetic) * (len(synthetic) + 1) / 2.0) / (
        len(real) * len(synthetic)
    )


def bootstrap_auc_replicates(
    real_scores: np.ndarray,
    synthetic_scores: np.ndarray,
    real_indices: np.ndarray,
    synthetic_indices: np.ndarray,
    *,
    chunk_size: int = 250,
) -> np.ndarray:
    """Compute paired bootstrap ROC-AUC replicates in bounded-memory chunks."""

    real = np.asarray(real_scores, dtype=np.float64)
    synthetic = np.asarray(synthetic_scores, dtype=np.float64)
    real_index = np.asarray(real_indices)
    synthetic_index = np.asarray(synthetic_indices)
    if real_index.ndim != 2 or synthetic_index.ndim != 2:
        raise ValueError("bootstrap indices must be two-dimensional")
    if real_index.shape != synthetic_index.shape:
        raise ValueError("real and synthetic bootstrap index shapes must match")
    if real_index.shape[1] != len(real) or synthetic_index.shape[1] != len(synthetic):
        raise ValueError("bootstrap sample widths must match their score vectors")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    replicate_count, real_count = real_index.shape
    synthetic_count = synthetic_index.shape[1]
    result = np.empty(replicate_count, dtype=np.float64)
    positive_rank_offset = synthetic_count * (synthetic_count + 1) / 2.0
    denominator = real_count * synthetic_count
    for start in range(0, replicate_count, chunk_size):
        stop = min(start + chunk_size, replicate_count)
        samples = np.concatenate(
            (
                real[real_index[start:stop]],
                synthetic[synthetic_index[start:stop]],
            ),
            axis=1,
        )
        ranks = rankdata(samples, axis=1, method="average")
        positive_rank_sum = ranks[:, real_count:].sum(axis=1)
        result[start:stop] = (positive_rank_sum - positive_rank_offset) / denominator
    return result


def macro_auc_bootstrap(
    real_scores: np.ndarray,
    synthetic_by_generator: Mapping[str, np.ndarray],
    real_indices: np.ndarray,
    synthetic_indices: Mapping[str, np.ndarray],
    *,
    chunk_size: int = 250,
) -> tuple[dict[str, float], dict[str, np.ndarray], float, np.ndarray]:
    """Return generator-specific and unweighted macro AUC bootstrap results."""

    generators = sorted(synthetic_by_generator)
    if generators != sorted(synthetic_indices):
        raise ValueError("score and bootstrap generator sets must match")
    points: dict[str, float] = {}
    replicates: dict[str, np.ndarray] = {}
    for generator in generators:
        synthetic = np.asarray(synthetic_by_generator[generator], dtype=np.float64)
        points[generator] = binary_auc(real_scores, synthetic)
        replicates[generator] = bootstrap_auc_replicates(
            real_scores,
            synthetic,
            real_indices,
            synthetic_indices[generator],
            chunk_size=chunk_size,
        )
    point_macro = float(np.mean(list(points.values())))
    replicate_macro = np.mean(np.stack(list(replicates.values()), axis=0), axis=0)
    return points, replicates, point_macro, replicate_macro


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    """Return a two-sided percentile interval."""

    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or not len(samples):
        raise ValueError("interval values must be a non-empty one-dimensional array")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(lower), float(upper)
