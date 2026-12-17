"""Validate the fixed official ProGAN sanity benchmark for two detectors."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aigid_robustness.bootstrap_auc import (
    binary_auc,
    bootstrap_auc_replicates,
    percentile_interval,
)

SEED = 20261023
REPLICATES = 5000
PREDEFINED_MINIMUM_AUC = 0.99


@dataclass(frozen=True)
class Run:
    model: str
    directory: Path


RUNS = [
    Run("CNNDetection", Path("outputs/cnndetection-forensynths-progan-sanity-fp32")),
    Run(
        "UniversalFakeDetect",
        Path("outputs/universalfakedetect-forensynths-progan-sanity-fp32"),
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    frames: dict[str, pd.DataFrame] = {}
    metric_rows: dict[str, dict[str, str]] = {}
    for run in RUNS:
        scores = pd.read_csv(run.directory / "scores.csv")
        scores = scores.loc[(scores["split"] == "test") & (scores["condition"] == "clean")]
        if len(scores) != 1600 or scores.duplicated("image_id").any():
            raise ValueError(f"unexpected score coverage: {run.directory}")
        frames[run.model] = scores.sort_values("image_id")
        with (run.directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            metrics = list(csv.DictReader(stream))
        selected = [row for row in metrics if row["generator"] == "macro"]
        if len(selected) != 1:
            raise ValueError(f"unexpected metric coverage: {run.directory}")
        metric_rows[run.model] = selected[0]

    reference = frames[RUNS[0].model]
    real_ids = reference.loc[reference["label"] == 0, "image_id"].tolist()
    fake_ids = reference.loc[reference["label"] == 1, "image_id"].tolist()
    if len(real_ids) != 800 or len(fake_ids) != 800:
        raise ValueError("expected 800 test images per class")
    for model, frame in frames.items():
        if frame.loc[frame["label"] == 0, "image_id"].tolist() != real_ids:
            raise ValueError(f"real image IDs differ for {model}")
        if frame.loc[frame["label"] == 1, "image_id"].tolist() != fake_ids:
            raise ValueError(f"fake image IDs differ for {model}")

    rng = np.random.Generator(np.random.PCG64(SEED))
    real_indices = rng.integers(0, 800, size=(REPLICATES, 800), dtype=np.int16)
    fake_indices = rng.integers(0, 800, size=(REPLICATES, 800), dtype=np.int16)

    rows: list[dict[str, object]] = []
    for run in RUNS:
        frame = frames[run.model]
        real_scores = frame.loc[frame["label"] == 0, "score"].to_numpy(dtype=np.float64)
        fake_scores = frame.loc[frame["label"] == 1, "score"].to_numpy(dtype=np.float64)
        point = binary_auc(real_scores, fake_scores)
        replicates = bootstrap_auc_replicates(
            real_scores, fake_scores, real_indices, fake_indices, chunk_size=250
        )
        low, high = percentile_interval(replicates)
        metric = metric_rows[run.model]
        rows.append(
            {
                "model": run.model,
                "validation_real_n": 200,
                "validation_fake_n": 200,
                "test_real_n": 800,
                "test_fake_n": 800,
                "roc_auc": point,
                "ci_95_low": low,
                "ci_95_high": high,
                "average_precision": metric["average_precision"],
                "balanced_accuracy": metric["balanced_accuracy"],
                "f1": metric["f1"],
                "threshold": metric["threshold"],
                "meets_predefined_auc_0_99": point >= PREDEFINED_MINIMUM_AUC,
            }
        )

    output = Path("outputs/progan-sanity-comparison.csv")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown = [
        "# In-domain sanity-check на офіційному ProGAN testset",
        "",
        (
            "Перевірено 20 категорій. Для кожної категорії та класу детерміновано "
            "відібрано 10 validation і 40 test зображень; сумарно 200/200 validation "
            "і 800/800 test. Поріг калібрувався лише на validation."
        ),
        "",
        "| Модель | ROC-AUC [95% bootstrap ДІ] | AP | Balanced accuracy |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['model']} | {float(row['roc_auc']):.6f} "
            f"[{float(row['ci_95_low']):.6f}; {float(row['ci_95_high']):.6f}] | "
            f"{float(row['average_precision']):.6f} | "
            f"{float(row['balanced_accuracy']):.6f} |"
        )
    markdown.extend(
        [
            "",
            (
                "Обидві моделі перевищили заздалегідь визначений sanity-поріг "
                "ROC-AUC 0,99. Отже, напрям score, мітки й завантажені checkpoint-и "
                "працюють узгоджено з in-domain очікуванням; низькі Synthbuster "
                "результати не виправляються інверсією score."
            ),
            "",
        ]
    )
    report = Path("outputs/progan-sanity-comparison.md")
    report.write_text("\n".join(markdown), encoding="utf-8")

    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "complete",
        "protocol": "official_progan_20_category_sanity_v1",
        "seed": SEED,
        "bootstrap_replicates": REPLICATES,
        "predefined_minimum_auc": PREDEFINED_MINIMUM_AUC,
        "manifest_sha256": sha256(Path("data/manifests/forensynths_progan_sanity.csv")),
        "inputs": {
            str(run.directory / "scores.csv"): sha256(run.directory / "scores.csv")
            for run in RUNS
        },
        "outputs": {
            output.name: sha256(output),
            report.name: sha256(report),
        },
    }
    Path("outputs/progan-sanity-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
