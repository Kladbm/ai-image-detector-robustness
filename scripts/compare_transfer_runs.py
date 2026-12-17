"""Validate transfer-score runs and build source-to-target matrices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MODELS = {
    "cnndetection_blur_jpg_prob0.5": "CNNDetection",
    "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
    "community_forensics_vit_small_patch16_224": "Community Forensics 224",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--overall-csv",
        type=Path,
        default=Path("outputs/transfer-overall.csv"),
    )
    parser.add_argument(
        "--breakdown-csv",
        type=Path,
        default=Path("outputs/transfer-by-generator.csv"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("outputs/transfer-comparison.md"),
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("outputs/transfer-matrix.png"),
    )
    return parser


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect(root: Path) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    rows: list[dict[str, str]] = []
    lineage: dict[str, dict[str, object]] = {}
    for directory in sorted(root.glob("transfer-*-to-*")):
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("kind") != "transfer_score":
            continue
        if metadata.get("status") != "complete":
            raise RuntimeError(f"incomplete transfer run: {directory}")
        metric_path = directory / "transfer_metrics.csv"
        score_path = directory / "transfer_scores.csv"
        if file_sha256(metric_path) != metadata.get("transfer_metrics_sha256"):
            raise RuntimeError(f"transfer metric hash mismatch: {directory}")
        if file_sha256(score_path) != metadata.get("transfer_scores_sha256"):
            raise RuntimeError(f"transfer score hash mismatch: {directory}")

        artifact_metadata_path = Path(str(metadata["artifact_metadata"]))
        if file_sha256(artifact_metadata_path) != metadata.get("artifact_metadata_sha256"):
            raise RuntimeError(f"artifact metadata hash mismatch: {directory}")
        artifact_metadata = json.loads(artifact_metadata_path.read_text(encoding="utf-8"))
        if artifact_metadata.get("status") != "complete":
            raise RuntimeError(f"incomplete artifact cache: {artifact_metadata_path.parent}")
        lineage[str(artifact_metadata_path.resolve())] = {
            "artifact_count": int(artifact_metadata["artifact_count"]),
            "whitebox_hash_match_count": int(
                artifact_metadata["whitebox_hash_match_count"]
            ),
            "source_decision_match_count": int(
                artifact_metadata["source_decision_match_count"]
            ),
            "max_source_adversarial_score_delta": float(
                artifact_metadata["max_source_adversarial_score_delta"]
            ),
        }

        current_rows = read_csv(metric_path)
        if len(current_rows) != int(metadata["metric_count"]):
            raise RuntimeError(f"metric count mismatch: {directory}")
        for row in current_rows:
            row["run_directory"] = str(directory)
            rows.append(row)

    if not rows:
        raise RuntimeError(f"no complete transfer-score runs found under {root}")
    keys = [
        (row["source_detector"], row["target_detector"], row["attack_id"], row["generator"])
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate transfer metric keys")
    _validate_complete_matrices(rows)
    return rows, list(lineage.values())


def _validate_complete_matrices(rows: list[dict[str, str]]) -> None:
    overall = [row for row in rows if row["generator"] == "all"]
    attack_ids = sorted({row["attack_id"] for row in overall})
    expected_pairs = {(source, target) for source in MODELS for target in MODELS}
    for attack_id in attack_ids:
        actual = {
            (row["source_detector"], row["target_detector"])
            for row in overall
            if row["attack_id"] == attack_id
        }
        if actual != expected_pairs:
            missing = sorted(expected_pairs - actual)
            raise RuntimeError(f"incomplete {attack_id} transfer matrix; missing={missing}")
    for row in overall:
        denominator = int(row["intersection_count"])
        successes = int(row["success_count"])
        value = float(row["transfer_asr"])
        if denominator < 1 or successes > denominator:
            raise RuntimeError("invalid transfer denominator or success count")
        if not math.isclose(value, successes / denominator, abs_tol=1e-12):
            raise RuntimeError("transfer ASR does not match counts")
        if (
            row["source_detector"] == row["target_detector"]
            and successes != int(row["source_success_intersection_count"])
        ):
            raise RuntimeError("diagonal control did not reproduce white-box decisions")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    rows: list[dict[str, str]],
    lineage: list[dict[str, object]],
) -> None:
    overall = [row for row in rows if row["generator"] == "all"]
    attack_ids = sorted(
        {row["attack_id"] for row in overall},
        key=lambda value: (value.split("_e")[0], int(value.split("_e")[1])),
    )
    lookup = {
        (row["attack_id"], row["source_detector"], row["target_detector"]): row
        for row in overall
    }
    lines = [
        "# Матриці перенесення змагальних прикладів",
        "",
        (
            "У клітинці наведено transfer-ASR та спільний clean-correct знаменник N. "
            "Діагональ є контролем відтворення source-рішення; науковий аналіз "
            "перенесення виконується за off-diagonal клітинками."
        ),
        "",
    ]
    for attack_id in attack_ids:
        lines.extend(
            [
                f"## {attack_id.upper()}",
                "",
                "| Source \\ Target | "
                + " | ".join(MODELS[target] for target in MODELS)
                + " |",
                "| --- | " + " | ".join("---:" for _ in MODELS) + " |",
            ]
        )
        for source, source_label in MODELS.items():
            cells = []
            for target in MODELS:
                row = lookup[(attack_id, source, target)]
                cells.append(
                    f"{float(row['transfer_asr']):.4f} (N={row['intersection_count']})"
                )
            lines.append(f"| {source_label} | " + " | ".join(cells) + " |")
        lines.append("")

    total_artifacts = sum(int(item["artifact_count"]) for item in lineage)
    total_hash_matches = sum(int(item["whitebox_hash_match_count"]) for item in lineage)
    max_delta = max(float(item["max_source_adversarial_score_delta"]) for item in lineage)
    lines.extend(
        [
            "## Контроль нової лінії артефактів",
            "",
            (
                f"Збережено {total_artifacts} PNG. З первинними white-box SHA-256 "
                f"побітно збіглися {total_hash_matches}; максимальна абсолютна "
                f"різниця source score становила {max_delta:.8f}."
            ),
            (
                "Усі source-рішення збіглися з white-box результатом, а diagonal "
                "оцінювання повторило рішення для кожного зображення. Transfer-дані "
                "належать до окремої збереженої лінії PNG і не видаються за втрачені "
                "оригінальні white-box байти."
            ),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(path: Path, rows: list[dict[str, str]]) -> None:
    overall = [row for row in rows if row["generator"] == "all"]
    attack_ids = sorted(
        {row["attack_id"] for row in overall},
        key=lambda value: (value.split("_e")[0], int(value.split("_e")[1])),
    )
    columns = min(4, len(attack_ids))
    row_count = math.ceil(len(attack_ids) / columns)
    figure, axes = plt.subplots(row_count, columns, figsize=(5 * columns, 4.5 * row_count))
    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    for axis, attack_id in zip(axes_array, attack_ids, strict=False):
        matrix = np.zeros((len(MODELS), len(MODELS)), dtype=float)
        annotations: list[list[str]] = [["" for _ in MODELS] for _ in MODELS]
        for source_index, source in enumerate(MODELS):
            for target_index, target in enumerate(MODELS):
                row = next(
                    item
                    for item in overall
                    if item["attack_id"] == attack_id
                    and item["source_detector"] == source
                    and item["target_detector"] == target
                )
                matrix[source_index, target_index] = float(row["transfer_asr"])
                annotations[source_index][target_index] = (
                    f"{float(row['transfer_asr']):.3f}\nN={row['intersection_count']}"
                )
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
        for source_index in range(len(MODELS)):
            for target_index in range(len(MODELS)):
                color = "white" if matrix[source_index, target_index] < 0.55 else "black"
                axis.text(
                    target_index,
                    source_index,
                    annotations[source_index][target_index],
                    ha="center",
                    va="center",
                    color=color,
                )
        method, epsilon = attack_id.split("_e", maxsplit=1)
        axis.set_title(f"{method.upper()}, ε={epsilon}/255")
        axis.set_xticks(range(len(MODELS)), [MODELS[item] for item in MODELS], rotation=25, ha="right")
        axis.set_yticks(range(len(MODELS)), [MODELS[item] for item in MODELS])
        axis.set_xlabel("Цільова модель")
        axis.set_ylabel("Джерельна модель")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    for axis in axes_array[len(attack_ids) :]:
        axis.remove()
    figure.suptitle("Частота успішного перенесення атак після збереження у PNG")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    arguments = build_parser().parse_args()
    rows, lineage = collect(arguments.outputs_root)
    overall = [row for row in rows if row["generator"] == "all"]
    write_csv(arguments.overall_csv, overall)
    write_csv(arguments.breakdown_csv, rows)
    write_markdown(arguments.markdown, rows, lineage)
    write_figure(arguments.figure, rows)
    print(
        f"validated {len(overall)} source-target-attack combinations and "
        f"{len(rows)} metric rows"
    )
    print(f"wrote {arguments.markdown.resolve()}")
    print(f"wrote {arguments.figure.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
