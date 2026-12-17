"""Select and render deterministic adversarial examples for the thesis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MODELS = {
    "cnndetection_blur_jpg_prob0.5": "CNNDetection",
    "universalfakedetect_clip_vitl14": "UniversalFakeDetect",
    "community_forensics_vit_small_patch16_224": "Community Forensics 224",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=Path("outputs/attack-example-selection.csv"),
    )
    parser.add_argument(
        "--success-figure",
        type=Path,
        default=Path("outputs/attack-examples-whitebox-success.png"),
    )
    parser.add_argument(
        "--failure-figure",
        type=Path,
        default=Path("outputs/attack-examples-whitebox-failure.png"),
    )
    parser.add_argument(
        "--transfer-figure",
        type=Path,
        default=Path("outputs/attack-examples-transfer-contrast.png"),
    )
    return parser


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_artifacts(root: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for path in sorted(root.glob("transfer-artifacts-*/artifacts.csv")):
        for row in read_csv(path):
            key = (row["source_detector"], row["attack_id"], row["image_id"])
            if key in indexed:
                raise RuntimeError(f"duplicate artifact key: {key}")
            if not parse_bool(row["hash_verified"]):
                raise RuntimeError(f"artifact is not hash-verified: {key}")
            if not parse_bool(row["source_decision_matches_whitebox"]):
                raise RuntimeError(f"source decision mismatch: {key}")
            indexed[key] = row
    if not indexed:
        raise RuntimeError(f"no transfer artifact manifests found under {root}")
    return indexed


def closest_to_median(
    rows: list[dict[str, str]], field: str
) -> dict[str, str]:
    if not rows:
        raise RuntimeError(f"cannot select median example for empty field {field}")
    median = statistics.median(float(row[field]) for row in rows)
    return min(rows, key=lambda row: (abs(float(row[field]) - median), row["image_id"]))


def select_whitebox_examples(
    artifacts: dict[tuple[str, str, str], dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    successes: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    for source in MODELS:
        pgd_rows = [
            row
            for (current_source, attack_id, _), row in artifacts.items()
            if current_source == source
            and attack_id == "pgd_e8"
            and parse_bool(row["source_whitebox_success"])
        ]
        successes.append(closest_to_median(pgd_rows, "psnr_png"))

        fgsm_failures = [
            dict(row, threshold_margin=str(float(row["source_adversarial_score"]) - float(row["source_threshold"])))
            for (current_source, attack_id, _), row in artifacts.items()
            if current_source == source
            and attack_id == "fgsm_e8"
            and not parse_bool(row["source_whitebox_success"])
        ]
        if fgsm_failures:
            failures.append(closest_to_median(fgsm_failures, "threshold_margin"))
    return successes, failures


def select_transfer_contrast(
    root: Path,
    artifacts: dict[tuple[str, str, str], dict[str, str]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    source = "community_forensics_vit_small_patch16_224"
    attack_id = "pgd_e8"
    cnn_path = (
        root
        / "transfer-community-forensics-224-to-cnndetection-pgd-e8"
        / "transfer_scores.csv"
    )
    ufd_path = (
        root
        / "transfer-community-forensics-224-to-universalfakedetect-pgd-e8"
        / "transfer_scores.csv"
    )
    cnn_rows = {row["image_id"]: row for row in read_csv(cnn_path)}
    ufd_rows = {row["image_id"]: row for row in read_csv(ufd_path)}
    if set(cnn_rows) != set(ufd_rows):
        raise RuntimeError("transfer contrast target rows do not cover the same artifacts")

    candidates: list[dict[str, str]] = []
    for image_id in sorted(cnn_rows):
        cnn = cnn_rows[image_id]
        ufd = ufd_rows[image_id]
        if (
            parse_bool(cnn["source_whitebox_success"])
            and parse_bool(cnn["target_clean_correct"])
            and parse_bool(ufd["target_clean_correct"])
            and parse_bool(cnn["target_success"])
            and not parse_bool(ufd["target_success"])
        ):
            candidates.append(cnn)
    selected_cnn = closest_to_median(candidates, "target_score_decrease")
    selected_ufd = ufd_rows[selected_cnn["image_id"]]
    artifact = artifacts[(source, attack_id, selected_cnn["image_id"])]
    return artifact, selected_cnn, selected_ufd


def validate_selected_artifact(row: dict[str, str]) -> tuple[Path, Path]:
    original = Path(row["original_path"])
    artifact = Path(row["artifact_path"])
    if not original.is_file() or not artifact.is_file():
        raise RuntimeError(f"selected image is missing: {row['image_id']}")
    if file_sha256(artifact) != row["artifact_sha256"]:
        raise RuntimeError(f"selected artifact hash mismatch: {row['image_id']}")
    with Image.open(original) as image:
        original_size = image.size
    with Image.open(artifact) as image:
        artifact_size = image.size
    if original_size != artifact_size:
        raise RuntimeError(f"selected image geometry mismatch: {row['image_id']}")
    return original, artifact


def image_triplet(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_path, artifact_path = validate_selected_artifact(row)
    with Image.open(original_path) as image:
        original = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(artifact_path) as image:
        adversarial = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    difference = np.clip(np.abs(adversarial - original) * 16.0, 0.0, 1.0)
    return original, adversarial, difference


def render_whitebox(
    path: Path,
    rows: list[dict[str, str]],
    *,
    title: str,
) -> None:
    figure, axes = plt.subplots(len(rows), 3, figsize=(15, 4.5 * len(rows)), squeeze=False)
    for row_index, row in enumerate(rows):
        images = image_triplet(row)
        model = MODELS[row["source_detector"]]
        short_image_id = row["image_id"].split(":", maxsplit=1)[-1]
        titles = (
            f"Оригінал\n{model}\n{row['generator']}; ідентифікатор={short_image_id}",
            (
                "Змагальний PNG\n"
                f"вихідна оцінка={float(row['source_clean_score']):.4f}; "
                f"змагальна оцінка={float(row['source_adversarial_score']):.4f}; "
                f"поріг={float(row['source_threshold']):.4f}"
            ),
            (
                "|Δ| × 16\n"
                f"L∞={float(row['linf_png']):.5f}; "
                f"PSNR={float(row['psnr_png']):.2f} дБ"
            ),
        )
        for column, (image, label) in enumerate(zip(images, titles, strict=True)):
            axes[row_index, column].imshow(image)
            axes[row_index, column].set_title(label, fontsize=9)
            axes[row_index, column].axis("off")
    figure.suptitle(title)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def render_transfer_contrast(
    path: Path,
    artifact: dict[str, str],
    cnn: dict[str, str],
    ufd: dict[str, str],
) -> None:
    images = image_triplet(artifact)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, image, label in zip(
        axes,
        images,
        ("Оригінал", "Community Forensics, PGD ε=8/255", "|Δ| × 16"),
        strict=True,
    ):
        axis.imshow(image)
        axis.set_title(label)
        axis.axis("off")
    figure.suptitle(
        "Один PNG, різні рішення цільових моделей\n"
        f"{artifact['generator']}; {artifact['image_id']}; "
        f"L∞={float(artifact['linf_png']):.5f}; PSNR={float(artifact['psnr_png']):.2f} дБ\n"
        f"CNNDetection: {float(cnn['target_current_clean_score']):.4f} → "
        f"{float(cnn['target_adversarial_score']):.4f}, "
        f"поріг={float(cnn['target_threshold']):.4f}, успіх;  "
        f"UFD: {float(ufd['target_current_clean_score']):.4f} → "
        f"{float(ufd['target_adversarial_score']):.4f}, "
        f"поріг={float(ufd['target_threshold']):.4f}, невдача"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_selection(
    path: Path,
    successes: list[dict[str, str]],
    failures: list[dict[str, str]],
    contrast: tuple[dict[str, str], dict[str, str], dict[str, str]],
) -> None:
    rows: list[dict[str, str]] = []
    for selection_type, selected_rows in (
        ("whitebox_success_median_psnr", successes),
        ("whitebox_failure_median_margin", failures),
    ):
        for row in selected_rows:
            rows.append(
                {
                    "selection_type": selection_type,
                    "image_id": row["image_id"],
                    "generator": row["generator"],
                    "source_detector": row["source_detector"],
                    "attack_id": row["attack_id"],
                    "target_detector": "",
                    "original_path": row["original_path"],
                    "artifact_path": row["artifact_path"],
                    "linf_png": row["linf_png"],
                    "psnr_png": row["psnr_png"],
                    "source_clean_score": row["source_clean_score"],
                    "source_adversarial_score": row["source_adversarial_score"],
                    "target_clean_score": "",
                    "target_adversarial_score": "",
                    "target_success": "",
                }
            )
    artifact, cnn, ufd = contrast
    for target in (cnn, ufd):
        rows.append(
            {
                "selection_type": "transfer_contrast_median_cnn_score_decrease",
                "image_id": artifact["image_id"],
                "generator": artifact["generator"],
                "source_detector": artifact["source_detector"],
                "attack_id": artifact["attack_id"],
                "target_detector": target["target_detector"],
                "original_path": artifact["original_path"],
                "artifact_path": artifact["artifact_path"],
                "linf_png": artifact["linf_png"],
                "psnr_png": artifact["psnr_png"],
                "source_clean_score": artifact["source_clean_score"],
                "source_adversarial_score": artifact["source_adversarial_score"],
                "target_clean_score": target["target_current_clean_score"],
                "target_adversarial_score": target["target_adversarial_score"],
                "target_success": target["target_success"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    arguments = build_parser().parse_args()
    artifacts = collect_artifacts(arguments.outputs_root)
    successes, failures = select_whitebox_examples(artifacts)
    contrast = select_transfer_contrast(arguments.outputs_root, artifacts)
    render_whitebox(
        arguments.success_figure,
        successes,
        title="Типові успішні приклади PGD із повним доступом (ε=8/255)",
    )
    render_whitebox(
        arguments.failure_figure,
        failures,
        title="Відтворювано вибрані неуспішні приклади FGSM із повним доступом (ε=8/255)",
    )
    render_transfer_contrast(arguments.transfer_figure, *contrast)
    write_selection(arguments.selection_csv, successes, failures, contrast)
    print(f"validated {len(artifacts)} transfer-v2 artifacts")
    print(f"selected {len(successes)} successes and {len(failures)} failures")
    print(f"wrote {arguments.selection_csv.resolve()}")
    print(f"wrote {arguments.success_figure.resolve()}")
    print(f"wrote {arguments.failure_figure.resolve()}")
    print(f"wrote {arguments.transfer_figure.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
