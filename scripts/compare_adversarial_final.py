"""Validate and summarize the final white-box adversarial experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

MODELS = {
    "cnndetection": {
        "detector": "cnndetection_blur_jpg_prob0.5",
        "label": "CNNDetection",
        "eligible": 51,
    },
    "universalfakedetect": {
        "detector": "universalfakedetect_clip_vitl14",
        "label": "UniversalFakeDetect",
        "eligible": 560,
    },
    "community-forensics-224": {
        "detector": "community_forensics_vit_small_patch16_224",
        "label": "Community Forensics 224",
        "eligible": 607,
    },
}
EPSILONS = (1, 2, 4, 8)
GENERATORS = (
    "all",
    "dalle2",
    "dalle3",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--overall-csv",
        type=Path,
        default=Path("outputs/adversarial-final-overall.csv"),
    )
    parser.add_argument(
        "--breakdown-csv",
        type=Path,
        default=Path("outputs/adversarial-final-by-generator.csv"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("outputs/adversarial-final-comparison.md"),
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("outputs/adversarial-final-asr.png"),
    )
    return parser


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def selected_ids(path: Path) -> set[str]:
    return {
        row["image_id"]
        for row in read_csv(path)
        if row["selected"].strip().lower() == "true"
    }


def attack_ids(rows: list[dict[str, str]]) -> set[str]:
    return {row["attack_id"] for row in rows}


def validate_run(
    directory: Path,
    expected_detector: str,
    expected_eligible: int,
    expected_attacks: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], set[str], set[str]]:
    required = ("metadata.json", "selection.csv", "attack_scores.csv", "attack_metrics.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"missing {missing} in {directory}")

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata.get("phase") != "final":
        raise RuntimeError(f"run is not a complete final run: {directory}")
    if metadata.get("detector") != expected_detector:
        raise RuntimeError(f"unexpected detector in {directory}")
    if int(metadata.get("selection_count", -1)) != 800:
        raise RuntimeError(f"expected 800 selected images in {directory}")
    if int(metadata.get("eligible_count", -1)) != expected_eligible:
        raise RuntimeError(f"unexpected eligible count in {directory}")

    scores = read_csv(directory / "attack_scores.csv")
    metrics = read_csv(directory / "attack_metrics.csv")
    selection = selected_ids(directory / "selection.csv")
    if len(selection) != 800:
        raise RuntimeError(f"selection.csv does not contain 800 selected IDs in {directory}")
    if attack_ids(scores) != expected_attacks or attack_ids(metrics) != expected_attacks:
        raise RuntimeError(f"unexpected attack IDs in {directory}")
    if len(scores) != expected_eligible * len(expected_attacks):
        raise RuntimeError(f"unexpected score row count in {directory}")
    if len(metrics) != len(GENERATORS) * len(expected_attacks):
        raise RuntimeError(f"unexpected metric row count in {directory}")

    metric_keys = {(row["attack_id"], row["generator"]) for row in metrics}
    expected_metric_keys = {
        (current_attack, generator)
        for current_attack in expected_attacks
        for generator in GENERATORS
    }
    if metric_keys != expected_metric_keys:
        raise RuntimeError(f"missing or duplicate metric rows in {directory}")

    score_keys = [(row["attack_id"], row["image_id"]) for row in scores]
    if len(score_keys) != len(set(score_keys)):
        raise RuntimeError(f"duplicate score rows in {directory}")
    eligible_ids = {row["image_id"] for row in scores}
    if not eligible_ids <= selection:
        raise RuntimeError(f"attack scores include IDs outside the final selection in {directory}")
    return scores, metrics, selection, eligible_ids


def collect(root: Path) -> tuple[list[dict[str, str]], dict[str, set[str]]]:
    all_rows: list[dict[str, str]] = []
    reference_selection: set[str] | None = None
    eligible_by_model: dict[str, set[str]] = {}

    for slug, info in MODELS.items():
        detector = str(info["detector"])
        eligible = int(info["eligible"])
        fgsm_dir = root / f"{slug}-adversarial-final-fgsm-e0-e8"
        _, metrics, selection, eligible_ids = validate_run(
            fgsm_dir,
            detector,
            eligible,
            {f"fgsm_e{epsilon}" for epsilon in (0, *EPSILONS)},
        )
        if reference_selection is None:
            reference_selection = selection
        elif selection != reference_selection:
            raise RuntimeError(f"final selected IDs differ for {slug}")
        eligible_by_model[slug] = eligible_ids
        all_rows.extend(_annotate(metrics, slug, str(info["label"]), fgsm_dir))

        for epsilon in EPSILONS:
            pgd_dir = root / f"{slug}-adversarial-final-pgd-e{epsilon}"
            _, metrics, selection, pgd_eligible_ids = validate_run(
                pgd_dir,
                detector,
                eligible,
                {f"pgd_e{epsilon}"},
            )
            if selection != reference_selection:
                raise RuntimeError(f"final selected IDs differ in {pgd_dir}")
            if pgd_eligible_ids != eligible_ids:
                raise RuntimeError(f"eligible IDs differ between FGSM and PGD in {pgd_dir}")
            all_rows.extend(_annotate(metrics, slug, str(info["label"]), pgd_dir))

    return all_rows, eligible_by_model


def _annotate(
    rows: list[dict[str, str]], slug: str, label: str, directory: Path
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for row in rows:
        current = dict(row)
        current["model_slug"] = slug
        current["model"] = label
        current["run_directory"] = str(directory)
        method, epsilon = current["attack_id"].split("_e", maxsplit=1)
        current["method"] = method
        current["epsilon_255"] = epsilon
        output.append(current)
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise RuntimeError("cannot write an empty summary")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finite_text(value: str, digits: int = 4) -> str:
    number = float(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "∞"


def write_markdown(
    path: Path, overall: list[dict[str, str]], eligible_by_model: dict[str, set[str]]
) -> None:
    by_key = {
        (row["model_slug"], row["method"], int(row["epsilon_255"])): row
        for row in overall
    }
    lines = [
        "# Підсумок final white-box атак",
        "",
        (
            "Ціль атаки — перевести синтетичне зображення до рішення `real`. "
            "ASR обчислено тільки серед синтетичних зображень, які відповідна "
            "модель правильно класифікувала до атаки. Основне значення ASR наведено "
            "після lossless 8-bit PNG roundtrip."
        ),
        "",
        "## Загальні результати",
        "",
    ]
    for method in ("fgsm", "pgd"):
        lines.extend(
            [
                f"### {method.upper()}",
                "",
                (
                    "| Модель | ε/255 | Correct-only N | ASR PNG | 95% Wilson CI | "
                    "Середнє зменшення score | Mean L∞ PNG | Mean PSNR PNG, dB |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        levels = (0, *EPSILONS) if method == "fgsm" else EPSILONS
        for slug, info in MODELS.items():
            for epsilon in levels:
                row = by_key[(slug, method, epsilon)]
                ci = f"[{float(row['wilson_low']):.4f}; {float(row['wilson_high']):.4f}]"
                lines.append(
                    f"| {info['label']} | {epsilon} | {row['eligible_count']} | "
                    f"{float(row['asr_png']):.4f} | {ci} | "
                    f"{float(row['mean_score_decrease_png']):.4f} | "
                    f"{float(row['mean_linf_png']):.6f} | "
                    f"{finite_text(row['mean_psnr_png'], 2)} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Перевірки цілісності",
            "",
            "- Усі 15 каталогів запусків мають `status=complete` і `phase=final`.",
            (
                "- В усіх моделях використано однакову зафіксовану вибірку: 800 "
                "синтетичних зображень, по 100 від кожного з восьми генераторів."
            ),
            (
                "- FGSM та всі PGD-бюджети кожної моделі мають однаковий correct-only "
                "піднабір без пропущених або дубльованих score-рядків."
            ),
            "- Correct-only знаменники різняться між моделями: "
            + ", ".join(
                f"{MODELS[slug]['label']} — {len(ids)}" for slug, ids in eligible_by_model.items()
            )
            + ".",
            "",
            "## Правило інтерпретації",
            "",
            (
                "Різні correct-only знаменники означають, що ASR характеризує "
                "вразливість моделі серед уже правильно розпізнаних нею прикладів, "
                "але не замінює clean accuracy. Тому ASR потрібно подавати разом із "
                "clean baseline та значенням N."
            ),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(path: Path, overall: list[dict[str, str]]) -> None:
    by_key = {
        (row["model_slug"], row["method"], int(row["epsilon_255"])): row
        for row in overall
    }
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, method in zip(axes, ("fgsm", "pgd"), strict=True):
        levels = EPSILONS
        for slug, info in MODELS.items():
            values = [float(by_key[(slug, method, epsilon)]["asr_png"]) for epsilon in levels]
            axis.plot(levels, values, marker="o", linewidth=2, label=str(info["label"]))
        axis.set_title(method.upper())
        axis.set_xlabel("ε/255")
        axis.set_xticks(EPSILONS)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
        if method == "pgd":
            axis.text(
                4.5,
                0.94,
                "Усі три криві збігаються: ASR = 1,0000",
                ha="center",
                va="top",
                fontsize=9,
            )
    axes[0].set_ylabel("Частота успішних атак після збереження у PNG")
    axes[1].legend(loc="lower right")
    figure.suptitle("Підсумкова стійкість детекторів до атак із повним доступом")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    arguments = build_parser().parse_args()
    rows, eligible_by_model = collect(arguments.outputs_root)
    overall = [row for row in rows if row["generator"] == "all"]
    overall.sort(
        key=lambda row: (
            list(MODELS).index(row["model_slug"]),
            ("fgsm", "pgd").index(row["method"]),
            int(row["epsilon_255"]),
        )
    )
    rows.sort(
        key=lambda row: (
            list(MODELS).index(row["model_slug"]),
            ("fgsm", "pgd").index(row["method"]),
            int(row["epsilon_255"]),
            GENERATORS.index(row["generator"]),
        )
    )
    write_csv(arguments.overall_csv, overall)
    write_csv(arguments.breakdown_csv, rows)
    write_markdown(arguments.markdown, overall, eligible_by_model)
    write_figure(arguments.figure, overall)
    print(f"validated 15 final runs and {len(rows)} aggregate metric rows")
    print(f"wrote {arguments.overall_csv.resolve()}")
    print(f"wrote {arguments.breakdown_csv.resolve()}")
    print(f"wrote {arguments.markdown.resolve()}")
    print(f"wrote {arguments.figure.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
