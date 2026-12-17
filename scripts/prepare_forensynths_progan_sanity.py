"""Verify and selectively extract a balanced official ProGAN sanity set."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo

from PIL import Image

ARCHIVE = Path("data/raw/forensynths/progan_testset.zip")
EXPECTED_SHA256 = "206c39e2b12395680c50cc631cfeecc6ca51db0cb1ac543b0a9558e4a11e7d8b"
DESTINATION = Path("data/raw/forensynths/progan_sanity")
MANIFEST = Path("data/manifests/forensynths_progan_sanity.csv")
METADATA = Path("data/manifests/forensynths_progan_sanity_metadata.json")
SEED = 20261023
VALIDATION_PER_CATEGORY = 10
TEST_PER_CATEGORY = 40
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_member(info: ZipInfo) -> PurePosixPath:
    member = PurePosixPath(info.filename)
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"unsafe archive member: {info.filename}")
    unix_mode = info.external_attr >> 16
    if unix_mode & 0o170000 == 0o120000:
        raise ValueError(f"symbolic link is not allowed: {info.filename}")
    return member


def selection_rank(filename: str) -> str:
    return hashlib.sha256(f"{SEED}:{filename}".encode()).hexdigest()


def main() -> int:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    archive_sha256 = sha256(ARCHIVE)
    if archive_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"archive SHA-256 mismatch: expected {EXPECTED_SHA256}, got {archive_sha256}"
        )

    grouped: dict[tuple[str, int], list[ZipInfo]] = defaultdict(list)
    with ZipFile(ARCHIVE) as archive:
        for info in archive.infolist():
            member = validate_member(info)
            if info.is_dir() or member.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            parts = member.parts
            label_indices = [
                index for index, part in enumerate(parts) if part in {"0_real", "1_fake"}
            ]
            if len(label_indices) != 1 or label_indices[0] < 1:
                raise ValueError(f"unexpected ProGAN archive layout: {info.filename}")
            label_index = label_indices[0]
            category = parts[label_index - 1]
            label = 0 if parts[label_index] == "0_real" else 1
            grouped[(category, label)].append(info)

        categories = sorted({category for category, _ in grouped})
        if len(categories) != 20:
            raise ValueError(f"expected 20 ProGAN categories, found {len(categories)}")

        selected: list[tuple[str, int, str, ZipInfo]] = []
        required_per_label = VALIDATION_PER_CATEGORY + TEST_PER_CATEGORY
        for category in categories:
            for label in (0, 1):
                candidates = sorted(
                    grouped[(category, label)], key=lambda item: selection_rank(item.filename)
                )
                if len(candidates) < required_per_label:
                    raise ValueError(f"not enough images for {category}/label={label}")
                for index, info in enumerate(candidates[:required_per_label]):
                    split = "validation" if index < VALIDATION_PER_CATEGORY else "test"
                    selected.append((category, label, split, info))

        DESTINATION.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str | int]] = []
        for category, label, split, info in selected:
            member = PurePosixPath(info.filename)
            label_name = "real" if label == 0 else "fake"
            destination = DESTINATION / category / label_name / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = archive.read(info)
            if destination.is_file() and destination.read_bytes() != payload:
                raise ValueError(f"existing extracted file differs: {destination}")
            if not destination.is_file():
                destination.write_bytes(payload)
            with Image.open(destination) as image:
                image.verify()
            rows.append(
                {
                    "image_id": f"progan:{category}:{label_name}:{member.stem}",
                    "path": Path(os.path.relpath(destination, MANIFEST.parent)).as_posix(),
                    "label": label,
                    "generator": "real" if label == 0 else "progan",
                    "split": split,
                    "dataset": "ForenSynths-ProGAN-official",
                }
            )

    rows.sort(key=lambda row: str(row["image_id"]))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("image_id", "path", "label", "generator", "split", "dataset"),
        )
        writer.writeheader()
        writer.writerows(rows)

    split_counts: dict[str, int] = defaultdict(int)
    label_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        split_counts[str(row["split"])] += 1
        label_counts[str(row["label"])] += 1
    metadata = {
        "status": "complete",
        "source": (
            "https://huggingface.co/datasets/sywang/CNNDetection/resolve/"
            "2dd6d95d4333188b8616f3d34970ea800ca1e339/progan_testset.zip"
        ),
        "archive": str(ARCHIVE),
        "archive_sha256": archive_sha256,
        "selection": "sha256(seed:archive_member), first 50 per category and label",
        "seed": SEED,
        "category_count": len(categories),
        "validation_per_category_and_label": VALIDATION_PER_CATEGORY,
        "test_per_category_and_label": TEST_PER_CATEGORY,
        "row_count": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
    }
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
