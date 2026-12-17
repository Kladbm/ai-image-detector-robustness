"""Strict CSV manifest loading and validation."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = ("image_id", "path", "label", "generator", "split", "dataset")
VALID_SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True, slots=True)
class ManifestRow:
    image_id: str
    path: Path
    label: int
    generator: str
    split: str
    dataset: str


def load_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    require_files: bool = True,
) -> list[ManifestRow]:
    """Load a manifest and fail early on ambiguous or leaking records."""

    manifest = Path(manifest_path).resolve()
    root = Path(data_root).resolve() if data_root is not None else manifest.parent
    rows: list[ManifestRow] = []
    seen_ids: set[str] = set()

    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

        for line_number, raw in enumerate(reader, start=2):
            image_id = raw["image_id"].strip()
            if not image_id:
                raise ValueError(f"Line {line_number}: image_id is empty")
            if image_id in seen_ids:
                raise ValueError(f"Line {line_number}: duplicate image_id {image_id!r}")
            seen_ids.add(image_id)

            try:
                label = int(raw["label"])
            except ValueError as error:
                raise ValueError(f"Line {line_number}: label must be 0 or 1") from error
            if label not in (0, 1):
                raise ValueError(f"Line {line_number}: label must be 0 or 1")

            split = raw["split"].strip().lower()
            if split not in VALID_SPLITS:
                raise ValueError(f"Line {line_number}: split must be one of {sorted(VALID_SPLITS)}")

            raw_path = Path(raw["path"].strip())
            image_path = raw_path if raw_path.is_absolute() else root / raw_path
            image_path = image_path.resolve()
            if require_files and not image_path.is_file():
                raise FileNotFoundError(f"Line {line_number}: image not found: {image_path}")

            generator = raw["generator"].strip()
            dataset = raw["dataset"].strip()
            if not generator or not dataset:
                raise ValueError(f"Line {line_number}: generator and dataset are required")
            if label == 0 and generator.lower() != "real":
                raise ValueError(f"Line {line_number}: authentic images must use generator='real'")

            rows.append(
                ManifestRow(
                    image_id=image_id,
                    path=image_path,
                    label=label,
                    generator=generator,
                    split=split,
                    dataset=dataset,
                )
            )

    if not rows:
        raise ValueError("Manifest contains no records")
    return rows


def validate_no_cross_split_leakage(
    rows: Iterable[ManifestRow],
    *,
    check_content_hashes: bool = True,
    content_hashes: Mapping[str, str] | None = None,
) -> None:
    """Reject repeated paths or byte-identical files across data splits."""

    materialized = list(rows)
    path_splits: dict[Path, set[str]] = {}
    for row in materialized:
        path_splits.setdefault(row.path, set()).add(row.split)
    repeated_paths = {path: splits for path, splits in path_splits.items() if len(splits) > 1}
    if repeated_paths:
        path, splits = next(iter(repeated_paths.items()))
        raise ValueError(f"file path occurs across splits {sorted(splits)}: {path}")

    if not check_content_hashes:
        return
    hashes = content_hashes or collect_file_hashes(materialized)
    digest_splits: dict[str, set[str]] = {}
    digest_paths: dict[str, Path] = {}
    for row in materialized:
        digest = hashes[row.image_id]
        digest_splits.setdefault(digest, set()).add(row.split)
        digest_paths.setdefault(digest, row.path)
    repeated_content = {
        digest: splits for digest, splits in digest_splits.items() if len(splits) > 1
    }
    if repeated_content:
        digest, splits = next(iter(repeated_content.items()))
        raise ValueError(
            "byte-identical image content occurs across splits "
            f"{sorted(splits)}: {digest_paths[digest]} (sha256={digest})"
        )


def collect_file_hashes(rows: Iterable[ManifestRow]) -> dict[str, str]:
    """Return one content hash per stable image identifier."""

    return {row.image_id: file_sha256(row.path) for row in rows}


def dataset_sha256(
    rows: Iterable[ManifestRow], *, content_hashes: Mapping[str, str] | None = None
) -> str:
    """Fingerprint manifest semantics together with every image's bytes."""

    materialized = sorted(rows, key=lambda row: row.image_id)
    hashes = content_hashes or collect_file_hashes(materialized)
    digest = hashlib.sha256()
    for row in materialized:
        fields = (
            row.image_id,
            str(row.label),
            row.generator,
            row.split,
            row.dataset,
            hashes[row.image_id],
        )
        digest.update("\0".join(fields).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
