"""Build a leakage-resistant paired manifest for Synthbuster and RAISE-1k."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".webp"}
DEFAULT_SYNTHETIC_GROUPS = (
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
    parser.add_argument("--root", type=Path, default=Path("data/raw/synthbuster"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/synthbuster_raise1k.csv"),
    )
    parser.add_argument("--validation-count", type=int, default=200)
    parser.add_argument(
        "--pair-count",
        type=int,
        default=None,
        help="optional deterministic number of paired prompts for a pilot manifest",
    )
    parser.add_argument("--expected-per-group", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument(
        "--generator",
        action="append",
        dest="generators",
        help=(
            "synthetic generator directory to include; repeat for multiple groups. "
            "By default, selects the eight lossless-PNG Synthbuster groups and "
            "excludes Firefly because its files contain JPEG bitstreams."
        ),
    )
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    root = arguments.root.resolve()
    output = arguments.output.resolve()
    if arguments.validation_count < 1:
        raise ValueError("--validation-count must be positive")

    real_directories = [path for path in root.rglob("real_RAISE_1k") if path.is_dir()]
    if len(real_directories) != 1:
        raise RuntimeError(
            f"expected exactly one real_RAISE_1k directory under {root}, "
            f"found {len(real_directories)}"
        )
    real_directory = real_directories[0]
    dataset_root = real_directory.parent
    group_directories = [
        path
        for path in sorted(dataset_root.iterdir(), key=lambda candidate: candidate.name.lower())
        if path.is_dir() and any(_is_image(item) for item in path.iterdir())
    ]
    requested_generators = tuple(arguments.generators or DEFAULT_SYNTHETIC_GROUPS)
    if len(set(requested_generators)) != len(requested_generators):
        raise ValueError("--generator values must be unique")
    directories_by_name = {path.name: path for path in group_directories}
    missing_generators = sorted(set(requested_generators) - set(directories_by_name))
    if missing_generators:
        raise RuntimeError(f"generator directories not found: {missing_generators}")
    synthetic_directories = [directories_by_name[name] for name in requested_generators]
    if not synthetic_directories:
        raise RuntimeError(f"no synthetic generator directories found under {dataset_root}")

    real_images = _indexed_images(real_directory, arguments.expected_per_group)
    synthetic_groups = {
        directory.name: _indexed_images(directory, arguments.expected_per_group)
        for directory in synthetic_directories
    }
    real_keys = set(real_images)
    for generator, images in synthetic_groups.items():
        if set(images) != real_keys:
            missing = sorted(real_keys - set(images))[:5]
            unexpected = sorted(set(images) - real_keys)[:5]
            raise RuntimeError(
                f"paired stems differ for {generator}: missing={missing}, unexpected={unexpected}"
            )

    pair_count = len(real_keys) if arguments.pair_count is None else arguments.pair_count
    if pair_count < 2 or pair_count > len(real_keys):
        raise ValueError(f"pair count must be in [2, {len(real_keys)}]")
    if arguments.validation_count >= pair_count:
        raise ValueError("validation count must leave at least one paired test example")
    keys = sorted(real_keys)
    random.Random(arguments.seed).shuffle(keys)
    selected_keys = set(keys[:pair_count])
    validation_keys, linked_components = _select_validation_keys(
        selected_keys,
        [real_images, *synthetic_groups.values()],
        target_count=arguments.validation_count,
        seed=arguments.seed,
    )

    records: list[dict[str, str | int]] = []
    for key in sorted(selected_keys):
        records.append(
            _manifest_record(
                output,
                image_id=f"real:{key}",
                path=real_images[key],
                label=0,
                generator="real",
                split=_split_for(key, validation_keys),
                dataset="RAISE-1k",
            )
        )
    for generator, images in synthetic_groups.items():
        for key in sorted(selected_keys):
            records.append(
                _manifest_record(
                    output,
                    image_id=f"{generator}:{key}",
                    path=images[key],
                    label=1,
                    generator=generator,
                    split=_split_for(key, validation_keys),
                    dataset="Synthbuster",
                )
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image_id", "path", "label", "generator", "split", "dataset"],
        )
        writer.writeheader()
        writer.writerows(records)

    counts = Counter((str(record["split"]), str(record["generator"])) for record in records)
    print(f"manifest: {output}")
    print(f"dataset root: {dataset_root}")
    print(f"records: {len(records)}")
    print(f"generators: {len(synthetic_groups)}")
    print(f"content-linked stem groups: {linked_components}")
    for (split, generator), count in sorted(counts.items()):
        print(f"{split:10} {generator:30} {count}")
    return 0


def _indexed_images(directory: Path, expected_count: int) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in sorted(directory.iterdir(), key=lambda candidate: candidate.name.lower()):
        if not _is_image(path):
            continue
        key = path.stem.lower()
        if key in images:
            raise RuntimeError(f"duplicate image stem in {directory}: {key}")
        with Image.open(path) as image:
            if image.format != "PNG":
                raise RuntimeError(
                    f"expected a lossless PNG bitstream, found {image.format}: {path}"
                )
        images[key] = path.resolve()
    if len(images) != expected_count:
        raise RuntimeError(f"expected {expected_count} images in {directory}, found {len(images)}")
    return images


def _manifest_record(
    output: Path,
    *,
    image_id: str,
    path: Path,
    label: int,
    generator: str,
    split: str,
    dataset: str,
) -> dict[str, str | int]:
    relative_path = Path(os.path.relpath(path, output.parent)).as_posix()
    return {
        "image_id": image_id,
        "path": relative_path,
        "label": label,
        "generator": generator,
        "split": split,
        "dataset": dataset,
    }


def _select_validation_keys(
    selected_keys: set[str],
    image_groups: list[dict[str, Path]],
    *,
    target_count: int,
    seed: int,
) -> tuple[set[str], int]:
    """Keep byte-identical content under different stems in the same split."""
    digest_keys: dict[str, set[str]] = {}
    for images in image_groups:
        for key in selected_keys:
            digest = _sha256(images[key])
            digest_keys.setdefault(digest, set()).add(key)

    neighbours = {key: {key} for key in selected_keys}
    for equivalent_keys in digest_keys.values():
        if len(equivalent_keys) < 2:
            continue
        for key in equivalent_keys:
            neighbours[key].update(equivalent_keys)

    components: list[set[str]] = []
    unseen = set(selected_keys)
    while unseen:
        pending = [unseen.pop()]
        component: set[str] = set()
        while pending:
            key = pending.pop()
            if key in component:
                continue
            component.add(key)
            pending.extend(neighbours[key] - component)
        unseen.difference_update(component)
        components.append(component)

    random.Random(seed ^ 0xA16D).shuffle(components)
    validation_keys: set[str] = set()
    for component in components:
        if len(validation_keys) == target_count:
            break
        if len(component) <= target_count - len(validation_keys):
            validation_keys.update(component)
    if len(validation_keys) != target_count:
        raise RuntimeError(
            "could not create an exact validation split without separating "
            "byte-identical image content"
        )
    linked_components = sum(len(component) > 1 for component in components)
    return validation_keys, linked_components


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_for(key: str, validation_keys: set[str]) -> str:
    return "validation" if key in validation_keys else "test"


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


if __name__ == "__main__":
    sys.exit(main())
