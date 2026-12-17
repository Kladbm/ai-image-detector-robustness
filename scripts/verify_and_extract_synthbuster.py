"""Verify and safely extract the official Synthbuster benchmark archives."""

from __future__ import annotations

import hashlib
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

ARCHIVE_ROOT = Path("data/raw/archives")


@dataclass(frozen=True, slots=True)
class ArchiveSpec:
    filename: str
    size: int
    md5: str
    destination: Path


ARCHIVES = (
    ArchiveSpec(
        "synthbuster.zip",
        12_372_557_226,
        "0695bd328e16ea21c5c9cc2ae1d994ff",
        Path("data/raw"),
    ),
    ArchiveSpec(
        "real_RAISE_1k.zip",
        1_646_333_296,
        "a6aad7728226218f22a28b9c9aacaa2c",
        Path("data/raw/synthbuster"),
    ),
)


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path, specification: ArchiveSpec) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"archive not found: {path}")
    size = path.stat().st_size
    if size != specification.size:
        raise RuntimeError(
            f"archive size mismatch for {path.name}: expected {specification.size}, got {size}"
        )
    digest = file_md5(path)
    if digest != specification.md5:
        raise RuntimeError(
            f"archive MD5 mismatch for {path.name}: expected {specification.md5}, got {digest}"
        )
    print(f"verified {path.name}: {size} bytes, md5={digest}")


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f"unsafe archive member: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != member.file_size:
                    raise RuntimeError(f"existing file differs from archive member: {target}")
                if file_crc32(target) != member.CRC:
                    raise RuntimeError(f"existing file fails CRC verification: {target}")
                continue
            crc = 0
            with zipped.open(member) as source, target.open("xb") as output:
                while chunk := source.read(8 * 1024 * 1024):
                    output.write(chunk)
                    crc = zlib.crc32(chunk, crc)
            if crc != member.CRC:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"extracted file fails CRC verification: {target}")
    print(f"extracted {archive.name} -> {root}")


def file_crc32(path: Path) -> int:
    checksum = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum


def main() -> int:
    archive_root = ARCHIVE_ROOT.resolve()
    for specification in ARCHIVES:
        archive = archive_root / specification.filename
        verify_archive(archive, specification)
        safe_extract(archive, specification.destination.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
