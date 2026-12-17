"""Download and verify the official UniversalFakeDetect model components."""

from __future__ import annotations

import hashlib
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True, slots=True)
class Artifact:
    url: str
    destination: Path
    expected_bytes: int
    expected_sha256: str


ARTIFACTS = (
    Artifact(
        url=(
            "https://raw.githubusercontent.com/WisconsinAIVision/"
            "UniversalFakeDetect/main/pretrained_weights/fc_weights.pth"
        ),
        destination=Path("models/weights/universalfakedetect/fc_weights.pth"),
        expected_bytes=4_083,
        expected_sha256="477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847",
    ),
    Artifact(
        url=(
            "https://openaipublic.azureedge.net/clip/models/"
            "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/"
            "ViT-L-14.pt"
        ),
        destination=Path("models/weights/clip/ViT-L-14.pt"),
        expected_bytes=932_768_134,
        expected_sha256="b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, artifact: Artifact) -> tuple[int, str]:
    size = path.stat().st_size
    digest = sha256(path)
    if size != artifact.expected_bytes:
        raise RuntimeError(
            f"checkpoint size mismatch for {path}: expected {artifact.expected_bytes}, got {size}"
        )
    if digest != artifact.expected_sha256:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch for {path}: "
            f"expected {artifact.expected_sha256}, got {digest}"
        )
    return size, digest


def fetch(artifact: Artifact) -> None:
    destination = artifact.destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        size, digest = verify(destination, artifact)
        print(f"already present: {destination}")
        print(f"bytes: {size}")
        print(f"sha256: {digest}")
        return

    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(artifact.url, headers={"User-Agent": "aigid-robustness/0.1"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            content_type = response.headers.get_content_type()
            if content_type in {"text/html", "text/plain"}:
                raise RuntimeError(f"unexpected response content type: {content_type}")
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify(temporary, artifact)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    size, digest = verify(destination, artifact)
    print(f"downloaded: {destination}")
    print(f"bytes: {size}")
    print(f"sha256: {digest}")


def main() -> int:
    for artifact in ARTIFACTS:
        fetch(artifact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
