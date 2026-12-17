"""Download and verify the official Community Forensics 224 checkpoint."""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_URL = (
    "https://huggingface.co/OwensLab/commfor-model-224/resolve/main/"
    "model.safetensors?download=true"
)
DESTINATION = Path("models/weights/community_forensics_224/model.safetensors")
EXPECTED_BYTES = 86_678_644
EXPECTED_SHA256 = "a6cc439d5a6d2dfadd60c77d27a2838ad55b34e601ecd30f46ad97266d6ac4e0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path) -> tuple[int, str]:
    size = path.stat().st_size
    digest = sha256(path)
    if size != EXPECTED_BYTES:
        raise RuntimeError(f"checkpoint size mismatch: expected {EXPECTED_BYTES}, got {size}")
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")
    return size, digest


def main() -> int:
    destination = DESTINATION.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        size, digest = verify(destination)
        print(f"already present: {destination}")
        print(f"bytes: {size}")
        print(f"sha256: {digest}")
        return 0

    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(SOURCE_URL, headers={"User-Agent": "aigid-robustness/0.1"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            content_type = response.headers.get_content_type()
            if content_type in {"text/html", "text/plain"}:
                raise RuntimeError(f"unexpected response content type: {content_type}")
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify(temporary)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    size, digest = verify(destination)
    print(f"downloaded: {destination}")
    print(f"bytes: {size}")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
