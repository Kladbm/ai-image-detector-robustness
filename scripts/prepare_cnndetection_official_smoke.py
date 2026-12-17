"""Download the two official CNNDetection examples used for a smoke test."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

SOURCES = {
    "real.png": "https://raw.githubusercontent.com/PeterWang512/CNNDetection/master/examples/real.png",
    "fake.png": "https://raw.githubusercontent.com/PeterWang512/CNNDetection/master/examples/fake.png",
}
DESTINATION = Path("tmp/smoke/cnndetection")


def main() -> int:
    destination = DESTINATION.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = destination / name
        if not target.is_file():
            request = Request(url, headers={"User-Agent": "aigid-robustness/0.1"})
            with urlopen(request, timeout=60) as response, target.open("wb") as output:
                shutil.copyfileobj(response, output)
        print(f"{name}: {target.stat().st_size} bytes, sha256={_sha256(target)}")
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
