"""Detector adapter contract used by the common benchmark runner."""

from __future__ import annotations

from typing import Protocol

from PIL import Image


class Detector(Protocol):
    """Minimal interface implemented by every third-party detector adapter."""

    @property
    def name(self) -> str:
        """Stable detector identifier stored in result files."""

    def score(self, image: Image.Image) -> float:
        """Return a raw score where larger values mean more likely synthetic."""
