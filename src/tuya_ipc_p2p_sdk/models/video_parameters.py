"""The stream parameters a camera announces alongside a key frame."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VideoParameters:
    """The picture size and frame rate a key frame's extension announces."""

    width: int
    height: int
    fps: int
