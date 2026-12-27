"""One encoded video frame, as handed to the consumer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """
    One access unit of an H.264 or H.265 stream.

    ``data`` is Annex-B: every NAL unit is preceded by a four-byte start code,
    and a key frame carries the parameter sets a decoder needs to start on it.
    ``width``, ``height`` and ``fps`` are the values the device last announced,
    and are zero until it has announced any.
    """

    codec: str
    data: bytes
    keyframe: bool
    timestamp_ms: int
    width: int
    height: int
    fps: int
