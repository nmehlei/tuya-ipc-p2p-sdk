"""One packet of encoded audio, as handed to the consumer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """
    A run of G.711 samples from a camera's microphone.

    ``codec`` is ``pcm_alaw`` or ``pcm_mulaw``, the names ffmpeg knows the two
    G.711 companding laws by, and ``data`` holds one byte per sample.
    ``timestamp_ms`` is the capture time of the first sample, on the same clock
    as the video frames of the session, which is what lets a consumer keep the
    two in step.
    """

    codec: str
    data: bytes
    timestamp_ms: int
    sample_rate: int
    channels: int
