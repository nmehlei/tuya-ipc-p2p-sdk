"""One RTP-framed media message, as read off a media conversation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MediaMessage:
    """
    The header fields of one message that matter, and its RTP payload.

    ``timestamp_ms`` is the capture time the device stamped on the message,
    ``rtp_timestamp`` the one in the RTP header, which is what groups the
    packets of one access unit. ``extension`` is empty on every message but
    the ones that announce stream parameters.
    """

    timestamp_ms: int
    extension: bytes
    marker: bool
    rtp_timestamp: int
    payload: bytes
