"""
RTP-framed media messages.

Cameras that encode H.264 or H.265 do not use the JPEG chunk layout of
``media.py``. Their media conversations carry a byte stream of messages, each
one RTP packet behind a small header::

    +0   uint16   stream kind
    +2   uint16   version (1)
    +4   uint32   zero
    +8   uint64   capture time, milliseconds since the epoch
    +16  uint32   extension length
    +20  uint32   zero
    +24  …        extension
    +n   uint32   RTP packet length
    +n+4 …        RTP packet

All integers are little-endian. Video key frames carry an eight-byte extension,
``type u16 | width u16 | height u16 | fps u16``; other video packets carry none.
Every audio packet carries one of the same size,
``type u16 | sample rate u16 | u16 | u16``, whose sample rate is an index into
the rates the vendor SDK enumerates. What its last two fields mean — they are
the sample width and the channel count in some order — has not been pinned
down, and every device seen so far sends mono.

A message is not aligned to the encrypted records that transport it: a record
ends where the sender's buffer did, and the next record continues the message.
So the decrypted records have to be concatenated before they are parsed.
"""

from __future__ import annotations

from .exceptions import TuyaIpcP2pProtocolError
from .models import MediaMessage, VideoParameters

VIDEO_EXTENSION_TYPE = 1
AUDIO_EXTENSION_TYPE = 2

# The sample rates an audio extension can name, in the order the vendor SDK
# enumerates them.
_AUDIO_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)

_FIXED_HEADER_LENGTH = 24
_LENGTH_FIELD_LENGTH = 4
_MAX_EXTENSION_LENGTH = 64
_MAX_RTP_LENGTH = 65535
_RTP_HEADER_LENGTH = 12
_RTP_VERSION_MASK = 0xC0
_RTP_VERSION = 0x80
_RTP_MARKER_FLAG = 0x80
_RTP_PAYLOAD_TYPE_MASK = 0x7F
_AUDIO_EXTENSION_LENGTH = 4
_VIDEO_EXTENSION_LENGTH = 8


def read_media_message(buffer: bytes | bytearray) -> tuple[MediaMessage | None, int]:
    """
    Parse the message at the start of a buffer.

    Returns the message and how many bytes it occupied, or ``(None, 0)`` when
    the buffer does not hold a whole message yet. A buffer that cannot be the
    start of a message raises, so the caller can drop it and resynchronise.
    """
    if len(buffer) < _FIXED_HEADER_LENGTH + _LENGTH_FIELD_LENGTH:
        return None, 0
    extension_length = int.from_bytes(buffer[16:20], "little")
    if (
        extension_length > _MAX_EXTENSION_LENGTH
        or any(buffer[4:8])
        or any(buffer[20:24])
        or int.from_bytes(buffer[2:4], "little") != 1
    ):
        raise TuyaIpcP2pProtocolError("Failed to parse a media message: not a message header")
    rtp_start = _FIXED_HEADER_LENGTH + extension_length + _LENGTH_FIELD_LENGTH
    if len(buffer) < rtp_start:
        return None, 0
    rtp_length = int.from_bytes(buffer[rtp_start - _LENGTH_FIELD_LENGTH : rtp_start], "little")
    if not _RTP_HEADER_LENGTH <= rtp_length <= _MAX_RTP_LENGTH:
        raise TuyaIpcP2pProtocolError("Failed to parse a media message: implausible RTP length")
    end = rtp_start + rtp_length
    if len(buffer) < end:
        return None, 0
    rtp = bytes(buffer[rtp_start:end])
    return (
        MediaMessage(
            timestamp_ms=int.from_bytes(buffer[8:16], "little"),
            extension=bytes(buffer[_FIXED_HEADER_LENGTH : _FIXED_HEADER_LENGTH + extension_length]),
            marker=bool(rtp[1] & _RTP_MARKER_FLAG),
            rtp_timestamp=int.from_bytes(rtp[4:8], "big"),
            payload=_rtp_payload(rtp),
            payload_type=rtp[1] & _RTP_PAYLOAD_TYPE_MASK,
        ),
        end,
    )


def _rtp_payload(rtp: bytes) -> bytes:
    """
    Strip the RTP header.

    The header is always the fixed twelve bytes. The device reuses the padding,
    extension and CSRC-count bits of the first byte for flags of its own — they
    differ between key frames and the rest — so honouring them as RFC 3550
    describes would cut into the payload.
    """
    if rtp[0] & _RTP_VERSION_MASK != _RTP_VERSION:
        raise TuyaIpcP2pProtocolError("Failed to parse a media message: not an RTP packet")
    return rtp[_RTP_HEADER_LENGTH:]


def parse_video_parameters(extension: bytes) -> VideoParameters | None:
    """Read the picture size and frame rate out of a key frame's extension."""
    if len(extension) < _VIDEO_EXTENSION_LENGTH:
        return None
    if int.from_bytes(extension[0:2], "little") != VIDEO_EXTENSION_TYPE:
        return None
    return VideoParameters(
        width=int.from_bytes(extension[2:4], "little"),
        height=int.from_bytes(extension[4:6], "little"),
        fps=int.from_bytes(extension[6:8], "little"),
    )


def parse_audio_sample_rate(extension: bytes) -> int | None:
    """Read the sample rate out of an audio packet's extension."""
    if len(extension) < _AUDIO_EXTENSION_LENGTH:
        return None
    if int.from_bytes(extension[0:2], "little") != AUDIO_EXTENSION_TYPE:
        return None
    index = int.from_bytes(extension[2:4], "little")
    if index >= len(_AUDIO_SAMPLE_RATES):
        return None
    return _AUDIO_SAMPLE_RATES[index]
