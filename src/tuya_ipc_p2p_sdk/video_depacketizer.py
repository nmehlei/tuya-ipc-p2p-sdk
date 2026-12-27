"""Turns RTP-framed video records into whole H.264 or H.265 access units."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .exceptions import TuyaIpcP2pProtocolError
from .media import MAX_FRAME_SIZE
from .models import VideoFrame, VideoParameters
from .rtp_media import parse_video_parameters, read_media_message

if TYPE_CHECKING:
    from .models import MediaMessage

CODEC_H264 = "h264"
CODEC_H265 = "h265"

_START_CODE = b"\x00\x00\x00\x01"

_H265_HEADER_LENGTH = 2
_H265_VPS = 32
_H265_SPS = 33
_H265_PPS = 34
_H265_PARAMETER_SETS = frozenset({_H265_VPS, _H265_SPS, _H265_PPS})
_H265_AGGREGATION = 48
_H265_FRAGMENT = 49
_H265_FIRST_KEY_SLICE = 16
_H265_LAST_KEY_SLICE = 23
_H265_FIRST_NON_SLICE = 32

_H264_SLICE = 1
_H264_KEY_SLICE = 5
_H264_SPS = 7
_H264_PPS = 8
_H264_PARAMETER_SETS = frozenset({_H264_SPS, _H264_PPS})
_H264_AGGREGATION = 24
_H264_FRAGMENT = 28
_H264_TYPE_MASK = 0x1F

_FRAGMENT_START = 0x80
_FRAGMENT_END = 0x40
_AGGREGATED_LENGTH_FIELD = 2


def _h265_type(nal: bytes) -> int:
    """Return the NAL unit type of an H.265 NAL unit or payload header."""
    return (nal[0] >> 1) & 0x3F


def _detect_codec(payload: bytes) -> str | None:
    """
    Recognise the codec from a payload that starts a stream.

    A stream opens with its parameter sets, and the two codecs cannot be told
    apart on an arbitrary slice, so everything before the first parameter set
    is skipped rather than guessed at.
    """
    if len(payload) < _H265_HEADER_LENGTH:
        return None
    if _h265_type(payload) in _H265_PARAMETER_SETS and payload[1] == 1 and not payload[0] & 0x81:
        return CODEC_H265
    if payload[0] & 0x80:
        return None
    if payload[0] & _H264_TYPE_MASK in {_H264_SPS, _H264_AGGREGATION}:
        return CODEC_H264
    return None


class VideoDepacketizer:
    """
    Reassembles the access units of one video conversation.

    Feed it every decrypted record in order. It joins the records into
    messages, the messages' RTP payloads into NAL units (RFC 6184 for H.264,
    RFC 7798 for H.265) and the NAL units into access units, and hands back
    each access unit as it completes. Nothing is returned before the first key
    frame, and a key frame is always preceded by its parameter sets, so every
    frame it returns is decodable by a decoder that joined at a key frame.
    """

    def __init__(self) -> None:
        """Start with no stream recognised."""
        self._buffer = bytearray()
        self._codec: str | None = None
        self._parameter_sets: dict[int, bytes] = {}
        self._parameters = VideoParameters(0, 0, 0)
        self._fragment: bytearray | None = None
        self._nals: list[bytes] = []
        self._unit_timestamp: int | None = None
        self._unit_timestamp_ms = 0
        self._unit_has_slice = False
        self._unit_is_key = False
        self._synchronised = False

    @property
    def codec(self) -> str | None:
        """The codec of the stream, once its first parameter set has arrived."""
        return self._codec

    def push(self, record: bytes) -> list[VideoFrame]:
        """Feed one decrypted record and return the frames it completed."""
        frames: list[VideoFrame] = []
        self._buffer += record
        while self._buffer:
            try:
                message, consumed = read_media_message(self._buffer)
            except TuyaIpcP2pProtocolError:
                # Messages start on record boundaries, so dropping what is
                # buffered resynchronises on the next record that opens one.
                self._buffer.clear()
                self._fragment = None
                break
            if message is None:
                break
            del self._buffer[:consumed]
            frames.extend(self._push_message(message))
        return frames

    def _push_message(self, message: MediaMessage) -> list[VideoFrame]:
        """Feed one message and return the access units it completed."""
        payload = message.payload
        if self._codec is None:
            self._codec = _detect_codec(payload)
            if self._codec is None:
                return []
        if len(payload) < self._header_length():
            return []
        parameters = parse_video_parameters(message.extension)
        if parameters is not None:
            self._parameters = parameters

        completed: list[VideoFrame] = []
        if self._unit_timestamp is not None and message.rtp_timestamp != self._unit_timestamp:
            # The marker that should have closed the unit before was lost.
            completed.extend(self._flush())
        if self._unit_timestamp is None:
            self._unit_timestamp = message.rtp_timestamp
            self._unit_timestamp_ms = message.timestamp_ms
        for nal in self._nal_units(payload):
            self._add_nal(nal)
        if message.marker and self._unit_has_slice:
            completed.extend(self._flush())
        return completed

    def _header_length(self) -> int:
        """Return the length of the codec's NAL unit header."""
        return _H265_HEADER_LENGTH if self._codec == CODEC_H265 else 1

    def _nal_units(self, payload: bytes) -> list[bytes]:
        """Return the NAL units one RTP payload completes."""
        if self._codec == CODEC_H265:
            return self._h265_nal_units(payload)
        return self._h264_nal_units(payload)

    def _h265_nal_units(self, payload: bytes) -> list[bytes]:
        """Unpack one RFC 7798 payload."""
        kind = _h265_type(payload)
        if kind == _H265_AGGREGATION:
            return _split_aggregation(payload[_H265_HEADER_LENGTH:])
        if kind != _H265_FRAGMENT:
            return [payload]
        if len(payload) <= _H265_HEADER_LENGTH:
            return []
        fragment_header = payload[2]
        header = bytes([(payload[0] & 0x81) | ((fragment_header & 0x3F) << 1), payload[1]])
        return self._push_fragment(fragment_header, header, payload[3:])

    def _h264_nal_units(self, payload: bytes) -> list[bytes]:
        """Unpack one RFC 6184 payload."""
        kind = payload[0] & _H264_TYPE_MASK
        if kind == _H264_AGGREGATION:
            return _split_aggregation(payload[1:])
        if kind != _H264_FRAGMENT:
            return [payload]
        if len(payload) <= 1:
            return []
        fragment_header = payload[1]
        header = bytes([(payload[0] & 0xE0) | (fragment_header & _H264_TYPE_MASK)])
        return self._push_fragment(fragment_header, header, payload[2:])

    def _push_fragment(self, fragment_header: int, header: bytes, data: bytes) -> list[bytes]:
        """Collect one fragment and return the NAL unit once its last one arrives."""
        if fragment_header & _FRAGMENT_START:
            self._fragment = bytearray(header)
        if self._fragment is None:
            return []
        self._fragment += data
        if len(self._fragment) > MAX_FRAME_SIZE:
            self._fragment = None
            return []
        if not fragment_header & _FRAGMENT_END:
            return []
        nal = bytes(self._fragment)
        self._fragment = None
        return [nal]

    def _add_nal(self, nal: bytes) -> None:
        """Add one NAL unit to the access unit in progress."""
        if self._codec == CODEC_H265:
            kind = _h265_type(nal)
            is_parameter_set = kind in _H265_PARAMETER_SETS
            is_slice = kind < _H265_FIRST_NON_SLICE
            is_key = _H265_FIRST_KEY_SLICE <= kind <= _H265_LAST_KEY_SLICE
        else:
            kind = nal[0] & _H264_TYPE_MASK
            is_parameter_set = kind in _H264_PARAMETER_SETS
            is_slice = _H264_SLICE <= kind <= _H264_KEY_SLICE
            is_key = kind == _H264_KEY_SLICE
        if is_parameter_set:
            self._parameter_sets[kind] = nal
            return
        self._nals.append(nal)
        self._unit_has_slice = self._unit_has_slice or is_slice
        self._unit_is_key = self._unit_is_key or is_key

    def _flush(self) -> list[VideoFrame]:
        """Close the access unit in progress and return it, if it is decodable."""
        nals = self._nals
        has_slice = self._unit_has_slice
        keyframe = self._unit_is_key
        timestamp_ms = self._unit_timestamp_ms
        self._nals = []
        self._unit_timestamp = None
        self._unit_has_slice = False
        self._unit_is_key = False
        codec = self._codec
        if codec is None or not has_slice:
            # Parameter sets travel ahead of the slice they describe, sometimes
            # with a timestamp of their own; whatever else was collected rides
            # along with the next unit that has a picture in it.
            self._nals = nals
            return []
        if keyframe:
            self._synchronised = True
            nals = [self._parameter_sets[kind] for kind in sorted(self._parameter_sets)] + nals
        if not self._synchronised:
            return []
        return [
            VideoFrame(
                codec=codec,
                data=b"".join(_START_CODE + nal for nal in nals),
                keyframe=keyframe,
                timestamp_ms=timestamp_ms,
                width=self._parameters.width,
                height=self._parameters.height,
                fps=self._parameters.fps,
            )
        ]


def _split_aggregation(data: bytes) -> list[bytes]:
    """Split an aggregation packet into the NAL units it carries."""
    nals: list[bytes] = []
    cursor = 0
    while cursor + _AGGREGATED_LENGTH_FIELD <= len(data):
        length = int.from_bytes(data[cursor : cursor + _AGGREGATED_LENGTH_FIELD], "big")
        cursor += _AGGREGATED_LENGTH_FIELD
        if length == 0 or cursor + length > len(data):
            break
        nals.append(data[cursor : cursor + length])
        cursor += length
    return nals
