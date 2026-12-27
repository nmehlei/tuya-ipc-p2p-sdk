"""Turns RTP-framed audio records into runs of G.711 samples."""

from __future__ import annotations

from .exceptions import TuyaIpcP2pProtocolError
from .models import AudioFrame
from .rtp_media import parse_audio_sample_rate, read_media_message

CODEC_PCM_ALAW = "pcm_alaw"
CODEC_PCM_MULAW = "pcm_mulaw"

# G.711 is the one encoding with RTP payload types of its own (RFC 3551), and
# the only one these cameras have been seen to send.
_CODECS = {0: CODEC_PCM_MULAW, 8: CODEC_PCM_ALAW}

# What RFC 3551 fixes for G.711, used until a packet names another rate. The
# cameras do: they send wideband audio under the narrowband payload type.
_DEFAULT_SAMPLE_RATE = 8000
_CHANNELS = 1


class AudioDepacketizer:
    """
    Reads the packets of one audio conversation.

    Feed it every decrypted record in order. It joins the records into
    messages and hands back the samples of each one, stamped with the capture
    time the device gave it. G.711 has no frames to reassemble — a packet is a
    run of samples that stands on its own — so nothing is held back, and a
    packet in an encoding it does not know is dropped.
    """

    def __init__(self) -> None:
        """Start with nothing buffered."""
        self._buffer = bytearray()
        self._sample_rate = _DEFAULT_SAMPLE_RATE

    def push(self, record: bytes) -> list[AudioFrame]:
        """Feed one decrypted record and return the audio it completed."""
        frames: list[AudioFrame] = []
        self._buffer += record
        while self._buffer:
            try:
                message, consumed = read_media_message(self._buffer)
            except TuyaIpcP2pProtocolError:
                # Messages start on record boundaries, so dropping what is
                # buffered resynchronises on the next record that opens one.
                self._buffer.clear()
                break
            if message is None:
                break
            del self._buffer[:consumed]
            sample_rate = parse_audio_sample_rate(message.extension)
            if sample_rate is not None:
                self._sample_rate = sample_rate
            codec = _CODECS.get(message.payload_type)
            if codec is None or not message.payload:
                continue
            frames.append(
                AudioFrame(
                    codec=codec,
                    data=message.payload,
                    timestamp_ms=message.timestamp_ms,
                    sample_rate=self._sample_rate,
                    channels=_CHANNELS,
                )
            )
        return frames
