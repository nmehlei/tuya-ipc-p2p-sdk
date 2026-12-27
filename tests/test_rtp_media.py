import pytest

from tuya_ipc_p2p_sdk.exceptions import TuyaIpcP2pProtocolError
from tuya_ipc_p2p_sdk.models import VideoParameters
from tuya_ipc_p2p_sdk.rtp_media import (
    parse_audio_sample_rate,
    parse_video_parameters,
    read_media_message,
)

CAPTURE_MS = 1_700_000_000_000


def rtp_packet(
    payload: bytes, *, marker: bool = False, timestamp: int = 0, flags: int = 0x80
) -> bytes:
    return (
        bytes([flags, 95 | (0x80 if marker else 0)])
        + bytes(2)
        + timestamp.to_bytes(4, "big")
        + bytes(4)
        + payload
    )


def video_extension(width: int, height: int, fps: int) -> bytes:
    return b"".join(value.to_bytes(2, "little") for value in (1, width, height, fps))


def media_message(
    payload: bytes,
    *,
    marker: bool = False,
    timestamp: int = 0,
    capture_ms: int = CAPTURE_MS,
    extension: bytes = b"",
    flags: int = 0x80,
) -> bytes:
    rtp = rtp_packet(payload, marker=marker, timestamp=timestamp, flags=flags)
    return (
        (3).to_bytes(2, "little")
        + (1).to_bytes(2, "little")
        + bytes(4)
        + capture_ms.to_bytes(8, "little")
        + len(extension).to_bytes(4, "little")
        + bytes(4)
        + extension
        + len(rtp).to_bytes(4, "little")
        + rtp
    )


def test_reads_a_message_and_reports_its_length():
    extension = video_extension(1920, 1080, 25)
    raw = media_message(b"payload", marker=True, timestamp=90000, extension=extension)
    message, consumed = read_media_message(raw + b"next")
    assert consumed == len(raw)
    assert message is not None
    assert message.payload == b"payload"
    assert message.marker is True
    assert message.rtp_timestamp == 90000
    assert message.timestamp_ms == CAPTURE_MS
    assert message.extension == extension


def test_the_device_flags_in_the_first_rtp_byte_do_not_cut_into_the_payload():
    message, _ = read_media_message(media_message(b"payload", flags=0xB8))
    assert message is not None
    assert message.payload == b"payload"


def test_a_message_that_is_not_whole_yet_is_left_in_the_buffer():
    raw = media_message(b"payload", extension=video_extension(640, 480, 15))
    for length in range(len(raw)):
        assert read_media_message(raw[:length]) == (None, 0)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda raw: raw[:2] + b"\x02\x00" + raw[4:],
        lambda raw: raw[:4] + b"\x01" + raw[5:],
        lambda raw: raw[:16] + (65).to_bytes(4, "little") + raw[20:],
        lambda raw: raw[:20] + b"\x01" + raw[21:],
        lambda raw: raw[:24] + (11).to_bytes(4, "little") + raw[28:],
        lambda raw: raw[:24] + (65536).to_bytes(4, "little") + raw[28:],
        lambda raw: raw[:28] + b"\x40" + raw[29:],
    ],
)
def test_bytes_that_cannot_be_a_message_are_rejected(corrupt):
    with pytest.raises(TuyaIpcP2pProtocolError):
        read_media_message(corrupt(media_message(b"payload")))


def test_reads_the_stream_parameters_of_a_key_frame():
    assert parse_video_parameters(video_extension(1920, 1080, 25)) == VideoParameters(
        1920, 1080, 25
    )


@pytest.mark.parametrize("extension", [b"", b"\x01\x00\x80\x07", bytes(8), b"\x02" + bytes(7)])
def test_an_extension_of_another_kind_announces_nothing(extension):
    assert parse_video_parameters(extension) is None


def audio_extension(rate_index: int = 3) -> bytes:
    return b"".join(value.to_bytes(2, "little") for value in (2, rate_index, 0, 1))


def audio_message(
    payload: bytes,
    *,
    payload_type: int = 8,
    capture_ms: int = CAPTURE_MS,
    extension: bytes | None = None,
) -> bytes:
    extension = audio_extension() if extension is None else extension
    rtp = bytes([0x80, payload_type]) + bytes(10) + payload
    return (
        (5).to_bytes(2, "little")
        + (1).to_bytes(2, "little")
        + bytes(4)
        + capture_ms.to_bytes(8, "little")
        + len(extension).to_bytes(4, "little")
        + bytes(4)
        + extension
        + len(rtp).to_bytes(4, "little")
        + rtp
    )


def test_a_message_reports_its_rtp_payload_type():
    message, _ = read_media_message(audio_message(b"samples"))
    assert message is not None
    assert message.payload_type == 8
    assert message.payload == b"samples"


@pytest.mark.parametrize(("index", "rate"), [(0, 8000), (3, 16000), (8, 48000)])
def test_an_audio_extension_names_the_sample_rate(index, rate):
    assert parse_audio_sample_rate(audio_extension(index)) == rate


def test_an_extension_that_is_not_audio_names_no_sample_rate():
    assert parse_audio_sample_rate(b"") is None
    assert parse_audio_sample_rate(video_extension(1920, 1080, 25)) is None
    assert parse_audio_sample_rate(audio_extension(9)) is None
