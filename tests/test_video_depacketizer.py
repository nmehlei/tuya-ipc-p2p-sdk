import pytest

from test_rtp_media import CAPTURE_MS, media_message, video_extension
from tuya_ipc_p2p_sdk.video_depacketizer import CODEC_H264, CODEC_H265, VideoDepacketizer

START = b"\x00\x00\x00\x01"

H265_VPS = b"\x40\x01vps"
H265_SPS = b"\x42\x01sps"
H265_PPS = b"\x44\x01pps"
H265_KEY_SLICE = b"\x26\x01" + bytes(range(200))
H265_SLICE = b"\x02\x01slice"

H264_SPS = b"\x67sps"
H264_PPS = b"\x68pps"
H264_KEY_SLICE = b"\x65" + bytes(range(200))
H264_SLICE = b"\x41slice"

EXTENSION = video_extension(1920, 1080, 25)


def h265_fragments(nal: bytes, size: int) -> list[bytes]:
    kind = (nal[0] >> 1) & 0x3F
    body = nal[2:]
    chunks = [body[index : index + size] for index in range(0, len(body), size)]
    return [
        bytes(
            [
                (nal[0] & 0x81) | (49 << 1),
                nal[1],
                kind | (0x80 if index == 0 else 0) | (0x40 if index == len(chunks) - 1 else 0),
            ]
        )
        + chunk
        for index, chunk in enumerate(chunks)
    ]


def h264_fragments(nal: bytes, size: int) -> list[bytes]:
    kind = nal[0] & 0x1F
    body = nal[1:]
    chunks = [body[index : index + size] for index in range(0, len(body), size)]
    return [
        bytes(
            [
                (nal[0] & 0xE0) | 28,
                kind | (0x80 if index == 0 else 0) | (0x40 if index == len(chunks) - 1 else 0),
            ]
        )
        + chunk
        for index, chunk in enumerate(chunks)
    ]


def aggregation(header: bytes, *nals: bytes) -> bytes:
    return header + b"".join(len(nal).to_bytes(2, "big") + nal for nal in nals)


def h265_key_frame(timestamp: int = 0, capture_ms: int = CAPTURE_MS) -> list[bytes]:
    """The messages of one key frame, the way the camera sends them."""
    fragments = h265_fragments(H265_KEY_SLICE, 80)
    return [
        *(
            media_message(nal, marker=True, timestamp=timestamp, capture_ms=capture_ms)
            for nal in (H265_VPS, H265_SPS, H265_PPS)
        ),
        *(
            media_message(
                fragment,
                marker=index == len(fragments) - 1,
                timestamp=timestamp,
                capture_ms=capture_ms,
                extension=EXTENSION,
            )
            for index, fragment in enumerate(fragments)
        ),
    ]


def h265_frame(timestamp: int, capture_ms: int = CAPTURE_MS) -> bytes:
    return media_message(
        H265_SLICE, marker=True, timestamp=timestamp, capture_ms=capture_ms, flags=0xB8
    )


def push_all(depacketizer: VideoDepacketizer, messages: list[bytes]) -> list:
    return [frame for message in messages for frame in depacketizer.push(message)]


def test_an_h265_key_frame_is_reassembled_with_its_parameter_sets():
    depacketizer = VideoDepacketizer()
    frames = push_all(depacketizer, h265_key_frame(capture_ms=CAPTURE_MS + 40))
    assert depacketizer.codec == CODEC_H265
    assert len(frames) == 1
    frame = frames[0]
    assert frame.codec == CODEC_H265
    assert frame.keyframe is True
    assert frame.data == b"".join(
        START + nal for nal in (H265_VPS, H265_SPS, H265_PPS, H265_KEY_SLICE)
    )
    assert (frame.width, frame.height, frame.fps) == (1920, 1080, 25)
    assert frame.timestamp_ms == CAPTURE_MS + 40


def test_the_frames_after_a_key_frame_follow_it():
    depacketizer = VideoDepacketizer()
    frames = push_all(
        depacketizer,
        [*h265_key_frame(), h265_frame(3600, CAPTURE_MS + 40), h265_frame(7200, CAPTURE_MS + 80)],
    )
    assert [frame.keyframe for frame in frames] == [True, False, False]
    assert frames[1].data == START + H265_SLICE
    assert frames[2].timestamp_ms == CAPTURE_MS + 80
    assert (frames[2].width, frames[2].height) == (1920, 1080)


def test_every_key_frame_carries_the_parameter_sets():
    depacketizer = VideoDepacketizer()
    frames = push_all(depacketizer, [*h265_key_frame(), *h265_key_frame(3600)])
    assert [frame.keyframe for frame in frames] == [True, True]
    assert frames[0].data == frames[1].data


def test_messages_are_reassembled_across_record_boundaries():
    stream = b"".join([*h265_key_frame(), h265_frame(3600)])
    depacketizer = VideoDepacketizer()
    frames = [
        frame
        for index in range(0, len(stream), 37)
        for frame in depacketizer.push(stream[index : index + 37])
    ]
    assert [frame.keyframe for frame in frames] == [True, False]


def test_nothing_is_returned_before_the_first_key_frame():
    depacketizer = VideoDepacketizer()
    assert push_all(depacketizer, [h265_frame(0)]) == []
    assert depacketizer.codec is None
    parameter_sets = h265_key_frame()[:3]
    assert push_all(depacketizer, [*parameter_sets, h265_frame(3600), h265_frame(7200)]) == []
    frames = push_all(depacketizer, [*h265_key_frame(10800), h265_frame(14400)])
    assert [frame.keyframe for frame in frames] == [True, False]


def test_a_change_of_timestamp_closes_a_frame_whose_marker_was_lost():
    depacketizer = VideoDepacketizer()
    push_all(depacketizer, h265_key_frame())
    assert depacketizer.push(media_message(H265_SLICE, timestamp=3600)) == []
    frames = depacketizer.push(h265_frame(7200, CAPTURE_MS + 80))
    assert [frame.timestamp_ms for frame in frames] == [CAPTURE_MS, CAPTURE_MS + 80]


def test_an_h265_aggregation_packet_is_split():
    depacketizer = VideoDepacketizer()
    messages = [
        media_message(H265_VPS, marker=True),
        media_message(aggregation(b"\x60\x01", H265_SPS, H265_PPS), marker=True),
        media_message(H265_KEY_SLICE, marker=True, extension=EXTENSION),
    ]
    frames = push_all(depacketizer, messages)
    assert frames[0].data == b"".join(
        START + nal for nal in (H265_VPS, H265_SPS, H265_PPS, H265_KEY_SLICE)
    )


def test_an_h264_stream_is_reassembled():
    depacketizer = VideoDepacketizer()
    fragments = h264_fragments(H264_KEY_SLICE, 80)
    messages = [
        media_message(aggregation(b"\x78", H264_SPS, H264_PPS), marker=True),
        *(
            media_message(fragment, marker=index == len(fragments) - 1, extension=EXTENSION)
            for index, fragment in enumerate(fragments)
        ),
        media_message(H264_SLICE, marker=True, timestamp=3600),
    ]
    frames = push_all(depacketizer, messages)
    assert depacketizer.codec == CODEC_H264
    assert [frame.codec for frame in frames] == [CODEC_H264, CODEC_H264]
    assert frames[0].keyframe is True
    assert frames[0].data == b"".join(START + nal for nal in (H264_SPS, H264_PPS, H264_KEY_SLICE))
    assert frames[1].keyframe is False
    assert frames[1].data == START + H264_SLICE


def test_an_h264_stream_that_opens_with_a_bare_parameter_set_is_recognised():
    depacketizer = VideoDepacketizer()
    frames = push_all(
        depacketizer,
        [
            media_message(H264_SPS, marker=True),
            media_message(H264_PPS, marker=True),
            media_message(H264_KEY_SLICE, marker=True),
        ],
    )
    assert frames[0].data == b"".join(START + nal for nal in (H264_SPS, H264_PPS, H264_KEY_SLICE))


@pytest.mark.parametrize("payload", [b"", b"\x40", b"\xc0\x01", b"\x41slice"])
def test_a_payload_that_does_not_open_a_stream_is_skipped(payload):
    depacketizer = VideoDepacketizer()
    assert depacketizer.push(media_message(payload, marker=True)) == []
    assert depacketizer.codec is None


def test_bytes_that_are_not_a_message_are_dropped_and_the_stream_resumes():
    depacketizer = VideoDepacketizer()
    push_all(depacketizer, h265_key_frame())
    assert depacketizer.push(b"\xff" * 64) == []
    frames = push_all(depacketizer, [h265_frame(3600)])
    assert [frame.data for frame in frames] == [START + H265_SLICE]


def test_a_fragment_whose_start_was_lost_is_dropped():
    depacketizer = VideoDepacketizer()
    push_all(depacketizer, h265_key_frame()[:3])
    fragments = h265_fragments(H265_KEY_SLICE, 80)
    tail = [
        media_message(fragment, marker=index == len(fragments) - 2)
        for index, fragment in enumerate(fragments[1:])
    ]
    assert push_all(depacketizer, tail) == []


def test_a_fragmented_unit_that_outgrows_the_frame_limit_is_dropped(monkeypatch):
    monkeypatch.setattr("tuya_ipc_p2p_sdk.video_depacketizer.MAX_FRAME_SIZE", 100)
    depacketizer = VideoDepacketizer()
    assert push_all(depacketizer, h265_key_frame()) == []


@pytest.mark.parametrize("payload", [b"\x62\x01", b"\x60\x01\x00\x00", b"\x60\x01\x00\x09short"])
def test_truncated_h265_payloads_complete_nothing(payload):
    depacketizer = VideoDepacketizer()
    push_all(depacketizer, h265_key_frame()[:3])
    assert depacketizer.push(media_message(payload, marker=True)) == []


def test_a_truncated_h264_fragment_completes_nothing():
    depacketizer = VideoDepacketizer()
    depacketizer.push(media_message(H264_SPS, marker=True))
    assert depacketizer.push(media_message(b"\x7c", marker=True)) == []
    assert depacketizer.push(media_message(b"", marker=True)) == []
