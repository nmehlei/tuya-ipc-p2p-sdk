from test_rtp_media import CAPTURE_MS, audio_extension, audio_message
from tuya_ipc_p2p_sdk.audio_depacketizer import (
    CODEC_PCM_ALAW,
    CODEC_PCM_MULAW,
    AudioDepacketizer,
)

SAMPLES = bytes(range(256))


def test_a_packet_becomes_one_frame_of_samples():
    frames = AudioDepacketizer().push(audio_message(SAMPLES))
    assert len(frames) == 1
    assert frames[0].codec == CODEC_PCM_ALAW
    assert frames[0].data == SAMPLES
    assert frames[0].timestamp_ms == CAPTURE_MS
    assert frames[0].sample_rate == 16000
    assert frames[0].channels == 1


def test_mu_law_is_told_apart_by_its_payload_type():
    frames = AudioDepacketizer().push(audio_message(SAMPLES, payload_type=0))
    assert frames[0].codec == CODEC_PCM_MULAW


def test_a_packet_without_an_extension_keeps_the_rate_last_named():
    depacketizer = AudioDepacketizer()
    assert depacketizer.push(audio_message(SAMPLES, extension=b""))[0].sample_rate == 8000
    depacketizer.push(audio_message(SAMPLES, extension=audio_extension(3)))
    assert depacketizer.push(audio_message(SAMPLES, extension=b""))[0].sample_rate == 16000


def test_messages_split_across_records_are_joined():
    depacketizer = AudioDepacketizer()
    stream = audio_message(SAMPLES) + audio_message(SAMPLES[::-1], capture_ms=CAPTURE_MS + 16)
    assert depacketizer.push(stream[:100]) == []
    frames = depacketizer.push(stream[100:])
    assert [frame.data for frame in frames] == [SAMPLES, SAMPLES[::-1]]
    assert frames[1].timestamp_ms == CAPTURE_MS + 16


def test_an_unknown_encoding_and_an_empty_packet_are_dropped():
    depacketizer = AudioDepacketizer()
    assert depacketizer.push(audio_message(SAMPLES, payload_type=97)) == []
    assert depacketizer.push(audio_message(b"")) == []


def test_garbage_is_dropped_and_the_next_record_resynchronises():
    depacketizer = AudioDepacketizer()
    assert depacketizer.push(b"\xff" * 64) == []
    assert len(depacketizer.push(audio_message(SAMPLES))) == 1
