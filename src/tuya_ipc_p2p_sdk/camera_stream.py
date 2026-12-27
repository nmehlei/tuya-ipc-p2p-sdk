"""Keeps one camera streaming, and fans its frames out to whoever is watching."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING

from .const import LOGGER
from .exceptions import TuyaIpcP2pDeviceBusyError
from .models import VideoFrame
from .motion_detector import DEFAULT_SENSITIVITY, MotionDetector
from .stream_session import StreamSession

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from .client import TuyaIpcP2pClient
    from .models import AudioFrame

DEFAULT_RETRY_MIN_SECONDS = 3.0
DEFAULT_RETRY_MAX_SECONDS = 60.0
DEFAULT_SESSION_COOLDOWN_SECONDS = 5.0

# A busy reply on its own is ordinary. This many in a row, with nothing
# streaming in between, is the device having stopped answering offers
# altogether — a state it enters after a dozen back-to-back attempts and stays
# in until it is power cycled, for the vendor app as much as for this client.
DEFAULT_BUSY_REFUSAL_LIMIT = 10
# Once it is in that state, offering every minute is what keeps it there.
DEFAULT_REFUSED_RETRY_SECONDS = 900.0

# A session that has streamed goes quiet between frames, and this hardware's
# cadence is a couple of frames a second, so a minute of silence is a stall
# rather than a slow scene.
DEFAULT_STALL_TIMEOUT_SECONDS = 60.0

_STALL_CHECK_INTERVAL_SECONDS = 5.0
_SUBSCRIBER_QUEUE_SIZE = 2

# A video consumer has to start on a key frame and cannot skip a frame without
# corrupting the picture until the next one, so it gets everything since the
# last key frame and a queue deep enough to ride out a slow moment. One that
# still falls behind is restarted at the next key frame instead.
_VIDEO_SUBSCRIBER_QUEUE_SIZE = 512
_VIDEO_BACKLOG_FRAMES = 1024
_VIDEO_BACKLOG_BYTES = 16 << 20


class CameraStream:
    """
    One camera's supervised session, plus the frames it produces.

    Every attempt fetches a fresh config — the session, its media key and the
    relay token are minted per fetch, and a camera does not answer an offer
    built from a stale one — runs one session, and restarts after a backoff.
    Cameras serve one client at a time, so while this is running the vendor app
    cannot connect, and vice versa.

    A camera sends either JPEG images, read through ``async_frames`` and
    ``last_frame``, or an H.264/H.265 stream, read through
    ``async_video_frames`` and ``last_keyframe``. Motion is estimated from the
    JPEG images only. A camera with a microphone sends its audio beside the
    video, and ``async_media_frames`` yields the two together.
    """

    def __init__(  # noqa: PLR0913, PLR0917 -- one knob per timing the device imposes
        self,
        client: TuyaIpcP2pClient,
        device_id: str,
        local_key: str,
        motion_sensitivity: float = DEFAULT_SENSITIVITY,
        stall_timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS,
        retry_min_seconds: float = DEFAULT_RETRY_MIN_SECONDS,
        retry_max_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
        session_cooldown_seconds: float = DEFAULT_SESSION_COOLDOWN_SECONDS,
        busy_refusal_limit: int = DEFAULT_BUSY_REFUSAL_LIMIT,
        refused_retry_seconds: float = DEFAULT_REFUSED_RETRY_SECONDS,
    ) -> None:
        """Describe the camera to stream and how patiently to retry it."""
        self._client = client
        self._device_id = device_id
        self._local_key = local_key
        self._stall_timeout = stall_timeout_seconds
        self._retry_min = retry_min_seconds
        self._retry_max = retry_max_seconds
        self._session_cooldown = session_cooldown_seconds
        self._busy_refusal_limit = busy_refusal_limit
        self._refused_retry_seconds = refused_retry_seconds
        self._busy_refusals = 0
        self._last_failure_type: type[BaseException] | None = None
        self._motion = MotionDetector(self._on_motion, motion_sensitivity)
        self._subscribers: set[asyncio.Queue[bytes]] = set()
        self._video_subscribers: set[asyncio.Queue[VideoFrame | AudioFrame | None]] = set()
        self._video_lagging: set[asyncio.Queue[VideoFrame | AudioFrame | None]] = set()
        self._audio_subscribers: set[asyncio.Queue[VideoFrame | AudioFrame | None]] = set()
        self._last_audio_frame: AudioFrame | None = None
        self._video_backlog: list[VideoFrame] = []
        self._video_backlog_bytes = 0
        self._last_keyframe: VideoFrame | None = None
        self._state_listeners: list[Callable[[], None]] = []
        self._last_frame: bytes | None = None
        self._last_frame_at = 0.0
        self._session: StreamSession | None = None
        self._supervisor_task: asyncio.Task[None] | None = None
        self._stall_task: asyncio.Task[None] | None = None
        self._first_frame = asyncio.Event()
        self._stop_requested = asyncio.Event()
        self._retry_requested = asyncio.Event()

    @property
    def device_id(self) -> str:
        """The device this stream belongs to."""
        return self._device_id

    @property
    def running(self) -> bool:
        """Whether the supervisor is up, which is not the same as streaming."""
        return self._supervisor_task is not None

    @property
    def streaming(self) -> bool:
        """Whether a frame arrived recently enough to call the stream live."""
        return (
            self._last_frame_at > 0 and time.monotonic() - self._last_frame_at < self._stall_timeout
        )

    @property
    def needs_power_cycle(self) -> bool:
        """
        Whether the device has stopped answering and only a power cycle helps.

        Nothing this client does brings it back: it answers every offer with
        its busy reply, the vendor app cannot load the picture either, and the
        state survives for as long as the hardware stays powered.
        """
        return self._busy_refusals >= self._busy_refusal_limit

    @property
    def motion_detected(self) -> bool:
        """Whether the frames currently look like something is moving."""
        return self._motion.detected

    @property
    def last_frame(self) -> bytes | None:
        """The most recent JPEG this camera produced, if any."""
        return self._last_frame

    @property
    def last_keyframe(self) -> VideoFrame | None:
        """
        The most recent key frame of a camera that sends H.264 or H.265.

        It decodes on its own, which makes it what a still image is cut from.
        It stays ``None`` for a camera that sends JPEG images.
        """
        return self._last_keyframe

    @property
    def video_codec(self) -> str | None:
        """The codec of the video stream, or ``None`` while there is none."""
        keyframe = self._last_keyframe
        return keyframe.codec if keyframe is not None else None

    @property
    def audio_codec(self) -> str | None:
        """The codec of the audio the session is sending, or ``None`` while there is none."""
        frame = self._last_audio_frame
        return frame.codec if frame is not None else None

    @property
    def audio_sample_rate(self) -> int | None:
        """The sample rate of that audio, or ``None`` while there is none."""
        frame = self._last_audio_frame
        return frame.sample_rate if frame is not None else None

    @property
    def viewer_count(self) -> int:
        """How many consumers are currently reading the frame streams."""
        return len(self._subscribers) + len(self._video_subscribers)

    @property
    def local_key(self) -> str:
        """The local key the sessions are built with."""
        return self._local_key

    @local_key.setter
    def local_key(self, value: str) -> None:
        """Adopt a rotated local key; it takes effect on the next session."""
        self._local_key = value

    def add_state_listener(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Register a callback for streaming and motion changes, and return its remover."""
        self._state_listeners.append(listener)

        def remove() -> None:
            with contextlib.suppress(ValueError):
                self._state_listeners.remove(listener)

        return remove

    def set_motion_sensitivity(self, sensitivity: float) -> None:
        """Rebuild the detector around a new sensitivity."""
        self._motion.reset()
        self._motion = MotionDetector(self._on_motion, sensitivity)

    async def async_start(self) -> None:
        """Start supervising the camera; the first session comes up in the background."""
        if self._supervisor_task is not None:
            return
        self._stop_requested.clear()
        self._retry_requested.clear()
        self._supervisor_task = asyncio.create_task(self._async_supervise())
        self._stall_task = asyncio.create_task(self._async_watch_for_stalls())

    async def async_retry_now(self) -> None:
        """
        Retry promptly after an external signal says the camera is reachable.

        Account polling can see a power-cycled camera return while the stream
        supervisor is in its deliberately long busy-device cooldown. Waking
        that delay avoids making a recovered camera wait up to fifteen minutes.
        """
        was_stuck = self.needs_power_cycle
        self._busy_refusals = 0
        self._last_failure_type = None
        if was_stuck:
            self._notify_state()
        if self._supervisor_task is None:
            await self.async_start()
            return
        self._retry_requested.set()

    async def async_stop(self) -> None:
        """Stop supervising and release the camera."""
        if self._supervisor_task is None:
            return
        self._stop_requested.set()
        for task in (self._supervisor_task, self._stall_task):
            if task is not None:
                task.cancel()
        for task in (self._supervisor_task, self._stall_task):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._supervisor_task = None
        self._stall_task = None
        session = self._session
        self._session = None
        if session is not None:
            await session.async_close()
        self._first_frame.clear()
        self._last_frame_at = 0.0
        self._motion.reset()
        self._reset_video()
        self._notify_state()

    async def async_wait_for_frame(self, timeout_seconds: float) -> bytes | None:
        """
        Wait for the first frame of a cold session, and return it if it arrives.

        A camera that sends video instead of JPEG images ends the wait as well;
        the return value is then ``None`` and ``last_keyframe`` holds the frame.
        """
        if self._last_frame is not None:
            return self._last_frame
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(timeout_seconds):
                await self._first_frame.wait()
        return self._last_frame

    async def async_video_frames(self) -> AsyncIterator[VideoFrame]:
        """
        Yield the camera's video stream, starting at the most recent key frame.

        The frames since that key frame come first, so a decoder can start at
        once instead of waiting for the next one. The iterator ends when the
        session does — a new session is a new stream, with parameter sets of
        its own — and the consumer subscribes again for the next one.
        """
        async for frame in self._async_subscribe(audio=False):
            if isinstance(frame, VideoFrame):
                yield frame

    async def async_media_frames(self) -> AsyncIterator[VideoFrame | AudioFrame]:
        """
        Yield the camera's video and audio together, in the order they arrive.

        The video behaves as it does in ``async_video_frames``. Audio joins it
        from the moment the consumer subscribes: none is replayed with the
        frames since the last key frame, and a consumer that falls behind
        loses audio first, since a gap in it is heard for a moment while a
        missing video frame corrupts the picture until the next key frame.
        """
        async for frame in self._async_subscribe(audio=True):
            yield frame

    async def _async_subscribe(self, *, audio: bool) -> AsyncIterator[VideoFrame | AudioFrame]:
        """Yield one consumer's frames, from the backlog and then as they arrive."""
        queue: asyncio.Queue[VideoFrame | AudioFrame | None] = asyncio.Queue(
            maxsize=_VIDEO_SUBSCRIBER_QUEUE_SIZE
        )
        backlog = list(self._video_backlog)
        self._video_subscribers.add(queue)
        if audio:
            self._audio_subscribers.add(queue)
        if not backlog:
            # Nothing to start decoding from yet: skip ahead to the next key
            # frame rather than hand over frames that depend on a missed one.
            self._video_lagging.add(queue)
        try:
            for frame in backlog:
                yield frame
            while True:
                queued = await queue.get()
                if queued is None:
                    return
                yield queued
        finally:
            self._video_subscribers.discard(queue)
            self._video_lagging.discard(queue)
            self._audio_subscribers.discard(queue)

    async def async_frames(self) -> AsyncIterator[bytes]:
        """
        Yield every frame the camera produces, starting with the most recent one.

        The queue is deliberately shallow: a consumer that cannot keep up with
        the camera should skip ahead rather than fall further behind.
        """
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_SIZE)
        self._subscribers.add(queue)
        try:
            if self._last_frame is not None:
                yield self._last_frame
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)

    async def _async_supervise(self) -> None:
        """Run one session after another, backing off between failures."""
        backoff = self._retry_min
        while not self._stop_requested.is_set():
            started_at = time.monotonic()
            streamed: bool = False
            try:
                streamed = await self._async_run_one_session()
            except asyncio.CancelledError:
                raise
            except Exception as exception:
                failure_type = type(exception)
                if failure_type is self._last_failure_type:
                    LOGGER.debug(
                        "Still unable to stream %s after %.0fs (%s)",
                        self._device_id,
                        time.monotonic() - started_at,
                        failure_type.__name__,
                    )
                else:
                    LOGGER.warning(
                        "Failed to stream %s after %.0fs (%s)",
                        self._device_id,
                        time.monotonic() - started_at,
                        failure_type.__name__,
                    )
                self._last_failure_type = failure_type
                if isinstance(exception, TuyaIpcP2pDeviceBusyError):
                    self._note_busy_refusal()
                else:
                    self._clear_busy_refusals()
            if streamed:
                if self._last_failure_type is not None:
                    LOGGER.info("Camera %s is streaming again", self._device_id)
                self._last_failure_type = None
                backoff = self._retry_min
                self._clear_busy_refusals()
            # The device needs a moment to release the session it just closed;
            # reconnecting too fast earns a busy reply on the next offer.
            wait = backoff + self._session_cooldown
            if self.needs_power_cycle:
                wait = self._refused_retry_seconds
            LOGGER.debug("Reconnecting %s in %.0fs", self._device_id, wait)
            await self._async_wait_before_retry(wait)
            backoff = min(backoff * 2, self._retry_max)

    def _note_busy_refusal(self) -> None:
        """Count one busy reply, and report a run of them as the state it is."""
        self._busy_refusals += 1
        if self._busy_refusals != self._busy_refusal_limit:
            return
        LOGGER.warning(
            "Camera %s has answered %s offers in a row as busy; it has stopped "
            "answering and needs to be power cycled",
            self._device_id,
            self._busy_refusals,
        )
        self._notify_state()

    def _clear_busy_refusals(self) -> None:
        """Forget the run of busy replies; the device is answering again."""
        was_stuck = self.needs_power_cycle
        self._busy_refusals = 0
        if was_stuck:
            self._notify_state()

    async def _async_wait_before_retry(self, seconds: float) -> None:
        """Back off, but wake promptly after an external recovery signal."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                await self._retry_requested.wait()
        self._retry_requested.clear()

    async def _async_run_one_session(self) -> bool:
        """Fetch a fresh config, run one session, and report whether it streamed."""
        config = await self._client.async_stream_config(self._device_id, self._local_key)
        identity = await self._client.async_mqtt_identity()
        uid = await self._client.async_uid()
        session = StreamSession(
            config, identity, uid, self._on_frame, self._on_video_frame, self._on_audio_frame
        )
        self._session = session
        try:
            await session.async_start()
            self._notify_state()
            reason = await session.async_wait_closed()
            LOGGER.debug(
                "Session for %s ended after %s frames: %s",
                self._device_id,
                session.frame_count,
                reason,
            )
            return session.frame_count > 0
        finally:
            self._session = None
            self._last_frame_at = 0.0
            self._first_frame.clear()
            self._motion.reset()
            self._reset_video()
            self._notify_state()
            await session.async_close()

    async def _async_watch_for_stalls(self) -> None:
        """
        Tear a stalled session down.

        A stalled stream keeps the relay connection alive, so nothing errors on
        its own: the frame cadence is the only thing that says the device
        stopped sending.
        """
        try:
            while not self._stop_requested.is_set():
                await asyncio.sleep(_STALL_CHECK_INTERVAL_SECONDS)
                self._motion.poll()
                session = self._session
                if session is None or self._last_frame_at == 0.0:
                    continue
                if time.monotonic() - self._last_frame_at < self._stall_timeout:
                    continue
                LOGGER.info(
                    "No frame from %s for %.0fs, restarting the session",
                    self._device_id,
                    self._stall_timeout,
                )
                await session.async_close()
        except asyncio.CancelledError:
            raise
        except Exception as exception:
            LOGGER.debug("Stall watcher for %s stopped: %s", self._device_id, exception)

    def _on_frame(self, frame: bytes) -> None:
        """Publish one frame to every consumer and feed the motion detector."""
        was_streaming = self.streaming
        self._last_frame = frame
        self._last_frame_at = time.monotonic()
        self._motion.sample(len(frame))
        for queue in self._subscribers:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(frame)
        if not self._first_frame.is_set():
            self._first_frame.set()
        if not was_streaming:
            self._notify_state()

    def _on_video_frame(self, frame: VideoFrame) -> None:
        """Publish one video frame to every consumer and keep the backlog current."""
        was_streaming = self.streaming
        self._last_frame_at = time.monotonic()
        self._remember_video_frame(frame)
        for queue in self._video_subscribers:
            if queue in self._video_lagging:
                if not frame.keyframe:
                    continue
                self._video_lagging.discard(queue)
            if queue.full():
                while not queue.empty():
                    queue.get_nowait()
                self._video_lagging.add(queue)
                continue
            queue.put_nowait(frame)
        if not self._first_frame.is_set():
            self._first_frame.set()
        if not was_streaming:
            self._notify_state()

    def _on_audio_frame(self, frame: AudioFrame) -> None:
        """Publish one run of audio samples to the consumers that asked for audio."""
        self._last_audio_frame = frame
        for queue in self._audio_subscribers:
            # A consumer waiting for a key frame has no picture to put the
            # sound to, and one whose queue is full is better off losing
            # audio than being restarted over it.
            if queue in self._video_lagging or queue.full():
                continue
            queue.put_nowait(frame)

    def _remember_video_frame(self, frame: VideoFrame) -> None:
        """Keep the frames since the last key frame for consumers that join later."""
        if frame.keyframe:
            self._last_keyframe = frame
            self._video_backlog = []
            self._video_backlog_bytes = 0
        elif not self._video_backlog:
            return
        self._video_backlog.append(frame)
        self._video_backlog_bytes += len(frame.data)
        if (
            len(self._video_backlog) > _VIDEO_BACKLOG_FRAMES
            or self._video_backlog_bytes > _VIDEO_BACKLOG_BYTES
        ):
            # Too long since a key frame to be worth replaying; a consumer
            # that joins now waits for the next one.
            self._video_backlog = []
            self._video_backlog_bytes = 0

    def _reset_video(self) -> None:
        """Forget the stream of a session that ended and release its consumers."""
        self._video_backlog = []
        self._video_backlog_bytes = 0
        self._last_keyframe = None
        self._last_audio_frame = None
        self._video_lagging.clear()
        for queue in self._video_subscribers:
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(None)

    def _on_motion(self, detected: bool) -> None:
        """Publish a motion change."""
        LOGGER.debug("Motion %s on %s", "detected" if detected else "cleared", self._device_id)
        self._notify_state()

    def _notify_state(self) -> None:
        """Tell every listener that something they display has changed."""
        for listener in list(self._state_listeners):
            try:
                listener()
            except Exception as exception:
                LOGGER.debug("A stream state listener failed: %s", exception)

    async def async_close(self) -> None:
        """Stop the stream and drop every subscriber."""
        await self.async_stop()
        self._subscribers.clear()
        self._video_subscribers.clear()
        self._audio_subscribers.clear()
        self._state_listeners.clear()
