"""
A multi-conversation KCP media session over one relay connection.

The relay is the path every session has. A device that reaches the client
directly sends the same segments over that path too, tagged the same way, and
then expects its acknowledgements there: left unanswered it retransmits, its
send window fills, and the relay copy slows to a trickle. So a segment that
arrives on the direct path is routed like any other, and whatever the
conversation answers goes back the way the segment came.
"""

from __future__ import annotations

import asyncio
import secrets
from typing import TYPE_CHECKING

from ..const import LOGGER
from ..crypto import aes_cbc_encrypt_raw, pad_pkcs7
from ..exceptions import TuyaIpcP2pSessionError
from .kcp_conversation import KcpConversation
from .kcp_segment import CMD_PUSH, build_segment, parse_segment
from .relay_connection import RelayConnection
from .relay_framing import MEDIA_TAG_LENGTH, media_tag

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..models import RelayToken
    from ..signaling import HandshakeSigner

# Conversation 0 is the bidirectional control channel, 1 is video and 2 audio
# (device to client), and 0x010000f3 is the client's signaling tunnel.
CONTROL_CONVERSATION = 0
VIDEO_CONVERSATION = 1
AUDIO_CONVERSATION = 2
SIGNALING_CONVERSATION = 0x010000F3

_TUNNEL_WINDOW = 64

# The maximum plaintext bytes per signaling record. It must stay a multiple of
# the AES block size: the message is padded once, as a whole, and only then
# split — padding each chunk instead injects pad bytes mid-message and the
# device discards it.
_TUNNEL_CHUNK = 1312


class RelaySession:
    """
    Routes the conversations a relay connection multiplexes.

    Every conversation the device opens has to be serviced. Leaving one unread
    stalls the device's sender for the whole session, which stops the video as
    well — so conversations nobody listens to still get their acknowledgements.
    """

    def __init__(
        self,
        token: RelayToken,
        signer: HandshakeSigner,
        device_id: str,
        uid: str,
        media_key: bytes,
    ) -> None:
        """Describe the relay rendezvous this session runs over."""
        self._connection = RelayConnection(token, signer, device_id, uid, media_key)
        self._media_key = media_key
        self._conversations: dict[int, KcpConversation] = {}
        self._handlers: dict[int, Callable[[bytes], None]] = {}
        self._direct_reply: Callable[[bytes], None] | None = None
        self._direct_segments = 0
        self._signaling_sequence = 0
        self._closed = False
        self._video_ready: asyncio.Future[KcpConversation] = (
            asyncio.get_event_loop().create_future()
        )
        self._close_handler: Callable[[Exception | None], None] | None = None
        self.control = self._conversation(CONTROL_CONVERSATION)

    async def async_connect(self) -> None:
        """Dial and authenticate the relay, then start routing its segments."""
        self._connection.set_segment_handler(self._route)
        self._connection.set_close_handler(self._on_connection_closed)
        await self._connection.async_connect()

    def set_close_handler(self, handler: Callable[[Exception | None], None] | None) -> None:
        """Install the callback that fires when the underlying connection ends."""
        self._close_handler = handler

    def _conversation(self, conversation_id: int) -> KcpConversation:
        """Return the conversation with that id, creating it on first sight."""
        existing = self._conversations.get(conversation_id)
        if existing is not None:
            return existing
        created = KcpConversation(conversation_id, self._transmit)
        created.set_message_handler(self._handlers.get(conversation_id))
        self._conversations[conversation_id] = created
        return created

    def set_message_handler(self, conversation_id: int, handler: Callable[[bytes], None]) -> None:
        """
        Install a conversation's message handler before the device opens it.

        The first messages of the video conversation are the stream's parameter
        sets, and they arrive with the segment that opens it — a handler
        installed once the conversation is known to exist has already missed
        them.
        """
        self._handlers[conversation_id] = handler
        existing = self._conversations.get(conversation_id)
        if existing is not None:
            existing.set_message_handler(handler)

    @property
    def direct_segment_count(self) -> int:
        """How many segments have arrived on the direct path."""
        return self._direct_segments

    def _transmit(self, segment: bytes) -> None:
        """Send one segment back on the path the segment being handled came in on."""
        reply = self._direct_reply
        if reply is None:
            self._connection.write_segment(segment)
        else:
            reply(segment + media_tag(self._media_key, segment))

    def input_direct(self, datagram: bytes, reply: Callable[[bytes], None]) -> None:
        """
        Route one datagram the device sent straight to the client.

        A datagram is a KCP segment followed by the tag a relay media frame
        carries. One whose tag does not verify is dropped: the socket is open
        to the network, the tag is what ties a datagram to this session.
        """
        if self._closed or len(datagram) <= MEDIA_TAG_LENGTH:
            return
        segment = datagram[:-MEDIA_TAG_LENGTH]
        if datagram[-MEDIA_TAG_LENGTH:] != media_tag(self._media_key, segment):
            return
        if not self._direct_segments:
            LOGGER.debug("The device is sending on the direct path")
        self._direct_segments += 1
        self._direct_reply = reply
        try:
            self._route(segment)
        finally:
            self._direct_reply = None

    def _route(self, raw: bytes) -> None:
        """Hand one inbound segment to the conversation it belongs to."""
        segment = parse_segment(raw)
        if segment is None:
            return
        known = segment.conversation in self._conversations
        conversation = self._conversation(segment.conversation)
        if not known and segment.conversation == VIDEO_CONVERSATION:
            if not self._video_ready.done():
                self._video_ready.set_result(conversation)
            LOGGER.debug("The device opened the video conversation")
        conversation.input(segment)

    async def async_wait_for_video(self, timeout_seconds: float) -> KcpConversation:
        """Wait until the device opens the video conversation."""
        try:
            async with asyncio.timeout(timeout_seconds):
                return await asyncio.shield(self._video_ready)
        except TimeoutError as exception:
            raise TuyaIpcP2pSessionError(
                "Failed to start the video: the device opened no video conversation"
            ) from exception

    def send_tunnel_frame(self, media_key: bytes, frame_json: bytes) -> None:
        """
        Write one signaling frame to the tunnel conversation.

        The frame is ``00 01 <len16> <json>`` — an odd-length body gets a NUL
        to reach a two-byte boundary — PKCS#7-padded as a whole, then split
        into AES-CBC records, one KCP message per record.
        """
        parts = [b"\x00\x01" + len(frame_json).to_bytes(2, "big"), frame_json]
        if len(frame_json) % 2:
            parts.append(b"\x00")
        padded = pad_pkcs7(b"".join(parts))
        for offset in range(0, len(padded), _TUNNEL_CHUNK):
            iv = secrets.token_bytes(16)
            chunk = padded[offset : offset + _TUNNEL_CHUNK]
            self._send_tunnel_segment(iv + aes_cbc_encrypt_raw(media_key, iv, chunk))

    def _send_tunnel_segment(self, record: bytes) -> None:
        """
        Write one record as a hand-built KCP push, sent exactly once.

        The device never acknowledges this conversation, so it must not be a
        real KCP one: a retransmitting sender would replay the offer for the
        whole call, and replaying the offer makes the device stop streaming.
        """
        self._connection.write_segment(
            build_segment(
                SIGNALING_CONVERSATION,
                CMD_PUSH,
                0,
                _TUNNEL_WINDOW,
                0,
                self._signaling_sequence,
                0,
                record,
            )
        )
        self._signaling_sequence += 1

    def _on_connection_closed(self, error: Exception | None) -> None:
        """Close every conversation and tell the session the transport is gone."""
        if self._closed:
            return
        self._closed = True
        for conversation in self._conversations.values():
            conversation.close()
        if not self._video_ready.done():
            self._video_ready.cancel()
        handler = self._close_handler
        self._close_handler = None
        if handler is not None:
            handler(error)

    async def async_close(self) -> None:
        """Close every conversation and drop the relay connection."""
        self._closed = True
        for conversation in self._conversations.values():
            await conversation.async_close()
        if not self._video_ready.done():
            self._video_ready.cancel()
        self._close_handler = None
        await self._connection.async_close()
