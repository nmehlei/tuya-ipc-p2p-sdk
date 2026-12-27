"""One device on the account."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..json_types import JsonValue


@dataclass(frozen=True, slots=True)
class TuyaDevice:
    """
    A device as the account's device list describes it.

    ``local_key`` is the property the streaming path needs and the RTC config
    does not carry: it keys the signaling payloads and the channel-0
    credential.

    ``data_points`` is what the cloud last knew of the device's state, keyed
    by data point id — its settings, its sensors, its latest event — in the
    types the device's schema gives them. Reading it costs the device nothing:
    it comes with the list, without a session.
    """

    device_id: str
    name: str
    category: str
    local_key: str
    product_id: str | None = None
    online: bool = True
    firmware_version: str | None = None
    data_points: dict[str, JsonValue] = field(default_factory=dict)
