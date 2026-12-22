# Author: Rajib Dash
"""Packet and flow records, and the table that groups packets into flows.

Only header metadata is kept. Payload bytes are never stored, so the same code
works on TLS 1.3 / QUIC traffic without decryption.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import NamedTuple

TCP, UDP = 6, 17
FIN, SYN, RST, PSH, ACK = 0x01, 0x02, 0x04, 0x08, 0x10


class FlowKey(NamedTuple):
    src: str
    dst: str
    sport: int
    dport: int
    proto: int

    def reversed(self) -> "FlowKey":
        return FlowKey(self.dst, self.src, self.dport, self.sport, self.proto)


@dataclass(slots=True)
class Packet:
    ts: float            # seconds
    size: int            # bytes on the wire
    outbound: bool       # True = same direction as the flow's first packet
    flags: int = 0       # TCP flags, 0 for UDP


@dataclass(slots=True)
class Flow:
    key: FlowKey
    packets: list[Packet] = field(default_factory=list)
    label: str | None = None


class FlowTable:
    """Groups packets into bidirectional flows.

    ``add`` returns a flow once it is ready to classify: after ``max_packets``
    packets or on FIN/RST. Idle flows are collected with ``expire``. The table
    is bounded, so a flood of new flows evicts the oldest instead of exhausting
    memory; evicted flows are returned by the next ``expire`` call.
    """

    def __init__(self, max_packets: int = 32, idle_timeout: float = 15.0,
                 max_flows: int = 100_000):
        self.max_packets = max_packets
        self.idle_timeout = idle_timeout
        self.max_flows = max_flows
        self._flows: OrderedDict[FlowKey, Flow] = OrderedDict()
        self._evicted: list[Flow] = []

    def __len__(self) -> int:
        return len(self._flows)

    def add(self, key: FlowKey, ts: float, size: int, flags: int = 0) -> Flow | None:
        outbound = True
        flow = self._flows.get(key)
        if flow is None:
            flow = self._flows.get(key.reversed())
            outbound = flow is None
        if flow is None:
            if len(self._flows) >= self.max_flows:
                self._evicted.append(self._flows.popitem(last=False)[1])
            flow = self._flows[key] = Flow(key)
        flow.packets.append(Packet(ts, size, outbound, flags))
        self._flows.move_to_end(flow.key)
        if len(flow.packets) >= self.max_packets or flags & (FIN | RST):
            return self._flows.pop(flow.key)
        return None

    def expire(self, now: float) -> list[Flow]:
        done, self._evicted = self._evicted, []
        while self._flows:
            key, flow = next(iter(self._flows.items()))
            if now - flow.packets[-1].ts < self.idle_timeout:
                break
            done.append(self._flows.pop(key))
        return done

    def flush(self) -> list[Flow]:
        return self.expire(float("inf"))
