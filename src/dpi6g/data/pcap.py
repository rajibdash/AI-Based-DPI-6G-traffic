# Author: Rajib Dash
"""Read flows from a pcap/pcapng capture (needs ``pip install dpi6g[pcap]``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .flow import TCP, UDP, Flow, FlowKey, FlowTable


def read_pcap(path: str | Path, table: FlowTable | None = None) -> Iterator[Flow]:
    """Yield flows as they complete. Payloads are measured, never kept."""
    try:
        from scapy.all import IP, IPv6, PcapReader
        from scapy.all import TCP as ScapyTCP, UDP as ScapyUDP
    except ImportError as exc:
        raise RuntimeError("Reading pcap files needs scapy: pip install 'dpi6g[pcap]'") from exc

    table = table or FlowTable()
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            ip = pkt.getlayer(IP) or pkt.getlayer(IPv6)
            l4 = pkt.getlayer(ScapyTCP) or pkt.getlayer(ScapyUDP)
            if ip is None or l4 is None:
                continue
            is_tcp = isinstance(l4, ScapyTCP)
            key = FlowKey(ip.src, ip.dst, l4.sport, l4.dport, TCP if is_tcp else UDP)
            ts = float(pkt.time)
            yield from table.expire(ts)
            # wirelen survives captures truncated with a snap length
            size = int(getattr(pkt, "wirelen", None) or len(pkt))
            done = table.add(key, ts, size, int(l4.flags) if is_tcp else 0)
            if done:
                yield done
    yield from table.flush()
