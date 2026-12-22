# Author: Rajib Dash
"""Packet-level sequences and flow-level statistics, from header metadata only.

IP addresses are deliberately left out: a model could memorise them, and they
are personal data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.flow import ACK, FIN, PSH, RST, SYN, TCP, Flow
from ..data.synthetic import BENIGN_CLASSES, CLASSES

SEQ_LEN = 32
PACKET_CHANNELS = ("size", "log_iat", "direction", "syn", "ack", "psh", "fin_rst", "present")
FLOW_FEATURES = (
    "n_packets", "duration", "bytes_total", "bytes_out_share", "packets_out_share",
    "size_mean", "size_std", "size_min", "size_max", "size_out_mean", "size_in_mean",
    "log_iat_mean", "log_iat_std", "log_iat_min", "log_iat_max", "iat_cv",
    "cadence_regularity", "log_packet_rate", "log_byte_rate", "syn_share", "psh_share",
    "is_tcp", "port_web", "port_iiot", "port_admin",
)
WEB_PORTS = {80, 443, 8443}
IIOT_PORTS = {1883, 8883, 5683, 5684, 502, 4840}   # MQTT, CoAP, Modbus, OPC UA
ADMIN_PORTS = {22, 23, 445, 3389, 8080}


def _log_iat(gaps: np.ndarray) -> np.ndarray:
    """Map gaps from 1 us .. 100 s to roughly 0 .. 1."""
    return (np.log10(np.clip(gaps, 1e-6, 1e2)) + 6) / 8


def _arrays(flow: Flow):
    ts = np.array([p.ts for p in flow.packets])
    size = np.array([p.size for p in flow.packets], float)
    out = np.array([p.outbound for p in flow.packets])
    flags = np.array([p.flags for p in flow.packets])
    return ts, size, out, flags


def packet_sequence(flow: Flow) -> np.ndarray:
    """(SEQ_LEN, channels) array: one row per packet, zero-padded."""
    ts, size, out, flags = (a[:SEQ_LEN] for a in _arrays(flow))
    n = len(ts)
    seq = np.zeros((SEQ_LEN, len(PACKET_CHANNELS)), np.float32)
    seq[:n, 0] = np.minimum(size / 1500, 1.5)
    seq[1:n, 1] = _log_iat(np.diff(ts))
    seq[:n, 2] = np.where(out, 1, -1)
    for ch, bit in ((3, SYN), (4, ACK), (5, PSH), (6, FIN | RST)):
        seq[:n, ch] = (flags & bit) > 0
    seq[:n, 7] = 1
    return seq


def flow_features(flow: Flow) -> np.ndarray:
    """Aggregate statistics in the order of ``FLOW_FEATURES``."""
    ts, size, out, flags = _arrays(flow)
    n = len(ts)
    gaps = np.maximum(np.diff(ts), 0) if n > 1 else np.zeros(1)
    log_gaps = _log_iat(gaps)
    duration = max(float(ts[-1] - ts[0]), 1e-6)
    cv = min(float(gaps.std() / (gaps.mean() + 1e-9)), 10.0)
    total = size.sum()
    port = flow.key.dport
    return np.array([
        n, duration, total, size[out].sum() / total, out.mean(),
        size.mean(), size.std(), size.min(), size.max(),
        size[out].mean() if out.any() else 0, size[~out].mean() if (~out).any() else 0,
        log_gaps.mean(), log_gaps.std(), log_gaps.min(), log_gaps.max(), cv,
        1 / (1 + cv),                       # near 1 = machine-like, steady cadence
        np.log10(n / duration), np.log10(total / duration),
        ((flags & SYN) > 0).mean(), ((flags & PSH) > 0).mean(),
        flow.key.proto == TCP, port in WEB_PORTS, port in IIOT_PORTS, port in ADMIN_PORTS,
    ], dtype=np.float32)


@dataclass
class Dataset:
    """Model inputs. ``y`` is the class index, ``malicious`` the binary truth."""

    seq: np.ndarray
    stats: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    @property
    def malicious(self) -> np.ndarray:
        return self.y >= len(BENIGN_CLASSES)

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(self.seq[idx], self.stats[idx], self.y[idx])


def build_dataset(flows: list[Flow]) -> Dataset:
    """Unlabelled flows get class index -1."""
    index = {c: i for i, c in enumerate(CLASSES)}
    return Dataset(
        np.stack([packet_sequence(f) for f in flows]),
        np.stack([flow_features(f) for f in flows]),
        np.array([index[f.label] if f.label else -1 for f in flows]),
    )
