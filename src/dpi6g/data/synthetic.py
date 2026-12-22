# Author: Rajib Dash
"""Synthetic labelled traffic.

THIS IS NOT REAL 6G TRAFFIC. Each class is a hand-written statistical profile
(packet sizes, timing, direction, ports, flags). It exists so that the whole
pipeline runs without a testbed or a licensed dataset. Scores measured on it
say how the models compare on these profiles, not how they do in a network.

``hard_fraction`` of flows borrow timing and sizes from a class on the other
side of the benign/malicious line, so the task is not trivially separable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .flow import ACK, FIN, PSH, SYN, TCP, UDP, Flow, FlowKey, Packet

BENIGN_CLASSES = ("web", "video", "voip", "iiot_telemetry")
ATTACK_CLASSES = ("ddos", "port_scan", "c2_beacon", "exfiltration",
                  "ai_agent", "iiot_anomaly")
CLASSES = BENIGN_CLASSES + ATTACK_CLASSES


@dataclass(frozen=True)
class Profile:
    n_packets: tuple[int, int]
    size_out: tuple[float, float]   # mean, std (bytes)
    size_in: tuple[float, float]
    iat: float                      # median inter-arrival time (s)
    jitter: float                   # log-normal sigma of the inter-arrival time
    p_out: float                    # share of packets sent by the initiator
    ports: tuple[int, ...]
    proto: int
    burst: float = 0.0              # chance that a gap collapses to a burst


PROFILES: dict[str, Profile] = {
    "web":            Profile((8, 32), (260, 160), (1050, 420), .030, 1.3, .42, (443, 80), TCP, .35),
    "video":          Profile((24, 32), (110, 50), (1320, 150), .008, .8, .18, (443,), UDP, .50),
    "voip":           Profile((24, 32), (190, 30), (190, 30), .020, .25, .50, (5061, 3478), UDP),
    # Cellular IIoT device: small reports on a steady cadence.
    "iiot_telemetry": Profile((10, 32), (140, 25), (75, 12), 1.00, .12, .62, (8883, 5684), TCP),
    "ddos":           Profile((16, 32), (90, 45), (60, 10), .0008, .6, .94, (443, 80, 53), UDP, .30),
    "port_scan":      Profile((1, 4), (60, 6), (56, 5), .010, .9, .70, (22, 23, 445, 3389, 8080), TCP),
    # Regular check-ins that look like telemetry, over the HTTPS port.
    "c2_beacon":      Profile((8, 32), (230, 45), (170, 45), 2.50, .20, .52, (443, 8443), TCP),
    "exfiltration":   Profile((20, 32), (1240, 210), (80, 25), .015, .7, .80, (443, 53), TCP, .30),
    # Unauthorised AI agent: machine-paced request / long reply over an API.
    "ai_agent":       Profile((12, 32), (760, 260), (620, 330), .240, .45, .50, (443,), TCP, .12),
    # Compromised IIoT device: right ports, broken cadence and sizes.
    "iiot_anomaly":   Profile((10, 32), (210, 95), (90, 35), .420, 1.1, .70, (8883, 5684), TCP, .15),
}


def _make_flow(rng: np.random.Generator, label: str, hard: bool, start: float) -> Flow:
    own = PROFILES[label]
    shape = own
    if hard:
        other = ATTACK_CLASSES if label in BENIGN_CLASSES else BENIGN_CLASSES
        shape = PROFILES[str(rng.choice(other))]
    mix = rng.uniform(0.35, 0.85) if hard else 0.0   # how far it drifts to the other side

    def blend(a: float, b: float) -> float:
        return (1 - mix) * a + mix * b

    n = int(rng.integers(own.n_packets[0], own.n_packets[1] + 1))
    out = rng.random(n) < blend(own.p_out, shape.p_out)
    out[0] = True
    mean = np.where(out, blend(own.size_out[0], shape.size_out[0]), blend(own.size_in[0], shape.size_in[0]))
    std = np.where(out, blend(own.size_out[1], shape.size_out[1]), blend(own.size_in[1], shape.size_in[1]))
    # Per-flow scale factors: no two devices or paths behave identically.
    sizes = np.clip(rng.normal(mean, std) * rng.lognormal(0, .12), 40, 1500).astype(int)
    median = np.exp(blend(np.log(own.iat), np.log(shape.iat))) * rng.lognormal(0, .45)
    gaps = median * rng.lognormal(0, blend(own.jitter, shape.jitter), n)
    gaps[rng.random(n) < blend(own.burst, shape.burst)] *= 0.02
    gaps[0] = 0.0
    times = start + np.cumsum(gaps)

    ports = shape.ports if hard and rng.random() < .5 else own.ports
    flags = np.zeros(n, int)
    if own.proto == TCP:
        flags[:] = ACK
        flags[rng.random(n) < .4] |= PSH
        flags[0] = SYN
        if n > 1:
            flags[1] = SYN | ACK
            out[1] = False
        if n > 4 and rng.random() < .5:
            flags[-1] |= FIN
    host = rng.integers(1, 255, 4)
    key = FlowKey(f"10.{host[0]}.{host[1]}.{host[2]}", f"203.0.113.{host[3]}",
                  int(rng.integers(1024, 65535)), int(rng.choice(ports)), own.proto)
    packets = [Packet(float(t), int(s), bool(o), int(f))
               for t, s, o, f in zip(times, sizes, out, flags)]
    return Flow(key, packets, label)


def generate_flows(n_flows: int, seed: int = 0, hard_fraction: float = 0.12,
                   benign_share: float = 0.6) -> list[Flow]:
    """Generate ``n_flows`` labelled flows, ``benign_share`` of them benign."""
    rng = np.random.default_rng(seed)
    probs = np.r_[np.full(len(BENIGN_CLASSES), benign_share / len(BENIGN_CLASSES)),
                  np.full(len(ATTACK_CLASSES), (1 - benign_share) / len(ATTACK_CLASSES))]
    labels = rng.choice(CLASSES, size=n_flows, p=probs)
    return [_make_flow(rng, str(label), rng.random() < hard_fraction, i * 1e-3)
            for i, label in enumerate(labels)]
