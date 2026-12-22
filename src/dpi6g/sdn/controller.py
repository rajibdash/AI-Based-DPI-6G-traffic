# Author: Rajib Dash
"""Turns verdicts into OpenFlow rules through the ONOS REST API.

Dry-run is the default: rules are recorded in ``sent`` and nothing leaves the
machine. Every rule expires by itself, so a false positive heals.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import urllib.request
from urllib.parse import quote

from ..data.flow import TCP, FlowKey


def build_flow_rule(key: FlowKey, action: str, device: str, timeout: int = 60,
                    meter_id: int = 1, priority: int = 40_000) -> dict:
    """ONOS flow rule for one 5-tuple. ``rate_limit`` needs an existing meter."""
    if action == "drop":
        treatment: dict = {}              # no instructions = drop
    elif action == "rate_limit":
        treatment = {"instructions": [{"type": "METER", "meterId": str(meter_id)},
                                      {"type": "OUTPUT", "port": "NORMAL"}]}
    else:
        raise ValueError(f"no rule needed for action {action!r}")
    v6 = ipaddress.ip_address(key.src).version == 6
    ip, bits, eth = ("IPV6", 128, "0x86dd") if v6 else ("IPV4", 32, "0x800")
    l4 = "TCP" if key.proto == TCP else "UDP"
    return {
        "priority": priority, "timeout": timeout, "isPermanent": False, "deviceId": device,
        "treatment": treatment,
        "selector": {"criteria": [
            {"type": "ETH_TYPE", "ethType": eth},
            {"type": "IP_PROTO", "protocol": key.proto},
            {"type": f"{ip}_SRC", "ip": f"{key.src}/{bits}"},
            {"type": f"{ip}_DST", "ip": f"{key.dst}/{bits}"},
            {"type": f"{l4}_SRC", f"{l4.lower()}Port": key.sport},
            {"type": f"{l4}_DST", f"{l4.lower()}Port": key.dport},
        ]},
    }


class OnosController:
    """``protected`` networks (DNS, core functions...) are never blocked."""

    def __init__(self, url: str | None = None, device: str = "of:0000000000000001",
                 protected: tuple[str, ...] = (), meter_id: int = 1, timeout: int = 60):
        self.url = url.rstrip("/") if url else None
        self.device, self.meter_id, self.timeout = device, meter_id, timeout
        self.protected = [ipaddress.ip_network(n) for n in protected]
        self.sent: list[dict] = []

    def enforce(self, key: FlowKey, action: str) -> dict | None:
        """Install a rule. Returns it, or None if nothing had to be done."""
        if action == "allow" or any(ipaddress.ip_address(ip) in net
                                    for ip in (key.src, key.dst) for net in self.protected):
            return None
        rule = build_flow_rule(key, action, self.device, self.timeout, self.meter_id)
        if self.url:
            self._post(rule)
        self.sent.append(rule)
        return rule

    def _post(self, rule: dict) -> None:
        user, password = os.environ.get("ONOS_USER"), os.environ.get("ONOS_PASSWORD")
        if not user or not password:
            raise RuntimeError("Set ONOS_USER and ONOS_PASSWORD to push rules")
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        request = urllib.request.Request(
            f"{self.url}/onos/v1/flows/{quote(self.device, safe='')}?appId=org.dpi6g",
            data=json.dumps(rule).encode(), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Basic {token}"})
        with urllib.request.urlopen(request, timeout=5):
            pass
