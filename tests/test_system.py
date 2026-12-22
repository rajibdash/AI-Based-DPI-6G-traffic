# Author: Rajib Dash
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dpi6g.cli import main
from dpi6g.data import FlowKey, generate_flows
from dpi6g.data.flow import TCP, UDP
from dpi6g.engine import InspectionEngine
from dpi6g.sdn import OnosController, VnfAutoscaler, build_flow_rule

KEY = FlowKey("10.0.0.1", "203.0.113.9", 1234, 443, TCP)


def test_drop_rule_matches_only_this_flow_and_expires():
    rule = build_flow_rule(KEY, "drop", "of:1")
    criteria = {c["type"]: c for c in rule["selector"]["criteria"]}
    assert criteria["IPV4_SRC"]["ip"] == "10.0.0.1/32" and criteria["TCP_DST"]["tcpPort"] == 443
    assert rule["treatment"] == {} and not rule["isPermanent"] and rule["timeout"] > 0


def test_ipv6_udp_rule():
    rule = build_flow_rule(FlowKey("fd00::1", "fd00::2", 1, 2, UDP), "rate_limit", "of:1", meter_id=7)
    criteria = {c["type"]: c for c in rule["selector"]["criteria"]}
    assert criteria["IPV6_SRC"]["ip"] == "fd00::1/128" and criteria["UDP_SRC"]["udpPort"] == 1
    assert rule["treatment"]["instructions"][0] == {"type": "METER", "meterId": "7"}


def test_allow_and_protected_hosts_get_no_rule():
    controller = OnosController(protected=("203.0.113.0/24",))
    assert controller.enforce(KEY, "drop") is None
    assert OnosController().enforce(KEY, "allow") is None


@pytest.fixture
def onos():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers["Authorization"], json.loads(body)))
            self.send_response(201)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()


def test_rules_are_posted_to_onos(onos, monkeypatch):
    url, requests = onos
    monkeypatch.setenv("ONOS_USER", "u")
    monkeypatch.setenv("ONOS_PASSWORD", "p")
    rule = OnosController(url, "of:1").enforce(KEY, "drop")
    path, auth, body = requests[0]
    assert path == "/onos/v1/flows/of%3A1?appId=org.dpi6g"
    assert auth == "Basic dTpw" and body == rule


def test_push_without_credentials_is_refused(monkeypatch):
    monkeypatch.delenv("ONOS_USER", raising=False)
    with pytest.raises(RuntimeError, match="ONOS_USER"):
        OnosController("http://127.0.0.1:1").enforce(KEY, "drop")


def test_autoscaler_scales_up_at_once_and_down_slowly():
    vnf = VnfAutoscaler(capacity=100, target_utilisation=.5, max_replicas=8, cooldown=2)
    assert vnf.update(200) == 4
    assert vnf.update(10_000) == 8
    assert [vnf.update(10), vnf.update(10)] == [8, 1]


def test_engine_actions_follow_the_thresholds(dnn):
    controller = OnosController()
    flows = generate_flows(300, seed=5)
    engine = InspectionEngine(dnn, threshold=.5, drop_at=.9, controller=controller)
    verdicts = list(engine.run(flows, batch=128))
    assert len(verdicts) == 300
    for v in verdicts:
        assert v.action == ("allow" if v.score <= .5 else "drop" if v.score >= .9 else "rate_limit")
    assert {v.action for v in verdicts} >= {"allow", "drop"}
    assert len(controller.sent) == sum(v.action != "allow" for v in verdicts)


def test_cli_train_then_inspect(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("data: {n_flows: 600}\ntrain: {epochs: 2, batch_size: 64}")
    model = str(tmp_path / "m.pt")
    main(["train", "--model", "dnn", "--config", str(config), "--out", model])
    capsys.readouterr()
    main(["inspect", "--demo", "50", "--model", model, "--all"])
    out = capsys.readouterr()
    assert len([json.loads(line) for line in out.out.splitlines()]) == 50
    assert "dry run" in out.err


def test_cli_benchmark_then_plot(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("data: {n_flows: 900}\ntrain: {epochs: 1}\nfederated: {clients: 2, rounds: 2}")
    results = tmp_path / "r.json"
    main(["benchmark", "--config", str(config), "--out", str(results)])
    assert len(json.loads(results.read_text())["models"]) == 10
    main(["plot", "--results", str(results), "--out", str(tmp_path / "figures")])
    images = list((tmp_path / "figures").rglob("*.png"))
    assert len(images) == 10 and all(p.stat().st_size > 10_000 for p in images)
