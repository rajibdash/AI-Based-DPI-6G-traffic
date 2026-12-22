# Author: Rajib Dash
"""Command line: dpi6g train | benchmark | plot | inspect."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _train(a) -> None:
    from .config import load_config
    from .evaluation.benchmark import make_splits
    from .evaluation.metrics import binary_metrics, calibrate_threshold
    from .training import malicious_score, save_model, train_network
    cfg = load_config(a.config)
    train, val, test, _ = make_splits(cfg, cfg.seed)
    model = train_network(a.model, train, cfg.train, cfg.seed)
    threshold = calibrate_threshold(malicious_score(model, val)[~val.malicious], cfg.train.target_fpr)
    save_model(a.out, a.model, model, threshold)
    m = binary_metrics(test.malicious, malicious_score(model, test) > threshold)
    print(f"{a.model} on synthetic test flows: " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
    print(f"saved {a.out}")


def _benchmark(a) -> None:
    from .config import load_config
    from .evaluation.benchmark import run_benchmark
    result = run_benchmark(load_config(a.config), a.seeds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'model':<15}{'accuracy':>9}{'FPR':>8}{'FNR':>8}{'AUC':>8}{'ms':>8}{'flows/s':>10}")
    for name, m in result["models"].items():
        print(f"{name:<15}{m['accuracy']:>9.3f}{m['fpr']:>8.3f}{m['fnr']:>8.3f}{m['auc']:>8.3f}"
              f"{m['latency_ms_p50']:>8.2f}{m['flows_per_s']:>10,.0f}")
    print(f"saved {a.out}")


def _plot(a) -> None:
    from .viz import plot_measured, plot_paper
    paths = plot_paper(Path(a.out) / "reported")
    if Path(a.results).exists():
        paths += plot_measured(json.loads(Path(a.results).read_text()), Path(a.out) / "measured")
    else:
        print(f"{a.results} not found, so only the paper's charts were drawn", file=sys.stderr)
    print("\n".join(map(str, paths)))


def _inspect(a) -> None:
    from .data import generate_flows
    from .engine import InspectionEngine
    from .sdn import OnosController
    from .training import load_model
    if a.pcap:
        from .data.pcap import read_pcap
        flows = read_pcap(a.pcap)
    else:
        flows = generate_flows(a.demo, seed=a.seed)
    model, threshold = load_model(a.model)
    controller = OnosController(a.onos_url, a.device, tuple(a.protect))
    engine = InspectionEngine(model, threshold, controller=controller)
    seen = alerts = 0
    for v in engine.run(flows):
        seen += 1
        alerts += v.action != "allow"
        if a.all or v.action != "allow":
            print(json.dumps(v.to_dict()))
    where = "installed in ONOS" if a.onos_url else "built (dry run, nothing sent)"
    print(f"{seen} flows, {alerts} alerts, {len(controller.sent)} rules {where}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dpi6g", description=__doc__)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("train", help="train one classifier and save it")
    s.add_argument("--model", default="transformer", choices=["dnn", "cnn", "lstm", "cnn_lstm", "transformer"])
    s.add_argument("--config", default=None)
    s.add_argument("--out", default="artifacts/model.pt")
    s.set_defaults(run=_train)

    s = sub.add_parser("benchmark", help="train and compare every model")
    s.add_argument("--config", default=None)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--out", default="results/benchmark.json")
    s.set_defaults(run=_benchmark)

    s = sub.add_parser("plot", help="draw the paper's charts and the measured ones")
    s.add_argument("--results", default="results/benchmark.json")
    s.add_argument("--out", default="docs/figures")
    s.set_defaults(run=_plot)

    s = sub.add_parser("inspect", help="classify flows and print alerts as JSON lines")
    source = s.add_mutually_exclusive_group(required=True)
    source.add_argument("--pcap", help="capture file")
    source.add_argument("--demo", type=int, metavar="N", help="N synthetic flows")
    s.add_argument("--model", default="artifacts/model.pt")
    s.add_argument("--seed", type=int, default=99)
    s.add_argument("--all", action="store_true", help="print allowed flows too")
    s.add_argument("--onos-url", help="install rules in this ONOS controller; without it, dry run")
    s.add_argument("--device", default="of:0000000000000001")
    s.add_argument("--protect", action="append", default=[], metavar="CIDR", help="network never to block")
    s.set_defaults(run=_inspect)

    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
