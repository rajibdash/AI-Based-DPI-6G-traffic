# Author: Rajib Dash
"""Trains every model on the same split and measures all of them the same way."""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from ..config import Config
from ..data.synthetic import ATTACK_CLASSES, CLASSES, generate_flows
from ..explain import permutation_importance
from ..features.extraction import Dataset, build_dataset
from ..features.selection import select_features
from ..models import NETWORKS, AnomalyDetector, RandomForestIDS, RLPolicy, SignatureDPI
from ..models.networks import FlowClassifier
from ..training.federated import federated_train
from ..training.trainer import class_probabilities, malicious_score, train_network
from .metrics import binary_metrics, calibrate_threshold

Score = Callable[[Dataset], np.ndarray]


class NetworkScore:
    """A trained network as a scoring function."""

    def __init__(self, model: FlowClassifier):
        self.model = model

    def __call__(self, data: Dataset) -> np.ndarray:
        return malicious_score(self.model, data)


def make_splits(cfg: Config, seed: int) -> tuple[Dataset, Dataset, Dataset, float]:
    """60/20/20 train/validation/test, plus feature-extraction cost in ms per flow."""
    flows = generate_flows(cfg.data.n_flows, seed, cfg.data.hard_fraction)
    start = time.perf_counter()
    data = build_dataset(flows)
    extract_ms = (time.perf_counter() - start) * 1e3 / len(flows)
    order = np.random.default_rng(seed).permutation(len(data))
    a, b = int(.6 * len(data)), int(.8 * len(data))
    return data.subset(order[:a]), data.subset(order[a:b]), data.subset(order[b:]), extract_ms


def train_all(cfg: Config, train: Dataset, seed: int) -> dict[str, Score]:
    scores: dict[str, Score] = {
        "signature": SignatureDPI().score,
        "random_forest": RandomForestIDS(seed=seed).fit(train).score,
        "autoencoder": AnomalyDetector("autoencoder", seed=seed).fit(train).score,
        "gan": AnomalyDetector("gan", seed=seed).fit(train).score,
        "rl": RLPolicy(seed=seed).fit(train).score,
    }
    for name in NETWORKS:
        model = train_network(name, train, cfg.train, seed)
        scores[name] = NetworkScore(model)
    return scores


def threshold_for(name: str, score: Score, val: Dataset, cfg: Config) -> float:
    if name == "signature":
        return 0.5      # rules are yes/no, there is nothing to calibrate
    return calibrate_threshold(score(val)[~val.malicious], cfg.train.target_fpr)


def measure_speed(score: Score, data: Dataset, singles: int = 200) -> dict[str, float]:
    """Single-flow latency and batch-512 throughput, one CPU thread, model only."""
    one = [data.subset(np.array([i % len(data)])) for i in range(singles)]
    batch = data.subset(np.arange(512) % len(data))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        score(one[0]), score(batch)     # warm-up
        times = []
        for item in one:
            t = time.perf_counter()
            score(item)
            times.append((time.perf_counter() - t) * 1e3)
        rates = []
        for _ in range(5):
            t = time.perf_counter()
            score(batch)
            rates.append(512 / (time.perf_counter() - t))
    finally:
        torch.set_num_threads(threads)
    return {"latency_ms_p50": float(np.median(times)), "latency_ms_p95": float(np.quantile(times, .95)),
            "flows_per_s": float(np.median(rates))}


def _zero_day(cfg: Config, train: Dataset, val: Dataset, test: Dataset, seed: int,
              scores: dict[str, Score]) -> dict[str, float]:
    """Share of a held-out attack class that is caught by models that never saw it."""
    held = CLASSES.index(cfg.data.holdout_class)
    if cfg.data.holdout_class not in ATTACK_CLASSES:
        raise ValueError("holdout_class must be an attack class")
    seen = train.subset(np.flatnonzero(train.y != held))
    novel = test.subset(np.flatnonzero(test.y == held))
    net = train_network("transformer", seen, cfg.train, seed)
    detectors = {
        "signature": scores["signature"],
        "random_forest": RandomForestIDS(seed=seed).fit(seen).score,
        "transformer": NetworkScore(net),
        # These two only ever train on benign flows.
        "autoencoder": scores["autoencoder"], "gan": scores["gan"],
    }
    return {n: float((s(novel) > threshold_for(n, s, val, cfg)).mean()) for n, s in detectors.items()}


def _run_seed(cfg: Config, seed: int, log: Callable[[str], None]) -> dict:
    train, val, test, extract_ms = make_splits(cfg, seed)
    log(f"seed {seed}: training on {len(train)} flows")
    scores = train_all(cfg, train, seed)
    out: dict = {"models": {}, "extract_ms": extract_ms}
    alerts = {}
    for name, score in scores.items():
        s = score(test)
        alerts[name] = s > threshold_for(name, score, val, cfg)
        fpr, tpr, _ = roc_curve(test.malicious, s)
        grid = np.linspace(0, 1, 201)
        out["models"][name] = {
            **binary_metrics(test.malicious, alerts[name]),
            "auc": float(roc_auc_score(test.malicious, s)),
            "roc_tpr": np.interp(grid, fpr, tpr).round(4).tolist(),
            "recall_by_attack": {c: float(alerts[name][test.y == CLASSES.index(c)].mean())
                                 for c in ATTACK_CLASSES},
        }
    log(f"seed {seed}: zero-day and federated tests")
    out["zero_day"] = _zero_day(cfg, train, val, test, seed, scores)
    curve: list[float] = []
    federated_train("cnn_lstm", train, cfg.federated, cfg.train, seed,
                    lambda _, m: curve.append(float(roc_auc_score(test.malicious, malicious_score(m, test)))))
    out["federated_auc"] = curve
    out["_keep"] = (train, test, scores)
    return out


def _mean(values: list):
    """Average numbers, lists and dicts elementwise across seeds."""
    if isinstance(values[0], dict):
        return {k: _mean([v[k] for v in values]) for k in values[0]}
    return np.mean(values, axis=0).tolist()


def run_benchmark(cfg: Config, seeds: int = 1, log: Callable[[str], None] = print) -> dict:
    """Average over ``seeds`` runs, each with its own traffic, split and weights.

    Seeds train in parallel. Speed is measured afterwards, with nothing else
    running, so that the runs do not slow each other's timings down.
    """
    if seeds == 1:
        runs = [_run_seed(cfg, cfg.seed, log)]
    else:
        workers = min(seeds, max(1, (os.cpu_count() or 2) // 2))
        with ProcessPoolExecutor(workers, get_context("spawn"), torch.set_num_threads, (2,)) as pool:
            jobs = [pool.submit(_run_seed, cfg, cfg.seed + i, log) for i in range(seeds)]
            runs = [job.result() for job in jobs]
    train, test, scores = runs[0].pop("_keep")
    for r in runs[1:]:
        r.pop("_keep")
    result = _mean(runs)
    for name in result["models"]:
        for metric in ("accuracy", "fpr", "fnr"):
            result["models"][name][f"{metric}_std"] = float(
                np.std([r["models"][name][metric] for r in runs]))
        result["models"][name].update(measure_speed(scores[name], test))
    log("explaining the transformer")
    probs = class_probabilities(scores["transformer"].model, test)
    result["confusion"] = confusion_matrix(test.y, probs.argmax(1), labels=range(len(CLASSES)),
                                           normalize="true").round(4).tolist()
    result["importance"] = permutation_importance(scores["transformer"], test)
    result["selected_features"] = {m: select_features(train.stats, train.malicious, 8, m, cfg.seed)
                                   for m in ("info_gain", "rfe", "pca")}
    result["meta"] = {"data": "synthetic", "seeds": seeds, "n_flows": cfg.data.n_flows,
                      "test_flows": len(test), "target_fpr": cfg.train.target_fpr,
                      "holdout_class": cfg.data.holdout_class, "federated_clients": cfg.federated.clients,
                      "machine": f"{platform.system()} {platform.machine()}, 1 CPU thread",
                      "torch": torch.__version__, "classes": list(CLASSES)}
    return result
