# Author: Rajib Dash
"""Federated averaging (FedAvg): clients share weights, never flows.

This simulates the clients in one process. It has no secure aggregation or
differential privacy, and shared weights can still leak information, so a real
deployment needs both.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from ..config import FederatedConfig, TrainConfig
from ..features.extraction import Dataset
from ..models.networks import FlowClassifier, build_network
from .trainer import run_epochs


def dirichlet_split(y: np.ndarray, clients: int, alpha: float, seed: int = 0) -> list[np.ndarray]:
    """Split indices so that each client sees its own mix of classes."""
    rng = np.random.default_rng(seed)
    parts: list[list[np.ndarray]] = [[] for _ in range(clients)]
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        cuts = (np.cumsum(rng.dirichlet(np.full(clients, alpha)))[:-1] * len(idx)).astype(int)
        for part, chunk in zip(parts, np.split(idx, cuts)):
            part.append(chunk)
    return [np.concatenate(p) for p in parts]


def federated_train(name: str, data: Dataset, cfg: FederatedConfig, train: TrainConfig, seed: int = 0,
                    on_round: Callable[[int, FlowClassifier], None] | None = None) -> FlowClassifier:
    torch.manual_seed(seed)
    clients = [data.subset(ix) for ix in dirichlet_split(data.y, cfg.clients, cfg.alpha, seed) if len(ix)]
    weights = np.array([len(c) for c in clients], float) / sum(len(c) for c in clients)

    # The shared scaler needs only each client's mean and second moment.
    m1 = sum(w * c.stats.astype(float).mean(0) for w, c in zip(weights, clients))
    m2 = sum(w * (c.stats.astype(float) ** 2).mean(0) for w, c in zip(weights, clients))
    model = build_network(name)
    model.mean.copy_(torch.from_numpy(m1))
    model.std.copy_(torch.from_numpy(np.sqrt(np.maximum(m2 - m1 ** 2, 0))).clamp_min(1e-3))

    local = build_network(name)
    for rnd in range(1, cfg.rounds + 1):
        start = {k: v.clone() for k, v in model.state_dict().items()}
        total = {k: torch.zeros_like(v) for k, v in start.items()}
        for w, client in zip(weights, clients):
            local.load_state_dict(start)
            run_epochs(local, client, train, cfg.local_epochs)
            for k, v in local.state_dict().items():
                total[k] += float(w) * v
        model.load_state_dict(total)
        model.eval()
        if on_round:
            on_round(rnd, model)
    return model
