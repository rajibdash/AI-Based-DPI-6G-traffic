# Author: Rajib Dash
"""Supervised training, scoring and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import TrainConfig
from ..data.synthetic import BENIGN_CLASSES
from ..features.extraction import Dataset
from ..models.networks import FlowClassifier, build_network


def run_epochs(model: FlowClassifier, data: Dataset, cfg: TrainConfig, epochs: int) -> None:
    """Train in place for ``epochs`` passes with a fresh optimiser."""
    seq, stats, y = map(torch.from_numpy, (data.seq, data.stats, data.y))
    opt = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(cfg.batch_size):
            loss = nn.functional.cross_entropy(model(seq[idx], stats[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


def train_network(name: str, data: Dataset, cfg: TrainConfig, seed: int = 0) -> FlowClassifier:
    torch.manual_seed(seed)
    model = build_network(name)
    model.fit_scaler(torch.from_numpy(data.stats))
    run_epochs(model, data, cfg, cfg.epochs)
    return model


@torch.no_grad()
def class_probabilities(model: FlowClassifier, data: Dataset, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(data.seq[i:i + batch]), torch.from_numpy(data.stats[i:i + batch]))
           for i in range(0, len(data), batch)]
    return torch.cat(out).softmax(1).numpy()


def malicious_score(model: FlowClassifier, data: Dataset) -> np.ndarray:
    """Total probability given to the attack classes."""
    return class_probabilities(model, data)[:, len(BENIGN_CLASSES):].sum(1)


def save_model(path: str | Path, name: str, model: FlowClassifier, threshold: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "state": model.state_dict(), "threshold": float(threshold)}, path)


def load_model(path: str | Path) -> tuple[FlowClassifier, float]:
    # weights_only: a checkpoint from someone else cannot run code on load
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_network(ckpt["name"])
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt["threshold"]
