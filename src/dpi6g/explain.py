# Author: Rajib Dash
"""Explainability: which flow features drive the detector."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data.synthetic import BENIGN_CLASSES
from .features.extraction import FLOW_FEATURES, Dataset
from .models.networks import FlowClassifier


def permutation_importance(score: Callable[[Dataset], np.ndarray], data: Dataset,
                           repeats: int = 3, seed: int = 0) -> dict[str, float]:
    """Global view: drop in ROC AUC when one flow feature is shuffled.

    Correlated features share credit, and the packet sequence is left intact, so
    a small value does not prove that a signal is unused.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(data.malicious, score(data))
    result = {}
    for i, name in enumerate(FLOW_FEATURES):
        drops = []
        for _ in range(repeats):
            stats = data.stats.copy()
            stats[:, i] = rng.permutation(stats[:, i])
            drops.append(base - roc_auc_score(data.malicious, score(Dataset(data.seq, stats, data.y))))
        result[name] = float(np.mean(drops))
    return dict(sorted(result.items(), key=lambda kv: -kv[1]))


def explain_flow(model: FlowClassifier, seq: np.ndarray, stats: np.ndarray, top: int = 3,
                 steps: int = 24) -> list[tuple[str, float]]:
    """Local view: integrated gradients of the malicious log-odds for one flow.

    The baseline is the average training flow, so a positive value means "this
    feature, compared with average traffic, pushed the flow towards malicious".
    """
    x = torch.from_numpy(stats)
    alphas = (torch.arange(steps) + .5) / steps
    path = (model.mean + alphas[:, None] * (x - model.mean)).requires_grad_(True)
    logits = model(torch.from_numpy(seq).expand(steps, -1, -1), path)
    k = len(BENIGN_CLASSES)
    odds = logits[:, k:].logsumexp(1) - logits[:, :k].logsumexp(1)
    grad, = torch.autograd.grad(odds.sum(), path)
    attr = ((x - model.mean) * grad.mean(0)).numpy()
    return [(FLOW_FEATURES[i], float(attr[i])) for i in np.argsort(-attr)[:top] if attr[i] > 0]
