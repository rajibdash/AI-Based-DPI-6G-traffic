# Author: Rajib Dash
"""Non-deep-learning baselines."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ..features.extraction import FLOW_FEATURES, Dataset

_IX = {name: i for i, name in enumerate(FLOW_FEATURES)}


class SignatureDPI:
    """Static expert rules, standing in for a conventional rule-based DPI.

    Real products have thousands of signatures and also match payload bytes, so
    this is a floor for comparison, not a stand-in for a commercial engine.
    """

    def fit(self, data: Dataset) -> "SignatureDPI":
        return self

    def score(self, data: Dataset) -> np.ndarray:
        def f(name):
            return data.stats[:, _IX[name]]
        flood = (f("log_packet_rate") > 2.7) & (f("packets_out_share") > .8)
        scan = (f("n_packets") <= 4) & (f("port_admin") > 0)
        upload = (f("bytes_out_share") > .9) & (f("size_out_mean") > 1000)
        return (flood | scan | upload).astype(float)


class RandomForestIDS:
    """Classical machine-learning IDS on flow statistics."""

    def __init__(self, trees: int = 100, seed: int = 0):
        self.model = RandomForestClassifier(trees, min_samples_leaf=2, random_state=seed)

    def fit(self, data: Dataset) -> "RandomForestIDS":
        self.model.fit(data.stats, data.malicious)
        return self

    def score(self, data: Dataset) -> np.ndarray:
        return self.model.predict_proba(data.stats)[:, 1]
