# Author: Rajib Dash
"""Detection metrics. "Positive" always means malicious."""

from __future__ import annotations

import numpy as np


def calibrate_threshold(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Threshold that ``target_fpr`` of benign flows exceed. Use validation data.

    Alerts are ``score > threshold``.
    """
    return float(np.quantile(benign_scores, 1 - target_fpr, method="higher"))


def binary_metrics(malicious: np.ndarray, alert: np.ndarray) -> dict[str, float]:
    malicious, alert = np.asarray(malicious, bool), np.asarray(alert, bool)
    tp, fp = int((malicious & alert).sum()), int((~malicious & alert).sum())
    fn, tn = int((malicious & ~alert).sum()), int((~malicious & ~alert).sum())

    def ratio(a, b):
        return a / b if b else 0.0
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {"accuracy": ratio(tp + tn, len(malicious)), "precision": precision, "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
            "fpr": ratio(fp, fp + tn), "fnr": ratio(fn, fn + tp)}
