# Author: Rajib Dash
"""Automated feature selection: PCA, RFE and information gain."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .extraction import FLOW_FEATURES


def select_features(stats: np.ndarray, malicious: np.ndarray, k: int = 10,
                    method: str = "info_gain", seed: int = 0) -> list[str]:
    """Return the ``k`` highest-ranked flow features, best first.

    PCA ranks by variance-weighted loadings and ignores the labels, so it finds
    features that vary, which are not always the ones that separate attacks.
    """
    if method == "info_gain":
        score = mutual_info_classif(stats, malicious, random_state=seed)
    elif method == "rfe":
        rfe = RFE(DecisionTreeClassifier(max_depth=10, random_state=seed), n_features_to_select=1)
        score = -rfe.fit(stats, malicious).ranking_
    elif method == "pca":
        pca = PCA(random_state=seed).fit(StandardScaler().fit_transform(stats))
        score = (np.abs(pca.components_) * pca.explained_variance_ratio_[:, None]).sum(0)
    else:
        raise ValueError(f"unknown method {method!r}; use 'info_gain', 'rfe' or 'pca'")
    return [FLOW_FEATURES[i] for i in np.argsort(-score, kind="stable")[:k]]
