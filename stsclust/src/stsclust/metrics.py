"""Internal indices under D_s^k, with the domain guards of the manuscript Sec. IV."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import silhouette_score


def silhouette_s(D: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette on a precomputed D_s^k matrix; requires 2 <= g <= N-1."""
    labels = np.asarray(labels)
    g = len(np.unique(labels))
    if not 2 <= g <= len(labels) - 1:
        return float("nan")
    return float(silhouette_score(D, labels, metric="precomputed"))


def ch_s(D: np.ndarray, labels: np.ndarray) -> float:
    """Medoid-based CH analogue (heuristic ratio). Defined for 2<=g<=N-1, W>0."""
    labels = np.asarray(labels)
    N = len(labels)
    cl = np.unique(labels)
    g = len(cl)
    if not 2 <= g <= N - 1:
        return float("nan")
    medoids = {}
    for c in cl:
        idx = np.flatnonzero(labels == c)
        medoids[c] = idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]
    m_all = int(np.argmin(D.sum(axis=1)))
    B = sum((labels == c).sum() * D[medoids[c], m_all] ** 2 for c in cl)
    W = sum(D[np.flatnonzero(labels == c), medoids[c]].__pow__(2).sum() for c in cl)
    if W <= 0:
        return float("nan")
    return float(B / W * (N - g) / (g - 1))
