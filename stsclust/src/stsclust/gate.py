"""Sign-pattern coarse-graining (generalized ordinal patterns), Sec. III of the manuscript.

Gate: b^m_j = 0 if q == 0 else type-7 empirical q-quantile of |Delta^m_j| over the
sample, per order m and position j. Pattern pi(x) in {-1,0,+1}^K, K = kn - k(k+1)/2.
"""
from __future__ import annotations

import numpy as np

from .distance import scaled_differences


def per_order_q(q, k: int) -> np.ndarray:
    """Broadcast the gate percentile to one value per order m = 1..k.

    A scalar q gates every order at the same percentile (the manuscript's
    default). A length-k sequence (q_1, ..., q_k) gates each order at its own
    percentile, e.g. a coarser gate on second differences, whose noise is
    amplified by sqrt(C(2m, m)) relative to the values."""
    qs = np.asarray(q, dtype=float).ravel()
    if qs.size == 1:
        return np.full(k, float(qs[0]))
    if qs.size != k:
        raise ValueError(f"q must be a scalar or a length-{k} sequence, got {qs.size}")
    return qs


def gate_thresholds(X: np.ndarray, k: int = 2, q: float = 30.0, t: np.ndarray | None = None):
    """Per-order, per-position thresholds b^m_j (list over m = 1..k)."""
    diffs = scaled_differences(X, k, t=t)[1:]
    qs = per_order_q(q, k)
    return [np.zeros(D.shape[1]) if qm == 0 else np.percentile(np.abs(D), qm, axis=0, method="linear")
            for D, qm in zip(diffs, qs)]


def trend_patterns(X: np.ndarray, k: int = 2, q: float = 30.0,
                   t: np.ndarray | None = None, thresholds=None) -> np.ndarray:
    """(N, K) int array of filtered signs; pass precomputed `thresholds` to encode
    new data with the training gates (dataset-parametrized map, q > 0)."""
    diffs = scaled_differences(X, k, t=t)[1:]
    if thresholds is None:
        thresholds = gate_thresholds(X, k=k, q=q, t=t)
    cols = []
    for D, b in zip(diffs, thresholds):
        s = np.sign(D).astype(int)
        s[np.abs(D) < b[None, :]] = 0
        cols.append(s)
    return np.hstack(cols)


def compatibility_classes(patterns: np.ndarray, n_min: int = 10):
    """Populated classes (>= n_min members) -> labels 0..C-1; rest -> -1.
    Returns (labels, list_of_member_index_arrays)."""
    _, inv, counts = np.unique(patterns, axis=0, return_inverse=True, return_counts=True)
    labels = np.full(len(patterns), -1)
    members = []
    for u in np.flatnonzero(counts >= n_min):
        idx = np.flatnonzero(inv == u)
        labels[idx] = len(members)
        members.append(idx)
    return labels, members
