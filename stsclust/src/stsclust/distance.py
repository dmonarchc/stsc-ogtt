"""Discrete Sobolev-type distances D_s^k for short time series.

Mirrors the manuscript Sec. II exactly:
- forward differences scaled by (dt)^-i (uniform grids) or divided differences
  i! x[t_j..t_{j+i}] (uneven grids);
- length-normalized norms ||v||_{p,i} = ((n-i)^{-1} sum |v_j|^p)^{1/p} by default;
- data-driven weights alpha_i = w_i / s_i, s_i = median of pooled scaled |Delta^i|,
  floored by MED_FLOOR * median of the nonzero magnitudes (guard vs near-degeneracy);
- if s_i degenerates (strictly more than half of pooled values exactly zero),
  the order is dropped (w_i = 0); at i = 0 this makes D a pseudometric (warned).
"""
from __future__ import annotations

import warnings
from math import factorial

import numpy as np

MED_FLOOR = 1e-3  # s_i >= MED_FLOOR * median(nonzero magnitudes)


def scaled_differences(X: np.ndarray, order: int, t: np.ndarray | None = None) -> list[np.ndarray]:
    """[D_0, ..., D_order]: D_i = Delta^i X / dt^i (uniform) or i! * divided diffs."""
    X = np.asarray(X, dtype=float)
    if t is None:
        return [np.diff(X, n=i, axis=1) if i else X.copy() for i in range(order + 1)]
    t = np.asarray(t, dtype=float)
    if np.any(np.diff(t) <= 0):
        raise ValueError("time grid must be strictly increasing")
    out = [X.copy()]
    dd = X.copy()
    for i in range(1, order + 1):
        dd = (dd[:, 1:] - dd[:, :-1]) / (t[i:] - t[:-i])[None, :]  # divided differences
        out.append(factorial(i) * dd)
    return out


def order_scales(diffs: list[np.ndarray]) -> np.ndarray:
    """Robust per-order scales s_i (median of pooled |D_i|, floored; 0 => degenerate)."""
    s = np.empty(len(diffs))
    for i, D in enumerate(diffs):
        a = np.abs(D).ravel()
        med = np.median(a)
        nz = a[a > 0]
        if med <= 0:  # strictly more than half exact zeros: degenerate order
            s[i] = 0.0
        else:
            s[i] = max(med, MED_FLOOR * (np.median(nz) if len(nz) else 0.0))
    return s


def sobolev_distance_matrix(
    X: np.ndarray,
    k: int = 2,
    p: float = 2.0,
    w: np.ndarray | None = None,
    t: np.ndarray | None = None,
    dt: float = 1.0,
    length_normalize: bool = True,
    return_weights: bool = False,
):
    """Pairwise D_s^k. Uniform grid by default (dt), or uneven grid via `t`."""
    X = np.asarray(X, dtype=float)
    N, n = X.shape
    if not 0 <= k <= n - 1:
        raise ValueError(f"require 0 <= k <= n-1 = {n-1}, got {k}")
    diffs = scaled_differences(X, k, t=t)
    if t is None and dt != 1.0:
        diffs = [D / dt**i for i, D in enumerate(diffs)]
    s = order_scales(diffs)
    w = np.ones(k + 1) if w is None else np.asarray(w, dtype=float)
    alpha = np.zeros(k + 1)
    live = s > 0
    alpha[live] = w[live] / s[live]
    if not live[0] or w[0] == 0:
        warnings.warn("alpha_0 = 0: D_s^k is a pseudometric (kernel = grid polynomials).")
    # chunked accumulation caps broadcast temporaries at chunk*N*n floats
    # (the naive full broadcast needs ~2*N^2*n*8 bytes and OOMs near N=1e4 on
    # small machines; chunked float64 output reaches N~2e4 in ~3 GB)
    chunk = max(1, min(N, int(2e8 // max(1, N * n))))
    Dmat = np.zeros((N, N))
    for i, Di in enumerate(diffs):
        if alpha[i] == 0:
            continue
        for i0 in range(0, N, chunk):
            blk = Di[i0:i0 + chunk, None, :] - Di[None, :, :]
            m = np.mean(np.abs(blk) ** p, axis=2) if length_normalize \
                else np.sum(np.abs(blk) ** p, axis=2)
            Dmat[i0:i0 + chunk] += alpha[i] * m ** (1 / p)
    if return_weights:
        return Dmat, alpha
    return Dmat
