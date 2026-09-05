"""DIB-C (Kim & Kim 2007) as an independent empirical baseline.

Reference: Kim J., Kim J.H., BMC Bioinformatics 8:253 (2007), DOI
10.1186/1471-2105-8-253. Full algorithm description and deviation prose:
benchmarks/validation/VALIDATION.md Sec. 4.

mode="original": the paper's steps 1-6 verbatim where explicit; needs
    replicated data (N, p, m); exercised only by benchmarks/test_dibc.py.
mode="noreplicates": the adaptation used for every manuscript comparison,
    with these deviations from the paper:
  D1  noise scale: replicate-free sigma = MAD of pooled leverage-standardized quadratic-detrend residuals.
  D2  critical values: standard-normal quantiles replace t quantiles (large-df limit).
  D3  second-order null: closed-form +/- sqrt(2)*z_{1-alpha} replaces the Monte-Carlo T'.
  D4  minor-cluster threshold: the n_min STSC uses in the same protocol (unspecified in the paper).
  D5  no alpha scan: alpha = 0.05 fixed; sensitivity rows dibc_a01/dibc_a10 in results_synth_dibc.csv.
  D6  input scale: the same raw curves every other baseline receives, not lowess-normalized log ratios.

Self-contained (numpy/scipy only, no stsclust import); deterministic except
the seeded Monte-Carlo null of mode="original".
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import polygamma

Z75 = stats.norm.ppf(0.75)  # 0.6744897...: MAD -> sigma under normality


# --------------------------------------------------------------- shared core --
def _clusters_from_patterns(H: np.ndarray) -> np.ndarray:
    """Returns labels from identical symbol rows; cluster 0 = largest (ties: pattern order)."""
    keys = np.array(["".join(row) for row in H])
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.lexsort((uniq, -counts))          # size desc, then pattern asc
    rank = np.empty(len(uniq), dtype=int)
    rank[order] = np.arange(len(uniq))
    return rank[inv]


def _reassign_minor(X: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    """Step 6: returns labels with minor clusters reassigned to the most-correlated major cluster."""
    labels = labels.copy()
    sizes = np.bincount(labels)
    major = np.flatnonzero(sizes >= min_size)
    if len(major) == 0 or len(major) == len(sizes):
        return labels          # nothing to receive minors / no minors to dissolve
    means = np.vstack([X[labels == c].mean(axis=0) for c in major])
    mc = means - means.mean(axis=1, keepdims=True)
    mn = np.linalg.norm(mc, axis=1)
    minor_members = np.flatnonzero(sizes[labels] < min_size)
    for r in minor_members:
        xc = X[r] - X[r].mean()
        xn = np.linalg.norm(xc)
        if xn == 0:
            corr = np.where(mn == 0, 1.0, 0.0)   # flat series: prefer flat clusters
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.where(mn > 0, mc @ xc / (mn * xn), 0.0)
        labels[r] = major[int(np.argmax(corr))]  # argmax: first max -> lowest label
    # compact labels, preserving size-then-pattern order among survivors
    surv = np.unique(labels)
    remap = {c: i for i, c in enumerate(surv)}
    return np.array([remap[c] for c in labels])


# ------------------------------------------------------ mode="noreplicates" --
def noise_sd_quadratic(X: np.ndarray) -> float:
    """Returns the replicate-free noise-SD estimate (deviation D1)."""
    N, p = X.shape
    if p < 4:
        raise ValueError("noise estimation needs p >= 4 points (quadratic + 1 df)")
    tt = np.linspace(0.0, 1.0, p)
    V = np.vander(tt, 3, increasing=True)                     # (p, 3)
    H = V @ np.linalg.inv(V.T @ V) @ V.T                      # hat matrix
    resid = X @ (np.eye(p) - H).T                             # (N, p)
    lev = np.sqrt(np.clip(1.0 - np.diag(H), 1e-12, None))
    e = (resid / lev).ravel()
    sigma = float(stats.median_abs_deviation(e) / Z75)
    if sigma <= 0:                                            # noise-free data
        scale = float(np.median(np.abs(X))) or 1.0
        sigma = 1e-12 * scale
    return sigma


def _symbols_noreplicates(X: np.ndarray, alpha: float):
    d1 = np.diff(X, axis=1)                                   # (N, p-1)
    sigma = noise_sd_quadratic(X)
    y1 = d1 / (sigma * np.sqrt(2.0))                          # D1, D2
    z1 = stats.norm.ppf(1 - alpha / 2)
    F = np.full(y1.shape, "N", dtype="U1")
    F[y1 > z1] = "I"
    F[y1 < -z1] = "D"
    y2 = y1[:, 1:] - y1[:, :-1]                               # step 3, D3
    z2 = np.sqrt(2.0) * stats.norm.ppf(1 - alpha)
    S = np.full(y2.shape, "N", dtype="U1")
    S[y2 > z2] = "V"
    S[y2 < -z2] = "A"
    return F, S


# ---------------------------------------------------------- mode="original" --
def _trigamma_inverse(x: float) -> float:
    """Solve trigamma(y) = x for y > 0 (Newton; cf. limma::trigammaInverse)."""
    if x <= 0:
        return np.inf
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1.0 - tri / x) / polygamma(2, y)
        y += dif
        if abs(dif) < 1e-10 * y:
            break
    return float(y)


def _moderate_variances(s2: np.ndarray, df: np.ndarray):
    """Smyth 2004 empirical-Bayes variance moderation; returns (s2_tilde, d0)."""
    ok = (s2 > 0) & (df > 0)
    z = np.log(s2[ok])
    e = z - polygamma(0, df[ok] / 2) + np.log(df[ok] / 2)
    ebar = e.mean()
    n = len(e)
    evar = ((e - ebar) ** 2).sum() / (n - 1) if n > 1 else 0.0
    resid = evar - polygamma(1, df[ok] / 2).mean()
    if resid > 0:
        d0 = 2.0 * _trigamma_inverse(float(resid))
        s0sq = float(np.exp(ebar + polygamma(0, d0 / 2) - np.log(d0 / 2)))
        s2t = (d0 * s0sq + df * s2) / (d0 + df)
    else:                                        # no excess spread: common variance
        d0 = np.inf
        s0sq = float(np.exp(ebar))
        s2t = np.full_like(s2, s0sq)
    return s2t, d0


def _t_diff_null(df1: float, df2: float, alpha: float, rng: np.random.Generator,
                 n_draw: int = 10_000, n_rep: int = 1_000) -> float:
    """Returns the paper's step-4 Monte-Carlo (1-alpha) quantile for t(df1) - t(df2)."""
    qs = np.empty(n_rep)
    for r in range(n_rep):
        diff = rng.standard_t(df1, n_draw) - rng.standard_t(df2, n_draw)
        qs[r] = np.quantile(diff, 1 - alpha)
    return float(np.median(qs))


def _symbols_original(Y: np.ndarray, alpha: float, seed: int):
    """Y: (N, p, m) replicated measurements (m replicates at each time point)."""
    N, p, m = Y.shape
    ybar = Y.mean(axis=2)                                     # (N, p)
    df_g = np.full(N, p * (m - 1), dtype=float)
    s2 = ((Y - ybar[:, :, None]) ** 2).sum(axis=(1, 2)) / df_g
    s2t, d0 = _moderate_variances(s2, df_g)
    v = 2.0 / m                                               # 1/m_j + 1/m_{j+1}
    beta = np.diff(ybar, axis=1)                              # (N, p-1)
    y1 = beta / (np.sqrt(s2t)[:, None] * np.sqrt(v))          # step 1
    if np.isinf(d0):
        tcrit = np.full((N, 1), stats.norm.ppf(1 - alpha / 2))
    else:
        tcrit = stats.t.ppf(1 - alpha / 2, df_g + d0)[:, None]  # per-gene df
    F = np.full(y1.shape, "N", dtype="U1")
    F[y1 > tcrit] = "I"
    F[y1 < -tcrit] = "D"
    y2 = y1[:, 1:] - y1[:, :-1]                               # step 3
    rng = np.random.default_rng(seed)
    q_hi = _t_diff_null(m - 1, m - 1, alpha, rng)             # step 4 null
    q_lo = -q_hi                                              # symmetric null
    S = np.full(y2.shape, "N", dtype="U1")
    S[y2 > q_hi] = "V"
    S[y2 < q_lo] = "A"
    return F, S, ybar


# -------------------------------------------------------------- entry point --
def dibc(X: np.ndarray, alpha: float = 0.05, min_size: int = 8,
         mode: str = "noreplicates", seed: int = 0, return_patterns: bool = False):
    """DIB-C on X ((N, p), or (N, p, m) for mode="original"); returns labels (N,),
    or (labels, H) with return_patterns=True."""
    X = np.asarray(X, dtype=float)
    if mode == "noreplicates":
        if X.ndim != 2:
            raise ValueError("mode='noreplicates' expects X of shape (N, p)")
        F, S = _symbols_noreplicates(X, alpha)
        profiles = X
    elif mode == "original":
        if X.ndim != 3:
            raise ValueError("mode='original' expects X of shape (N, p, m)")
        F, S, profiles = _symbols_original(X, alpha, seed)
    else:
        raise ValueError(mode)
    H = np.hstack([F, S])                                     # step 5
    labels = _clusters_from_patterns(H)
    labels = _reassign_minor(profiles, labels, min_size)      # step 6
    return (labels, H) if return_patterns else labels
