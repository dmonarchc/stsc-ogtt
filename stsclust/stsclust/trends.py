"""Trend types: the wildcard reading of the sign-pattern filter.

Lemma 1 of the manuscript certifies the sign of a finite difference only when
its magnitude clears the gate. A gated symbol 0 therefore means "sign not
trustworthy", not "flat". Under that reading two records are *trend
compatible* when they contradict each other at no position, i.e. never carry
opposite signs at the same order and position; a 0 is compatible with either
sign. Compatibility is not transitive, so it does not partition the cohort
into classes. What it does define is a small set of *trend types*: fully
specified patterns c in {-1,+1}^K that are realizable on the grid, each
describing a complete qualitative response, chosen so that every record is
compatible with at least one of them. Records compatible with several types
are resolved by the metric D_s^k (nearest type medoid); records compatible
with none contradict every type and form the residual.

Within a type the structure is metric. We report a one-dimensional
*severity* coordinate, the first principal coordinate of D_s^k among the
type's members, oriented so that it increases with the glucose excursion.

Stages
  1. gates b^m_j at percentile q (type-7), patterns pi_r, candidate trends
     (the realizable fully specified patterns, 2*3^(n-2) of them at k=2);
  2. greedy cover: add the trend with the largest gain (number of not yet
     covered records compatible with it, optionally down-weighted by how
     many candidate trends a record is compatible with) until the best gain
     falls below n_min;
  3. assignment: every record to the nearest compatible chosen trend, where
     "nearest" is D_s^k to the trend's medoid, medoids being recomputed from
     the assignment until a fixed point; types left with fewer than n_min
     members are dropped and their members reassigned;
  4. Monte Carlo as in cluster.monte_carlo: B subsamples at fraction phi,
     mode of the type count, Hungarian alignment of medoids, plurality labels,
     residual frequencies and pairwise-ARI stability.
"""
from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .distance import sobolev_distance_matrix, scaled_differences
from .gate import gate_thresholds, trend_patterns


# ------------------------------------------------------------------ symbols --
def compatible(P: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Boolean (N,): rows of P that contradict c at no position."""
    return ~np.any(P * c[None, :] == -1, axis=1)


def realizable_trends(n: int, k: int = 2) -> np.ndarray:
    """All fully specified patterns in {-1,+1}^K realizable by some x in R^n.

    For k = 2 the constraint is the identity Delta^2_j = Delta^1_{j+1} - Delta^1_j:
    the sign of Delta^2_j is forced when the two first differences have
    opposite signs and free otherwise (2 * 3^(n-2) patterns). For k = 1 every
    sign vector is realizable. Higher k is decided by linear programming.
    """
    K1 = n - 1
    if k == 1:
        return np.array(list(itertools.product((-1, 1), repeat=K1)), dtype=int)
    if k == 2:
        out = []
        for s1 in itertools.product((-1, 1), repeat=K1):
            free = []
            for j in range(K1 - 1):
                if s1[j] < 0 < s1[j + 1]:
                    free.append((1,))
                elif s1[j] > 0 > s1[j + 1]:
                    free.append((-1,))
                else:
                    free.append((-1, 1))
            for s2 in itertools.product(*free):
                out.append(s1 + s2)
        return np.array(out, dtype=int)
    # general k: feasibility of the sign system by LP on x in R^n
    from scipy.optimize import linprog
    K = k * n - k * (k + 1) // 2
    # difference operators as matrices acting on x
    ops = []
    for m in range(1, k + 1):
        M = np.eye(n)
        for _ in range(m):
            M = np.diff(M, axis=0)
        ops.append(M)
    A_all = np.vstack(ops)  # (K, n)
    out = []
    for s in itertools.product((-1, 1), repeat=K):
        s = np.array(s)
        # require s_j * (A x)_j >= 1  ->  -(s_j A_j) x <= -1
        res = linprog(np.zeros(n), A_ub=-(s[:, None] * A_all), b_ub=-np.ones(K),
                      bounds=[(-1e6, 1e6)] * n, method="highs")
        if res.status == 0:
            out.append(tuple(s))
    return np.array(out, dtype=int)


# -------------------------------------------------------------------- cover --
def trend_cover(P: np.ndarray, trends: np.ndarray, n_min: int, weighted: bool = True):
    """Greedy set cover of the records by fully specified trends.

    Returns (indices into `trends` in the order chosen, gains). A record's
    weight is 1 (weighted=False) or 1 / (number of candidate trends it is
    compatible with) (weighted=True), which favours trends that carry
    specific records over trends that merely overlap ambiguous ones."""
    C = np.stack([compatible(P, c) for c in trends], axis=1)  # (N, T)
    w = np.ones(len(P))
    if weighted:
        deg = C.sum(1)
        w = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)
    covered = np.zeros(len(P), bool)
    chosen, gains = [], []
    while True:
        gain_n = ((~covered)[:, None] & C).sum(0)             # raw counts
        gain_w = (w[:, None] * ((~covered)[:, None] & C)).sum(0)
        score = gain_w if weighted else gain_n.astype(float)
        score = np.where(np.isin(np.arange(len(trends)), chosen), -1.0, score)
        t = int(np.lexsort((np.arange(len(trends)), -score))[0])  # ties: lowest index
        if gain_n[t] < n_min:
            break
        chosen.append(t); gains.append(int(gain_n[t]))
        covered |= C[:, t]
    return chosen, gains, C


def _medoid(D, idx):
    sub = D[np.ix_(idx, idx)]
    return idx[int(np.argmin(sub.sum(1)))]


def assign_types(D: np.ndarray, C: np.ndarray, chosen: list[int], n_min: int,
                 max_iter: int = 20):
    """Nearest compatible type medoid, iterated to a fixed point; types with
    fewer than n_min members are dropped. Returns labels (N,), -1 = residual,
    and the list of surviving trend indices (label l <-> chosen_out[l])."""
    N = D.shape[0]
    active = list(chosen)
    # initial medoids from the records compatible with exactly that type first,
    # falling back to all compatible records
    meds = []
    for t in active:
        only = np.flatnonzero(C[:, t] & (C[:, active].sum(1) == 1))
        pool = only if len(only) >= 2 else np.flatnonzero(C[:, t])
        meds.append(_medoid(D, pool))
    labels = np.full(N, -1)
    for _ in range(max_iter):
        # assign
        dist = np.full((N, len(active)), np.inf)
        for l, t in enumerate(active):
            ok = C[:, t]
            dist[ok, l] = D[ok, meds[l]]
        new = np.where(np.isfinite(dist).any(1), dist.argmin(1), -1)
        # drop under-populated types
        sizes = np.bincount(new[new >= 0], minlength=len(active))
        small = [l for l in range(len(active)) if sizes[l] < n_min]
        if small and len(active) > len(small):
            active = [t for l, t in enumerate(active) if l not in small]
            meds = [m for l, m in enumerate(meds) if l not in small]
            continue
        if np.array_equal(new, labels):
            break
        labels = new
        meds = [_medoid(D, np.flatnonzero(labels == l)) if (labels == l).any() else meds[l]
                for l in range(len(active))]
    return labels, active, meds


# ----------------------------------------------------------------- severity --
def severity(D: np.ndarray, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """First principal coordinate of D_s^k within each type (classical MDS),
    oriented so that it correlates positively with the excursion max(x) - x(0).
    NaN for residual records."""
    sev = np.full(len(X), np.nan)
    amp = X.max(1) - X[:, 0]
    for l in np.unique(labels[labels >= 0]):
        idx = np.flatnonzero(labels == l)
        if len(idx) < 3:
            sev[idx] = 0.0
            continue
        S = D[np.ix_(idx, idx)] ** 2
        J = np.eye(len(idx)) - 1.0 / len(idx)
        Bm = -0.5 * J @ S @ J
        w, v = np.linalg.eigh(Bm)
        coord = v[:, -1] * np.sqrt(max(w[-1], 0.0))
        if np.corrcoef(coord, amp[idx])[0, 1] < 0:
            coord = -coord
        sev[idx] = coord
    return sev


# ----------------------------------------------------------------- waveform --
def waveform(X: np.ndarray) -> np.ndarray:
    """Level- and amplitude-free shape: w = (x - x_0) / max_t |x_t - x_0|, so
    w_0 = 0 and max |w| = 1. A record is then x = x_0 + A w with level x_0 and
    amplitude A = max_t |x_t - x_0|."""
    X = np.asarray(X, float)
    X0 = X - X[:, :1]
    return X0 / np.maximum(np.abs(X0).max(1, keepdims=True), 1e-12)


def absolute_thresholds(n: int, k: int, eps: float, t=None, dt: float = 1.0):
    """Gates at a fixed resolution eps (in waveform units per grid step) for
    first differences, scaled by sqrt(C(2m, m)/2) at order m, the noise
    amplification of the m-th difference relative to the first."""
    from math import comb, sqrt
    out = []
    for m in range(1, k + 1):
        out.append(np.full(n - m, eps * sqrt(comb(2 * m, m) / 2.0)))
    return out


# ---------------------------------------------------------------- replicate --
def trend_replicate(X, D, k, q, n_min, t=None, weighted=True, trends=None, thresholds=None):
    """Stages 1-3 on one sample. Returns labels, chosen trend patterns, medoids.
    `thresholds` (per-order gate vectors) overrides the percentile gate q."""
    n = X.shape[1]
    if trends is None:
        trends = realizable_trends(n, k)
    P = trend_patterns(X, k=k, q=q, t=t, thresholds=thresholds)
    chosen, gains, C = trend_cover(P, trends, n_min, weighted=weighted)
    if not chosen:
        return np.full(len(X), -1), np.zeros((0, P.shape[1]), int), []
    labels, active, meds = assign_types(D, C, chosen, n_min)
    return labels, trends[active], meds


def monte_carlo_trends(X, D, k=2, q=70.0, n_min=15, B=50, phi=0.8, B_min=5,
                       t=None, seed=0, weighted=True, residual_threshold=0.5, thresholds=None):
    """Stage 4: stratified subsampling, mode of the type count, alignment of
    replicate types to a reference by medoid matching, plurality labels,
    residual frequencies, pairwise-ARI stability."""
    rng = np.random.default_rng(seed)
    N = D.shape[0]
    n_sub = int(phi * N)
    trends = realizable_trends(X.shape[1], k)
    subsets, deck, pos = [], rng.permutation(N), 0
    for _ in range(B):
        if pos + n_sub > N:
            deck, pos = rng.permutation(N), 0
        subsets.append(np.sort(deck[pos:pos + n_sub])); pos += n_sub
    counts = np.bincount(np.concatenate(subsets), minlength=N)
    while counts.min() < B_min:
        subsets.append(np.sort(np.argsort(counts)[:n_sub]))
        counts = np.bincount(np.concatenate(subsets), minlength=N)
    reps = []
    for idx in subsets:
        lab, tr, meds = trend_replicate(X[idx], D[np.ix_(idx, idx)], k, q, n_min, t=t,
                                        weighted=weighted, trends=trends, thresholds=thresholds)
        reps.append((idx, lab, tr, [int(idx[m]) for m in meds]))
    gs = np.array([len(tr) for _, _, tr, _ in reps])
    vals, cnts = np.unique(gs, return_counts=True)
    g_hat = int(vals[cnts == cnts.max()].min())
    B_star = [b for b in range(len(reps)) if gs[b] == g_hat]
    # reference replicate: the one whose chosen trends are most often chosen
    freq = {}
    for b in B_star:
        for c in map(tuple, reps[b][2]):
            freq[c] = freq.get(c, 0) + 1
    b0 = max(B_star, key=lambda b: sum(freq[tuple(c)] for c in reps[b][2]))
    ref_meds = reps[b0][3]
    votes = np.zeros((N, g_hat))
    sampled = np.zeros(N); flagged = np.zeros(N)
    for b, (idx, lab, tr, meds) in enumerate(reps):
        sampled[idx] += 1
        flagged[idx[lab == -1]] += 1
        if b not in B_star:
            continue
        # align by symbolic identity first, then by medoid distance for the rest
        M = np.full((g_hat, g_hat), 1e9)
        for u in range(g_hat):
            for v in range(g_hat):
                same = np.array_equal(tr[u], reps[b0][2][v])
                M[u, v] = -1.0 if same else D[meds[u], ref_meds[v]]
        r, c = linear_sum_assignment(M)
        amap = dict(zip(r, c))
        for u in range(g_hat):
            members = idx[lab == u]
            votes[members, amap[u]] += 1
    p_res = np.divide(flagged, sampled, out=np.zeros(N), where=sampled > 0)
    consensus = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
    empty = np.flatnonzero(votes.sum(1) == 0)
    for x in empty:
        if p_res[x] <= residual_threshold:
            consensus[x] = int(np.argmin([D[x, m] for m in ref_meds]))
    # stability
    aris = []
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            ia, la = reps[a][0], reps[a][1]; ib, lb = reps[b][0], reps[b][1]
            common, ca, cb = np.intersect1d(ia, ib, return_indices=True)
            ok = (la[ca] >= 0) & (lb[cb] >= 0)
            if ok.sum() >= 2:
                aris.append(adjusted_rand_score(la[ca][ok], lb[cb][ok]))
    stab = (float(np.mean(aris)), float(np.std(aris))) if aris else (np.nan, np.nan)
    return dict(g=g_hat, g_draws=gs, labels=consensus, p_residual=p_res, stability=stab,
                trends=reps[b0][2], medoids=ref_meds, n_replicates=len(reps))


class TrendTypeClustering:
    """Trend types with a within-type severity coordinate (wildcard STSC)."""

    def __init__(self, k=2, q=70.0, n_min=15, p=2.0, B=50, phi=0.8, dt=1.0, t=None,
                 seed=0, w=None, weighted=True, normalize=False, eps=None):
        self.k, self.q, self.n_min, self.p = k, q, n_min, p
        self.B, self.phi, self.dt, self.t, self.seed = B, phi, dt, t, seed
        self.w, self.weighted = w, weighted
        self.normalize = normalize   # cluster the waveform x - x_0 scaled to unit excursion
        self.eps = eps               # absolute gate (waveform units per step); None -> percentile q

    def fit(self, X):
        X = np.asarray(X, float)
        self.level_ = X[:, 0].copy()
        self.amplitude_ = np.abs(X - X[:, :1]).max(1)
        Xw = waveform(X) if self.normalize else X
        self.X_ = Xw
        thr = absolute_thresholds(X.shape[1], self.k, self.eps) if self.eps is not None else None
        self.D_, self.alpha_ = sobolev_distance_matrix(Xw, k=self.k, p=self.p, dt=self.dt,
                                                       t=self.t, w=self.w, return_weights=True)
        res = monte_carlo_trends(Xw, self.D_, k=self.k, q=self.q, n_min=self.n_min, B=self.B,
                                 phi=self.phi, t=self.t, seed=self.seed, weighted=self.weighted,
                                 thresholds=thr)
        self.n_types_ = res["g"]
        self.labels_ = res["labels"]
        self.residual_frequency_ = res["p_residual"]
        self.stability_ = res["stability"]
        self.g_distribution_ = res["g_draws"]
        self.trends_ = res["trends"]
        self.medoids_ = res["medoids"]
        self.severity_ = severity(self.D_, X, self.labels_)
        # the full-sample cover, for reference
        lab_full, tr_full, _ = trend_replicate(Xw, self.D_, self.k, self.q, self.n_min,
                                               t=self.t, weighted=self.weighted, thresholds=thr)
        self.full_labels_, self.full_trends_ = lab_full, tr_full
        return self


# ------------------------------------------------------ latent trend classes --
def em_trends(P: np.ndarray, T: int, n_init: int = 10, seed: int = 0, max_iter: int = 200, tol: float = 1e-6):
    """Latent-class model over {-1,+1}^K with gated symbols treated as missing.

    Class t has independent Bernoulli sign probabilities theta_tj = P(+1 at j)
    and weight pi_t; a record contributes only its specified positions. Returns
    the best of n_init EM runs: (loglik, pi, theta, responsibilities)."""
    rng = np.random.default_rng(seed)
    obs = P != 0
    plus = (P == 1).astype(float)
    minus = (P == -1).astype(float)
    N, K = P.shape
    best = None
    for _ in range(n_init):
        theta = rng.uniform(0.2, 0.8, size=(T, K))
        pi = np.full(T, 1.0 / T)
        ll_old = -np.inf
        for _ in range(max_iter):
            lt = np.log(np.clip(theta, 1e-9, 1 - 1e-9)); l1 = np.log(np.clip(1 - theta, 1e-9, 1 - 1e-9))
            logp = plus @ lt.T + minus @ l1.T + np.log(pi)[None, :]        # (N, T)
            m = logp.max(1, keepdims=True); r = np.exp(logp - m); s = r.sum(1, keepdims=True)
            ll = float((m[:, 0] + np.log(s[:, 0])).sum()); r /= s
            pi = r.mean(0)
            theta = (r.T @ plus + 0.5) / (r.T @ obs + 1.0)                   # Laplace-smoothed
            if ll - ll_old < tol:
                break
            ll_old = ll
        if best is None or ll > best[0]:
            best = (ll, pi, theta, r)
    return best


def select_trend_classes(P: np.ndarray, T_max: int = 8, n_init: int = 10, seed: int = 0):
    """BIC over T = 1..T_max (free parameters T*K + T - 1, data points = number
    of specified symbols). Returns dict with the chosen T, per-T loglik and BIC,
    and the modal pattern of each class (sign(theta - 1/2))."""
    n_obs = int((P != 0).sum()); K = P.shape[1]
    out = []
    for T in range(1, T_max + 1):
        ll, pi, theta, r = em_trends(P, T, n_init=n_init, seed=seed)
        bic = -2 * ll + (T * K + T - 1) * np.log(n_obs)
        out.append(dict(T=T, loglik=ll, bic=bic, pi=pi, theta=theta, resp=r))
    best = min(out, key=lambda d: d["bic"])
    trends = np.where(best["theta"] >= 0.5, 1, -1).astype(int)
    return dict(T=best["T"], trends=trends, pi=best["pi"], theta=best["theta"], resp=best["resp"],
                table=[(d["T"], d["loglik"], d["bic"]) for d in out])
