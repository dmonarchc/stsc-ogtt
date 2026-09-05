"""Stages 1-3 of the STSC pipeline, mirroring the manuscript Sec. IV exactly:
deterministic given the data and the replicate RNG streams; type-7 quantiles;
all tie-breaks as specified in the text (and in math_review_log.md R4-R8).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .gate import compatibility_classes, trend_patterns

LAMBDA = 1.5
NMIN_FENCE = 4  # |C| needed before the IQR fence applies (Stage 2)


def _medoid(D: np.ndarray, idx: np.ndarray) -> int:
    """Index (into idx) of the medoid; ties -> smallest index."""
    sums = D[np.ix_(idx, idx)].sum(axis=1)
    return idx[np.argmin(sums)]  # argmin returns first minimum -> smallest index


def _fence(dists: np.ndarray, lam: float = LAMBDA) -> float:
    q1, q3 = np.percentile(dists, [25, 75], method="linear")
    return q3 + lam * (q3 - q1)


def _radius(D: np.ndarray, members: np.ndarray, lam: float = LAMBDA) -> float:
    m = _medoid(D, members)
    d = D[members, m]
    if len(members) >= NMIN_FENCE:
        return _fence(d, lam)
    return d.max()


def symbol_cost_weights(k: int, n: int) -> np.ndarray:
    """Per-position cost weight for the relaxed filter of Stage 2b.

    A gated sign flips more easily at higher difference order: for additive
    noise of variance sigma^2 the induced variance on Delta^m is C(2m,m)
    sigma^2 (Sec. III). A flip at order m is therefore weighted by
    sqrt(C(2,1)/C(2m,m)), so that a first-difference flip costs 1 and a
    second-difference flip costs sqrt(1/3) = 0.577."""
    from math import comb, sqrt
    w = []
    for m in range(1, k + 1):
        w.extend([sqrt(comb(2, 1) / comb(2 * m, m))] * (n - m))
    return np.asarray(w, float)


def symbol_cost(pa: np.ndarray, pb: np.ndarray, w: np.ndarray) -> float:
    """Weighted L1 distance between two gated sign patterns.

    |pi_j - pi'_j| is 1 for a gate-boundary flip (0 <-> +-1) and 2 for a sign
    reversal (+1 <-> -1), so reversals are never cheaper than deadband flips."""
    return float(np.abs(np.asarray(pa, int) - np.asarray(pb, int)) @ w)


def grow_clusters(D: np.ndarray, class_members: list[np.ndarray], rng: np.random.Generator,
                  p_init: float = 25.0, lam: float = LAMBDA, n_min_seed2: int = 10,
                  class_patterns=None, tau: float = 0.0, cost_w=None,
                  mutual: bool = True, patterns=None, assign_tau=None):
    """Stage 1 seeds + Stage 2 seeded growth with fence/re-screen/merge.

    Returns labels (N,), -1 = unassigned/outlier-pool."""
    N = D.shape[0]
    labels = np.full(N, -1)
    clusters: list[list[int]] = []
    cluster_class: list[int] = []
    for ci, members in enumerate(class_members):
        # --- seeds: one uniform draw; second = furthest from first if class large
        seeds = [rng.choice(members)]
        if len(members) >= 2 * n_min_seed2:
            far = members[np.argmax(D[members, seeds[0]])]
            if far != seeds[0]:
                seeds.append(far)
        grown_here = []
        taken = np.zeros(N, bool)
        for s in seeds:
            avail = np.array([x for x in members if not taken[x]])
            if len(avail) == 0:
                continue
            d0 = D[avail, s]
            cluster = list(avail[d0 <= np.percentile(d0, p_init, method="linear")])
            if s not in cluster:
                cluster.append(int(s))
            offered = set(cluster)
            rescreened = False
            while True:
                mC = _medoid(D, np.array(cluster))
                rest = np.array([x for x in avail if x not in offered])
                if len(rest) == 0:
                    break
                order = rest[np.lexsort((rest, D[rest, mC]))]  # distance, then index
                x_next = int(order[0])
                offered.add(x_next)
                if len(cluster) < NMIN_FENCE:
                    cluster.append(x_next)  # provisional admission
                else:
                    d_members = D[np.array(cluster), mC]
                    if D[x_next, mC] <= _fence(d_members, lam):
                        cluster.append(x_next)
                # simultaneous leave-one-out re-screen when threshold first reached
                if len(cluster) >= NMIN_FENCE and not rescreened:
                    rescreened = True
                    keep = []
                    arr = np.array(cluster)
                    for x in cluster:
                        others = arr[arr != x]
                        mo = _medoid(D, others)
                        if D[x, mo] <= _fence(D[others, mo], lam):
                            keep.append(x)
                    cluster = keep
                    if len(cluster) < NMIN_FENCE:
                        rescreened = False  # re-fires when size reached again
            if len(cluster) >= 2:
                grown_here.append(cluster)
                for x in cluster:
                    taken[x] = True
        # --- iterated merge to fixed point (same compatibility class only)
        merged = True
        while merged and len(grown_here) > 1:
            merged = False
            best = None
            for a in range(len(grown_here)):
                for b in range(a + 1, len(grown_here)):
                    ma = _medoid(D, np.array(grown_here[a]))
                    mb = _medoid(D, np.array(grown_here[b]))
                    dab = D[ma, mb]
                    Ra = _radius(D, np.array(grown_here[a]))
                    Rb = _radius(D, np.array(grown_here[b]))
                    if dab <= max(Ra, Rb) and (best is None or dab < best[0]):
                        best = (dab, a, b)  # lexicographic (a,b) via loop order
            if best is not None:
                _, a, b = best
                grown_here[a] = grown_here[a] + grown_here[b]
                del grown_here[b]
                merged = True
        clusters.extend(grown_here)
        cluster_class.extend([ci] * len(grown_here))
    # --- Stage 2b: cross-class merge under a symbolic tolerance ------------
    # tau = 0 leaves this loop inert, since patterns of distinct classes differ,
    # so the pipeline is unchanged by default. For tau > 0 two clusters seeded
    # from different compatibility classes may merge when the metric fence
    # permits it AND their gated patterns are within cost tau of each other.
    if tau > 0.0 and class_patterns is not None and len(clusters) > 1:
        w = cost_w if cost_w is not None else np.ones(len(class_patterns[0]))
        merged = True
        while merged and len(clusters) > 1:
            merged = False
            best = None
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    ca, cb = cluster_class[a], cluster_class[b]
                    if ca != cb and symbol_cost(class_patterns[ca],
                                                class_patterns[cb], w) > tau:
                        continue
                    ma = _medoid(D, np.array(clusters[a]))
                    mb = _medoid(D, np.array(clusters[b]))
                    dab = D[ma, mb]
                    Ra = _radius(D, np.array(clusters[a]), lam)
                    Rb = _radius(D, np.array(clusters[b]), lam)
                    thr = min(Ra, Rb) if mutual else max(Ra, Rb)
                    if dab <= thr and (best is None or dab < best[0]):
                        best = (dab, a, b)
            if best is not None:
                _, a, b = best
                clusters[a] = clusters[a] + clusters[b]
                del clusters[b]
                del cluster_class[b]
                merged = True
    for c, cl in enumerate(clusters):
        labels[np.array(cl)] = c
    # --- final pass: offer the unassigned pool to the grown clusters ---------
    # (series from under-populated compatibility classes are candidates for any
    # cluster, subject to that cluster's fence; rejected by all => flagged -1)
    if clusters:
        meds = [_medoid(D, np.array(cl)) for cl in clusters]
        pool = np.flatnonzero(labels == -1)
        near = [D[x, meds].min() if len(meds) else np.inf for x in pool]
        order = pool[np.lexsort((pool, np.array(near)))]
        symbol_aware = (assign_tau is not None and patterns is not None
                        and class_patterns is not None)
        wv = cost_w if cost_w is not None else None
        for x in order:
            for c in np.argsort([D[x, m] for m in meds], kind="stable"):
                # Stage 2c: a residual may only join a family whose gated pattern
                # its own trend is compatible with. Without this the pass is purely
                # metric and dilutes the families it fills.
                if symbol_aware:
                    pc = class_patterns[cluster_class[c]]
                    ww = wv if wv is not None else np.ones(len(pc))
                    if symbol_cost(patterns[x], pc, ww) > assign_tau:
                        continue
                cl = np.array(clusters[c])
                mC = meds[c]
                d_members = D[cl, mC]
                thr = _fence(d_members) if len(cl) >= NMIN_FENCE else d_members.max()
                if D[x, mC] <= thr:
                    clusters[c] = clusters[c] + [int(x)]
                    labels[x] = c
                    meds[c] = _medoid(D, np.array(clusters[c]))
                    break
    return labels


def stsc_replicate(X, D, k, q, n_min, rng, t=None, p_init=25.0,
                   q_step=20.0, q_max=85.0, tau=0.0, mutual=True, assign_tau=None):
    """One Stage-1+2 replicate with gate escalation: stages 1-2 run on the
    residual pool at progressively coarser gates (q -> min(q+q_step, q_max),
    thresholds recomputed on the pool) until the pool is < n_min or the cap is
    reached. Remaining pool = the replicate's flagged set (-1)."""
    N = D.shape[0]
    labels = np.full(N, -1)
    next_c = 0
    pool = np.arange(N)
    qq = np.asarray(q, dtype=float).ravel()   # scalar or per-order (Sec. III)
    while len(pool) >= max(n_min, 2):
        pats = trend_patterns(X[pool], k=k, q=qq, t=t)
        _, members_rel = compatibility_classes(pats, n_min=n_min)
        if members_rel:
            Dp = D[np.ix_(pool, pool)]
            cpats = [pats[mm[0]] for mm in members_rel]
            lab_p = grow_clusters(Dp, members_rel, rng, p_init=p_init,
                                  class_patterns=cpats, tau=tau,
                                  cost_w=symbol_cost_weights(k, X.shape[1]),
                                  mutual=mutual, patterns=pats,
                                  assign_tau=assign_tau)
            n_new = lab_p.max() + 1 if (lab_p >= 0).any() else 0
            for c in range(n_new):
                labels[pool[lab_p == c]] = next_c + c
            next_c += n_new
            pool = pool[lab_p == -1]
        if np.all(qq >= q_max):
            break
        qq = np.minimum(qq + q_step, q_max)
    return labels


def monte_carlo(X, D, k=2, q=30.0, n_min=10, B=50, phi=0.8, B_min=5,
                t=None, p_init=25.0, seed=0, outlier_threshold=0.5, tau=0.0, mutual=True, assign_tau=None):
    """Stage 3: stratified subsampling, mode-of-g with smallest tie-break, B* medoid
    matching (Hungarian), plurality labels with empty-vote rule, outlier frequencies,
    ARI stability. Returns dict."""
    rng = np.random.default_rng(seed)
    N = D.shape[0]
    n_sub = int(phi * N)
    # stratified coverage: cycle a shuffled deck so every series appears >= B_min times
    subsets = []
    deck = rng.permutation(N)
    pos = 0
    for _ in range(B):
        if pos + n_sub > N:
            deck = rng.permutation(N)
            pos = 0
        subsets.append(np.sort(deck[pos:pos + n_sub]))
        pos += n_sub
    counts = np.bincount(np.concatenate(subsets), minlength=N)
    while counts.min() < B_min:  # top-up replicates covering the rare series
        rare = np.argsort(counts)[:n_sub]
        subsets.append(np.sort(rare))
        counts = np.bincount(np.concatenate(subsets), minlength=N)

    reps = []
    for b, idx in enumerate(subsets):
        lab = stsc_replicate(X[idx], D[np.ix_(idx, idx)], k, q, n_min,
                             np.random.default_rng(seed + 1000 + b), t=t, p_init=p_init,
                             tau=tau, mutual=mutual, assign_tau=assign_tau)
        reps.append((idx, lab))
    gs = np.array([lab.max() + 1 if (lab >= 0).any() else 0 for _, lab in reps])
    vals, cnts = np.unique(gs, return_counts=True)
    g_hat = int(vals[cnts == cnts.max()].min())  # mode, ties -> smallest

    # outlier frequencies
    flagged = np.zeros(N)
    sampled = np.zeros(N)
    for idx, lab in reps:
        sampled[idx] += 1
        flagged[idx[lab == -1]] += 1
    p_out = np.divide(flagged, sampled, out=np.zeros(N), where=sampled > 0)

    # consensus over B*
    Bstar = [(idx, lab) for (idx, lab), g in zip(reps, gs) if g == g_hat]
    consensus = np.full(N, -1)
    if g_hat >= 1 and Bstar:
        def mean_sil(idx, lab):
            if g_hat < 2:
                return 0.0
            from .metrics import silhouette_s
            m = lab >= 0
            if m.sum() < 3 or len(np.unique(lab[m])) < 2:
                return -np.inf
            return silhouette_s(D[np.ix_(idx[m], idx[m])], lab[m])
        ref = 0 if g_hat == 1 else int(np.argmax([mean_sil(i, l) for i, l in Bstar]))
        idx0, lab0 = Bstar[ref]
        med0 = [_medoid(D, idx0[lab0 == c]) for c in range(g_hat)]
        votes = np.zeros((N, g_hat))
        for idx, lab in Bstar:
            meds = [_medoid(D, idx[lab == c]) for c in range(g_hat)]
            cost = D[np.ix_(meds, med0)]
            r, c = linear_sum_assignment(cost)
            remap = dict(zip(r, c))
            for c_local in range(g_hat):
                votes[idx[lab == c_local], remap[c_local]] += 1
        has_vote = votes.sum(axis=1) > 0
        top = votes.max(axis=1, keepdims=True)
        tied = (votes == top) & (top > 0)
        for x in np.flatnonzero(has_vote):
            cands = np.flatnonzero(tied[x])
            consensus[x] = cands[np.argmin([D[x, med0[c]] for c in cands])] if len(cands) > 1 else cands[0]
        # empty-vote rule (R8): nearest consensus medoid unless outlier-frequent
        for x in np.flatnonzero(~has_vote):
            if p_out[x] > outlier_threshold:
                continue
            cmeds = [_medoid(D, np.flatnonzero(consensus == c)) for c in range(g_hat)
                     if (consensus == c).any()]
            if cmeds:
                consensus[x] = int(np.argmin([D[x, m] for m in cmeds]))

    # stability
    aris = []
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            ia, la = reps[a]
            ib, lb = reps[b]
            common, ca, cb = np.intersect1d(ia, ib, return_indices=True)
            ok = (la[ca] >= 0) & (lb[cb] >= 0)
            if ok.sum() >= 2:
                pa, pb = la[ca][ok], lb[cb][ok]
                if len(np.unique(pa)) == 1 and len(np.unique(pb)) == 1:
                    aris.append(1.0 if len(np.unique(pa)) == len(np.unique(pb)) else 0.0)
                else:
                    aris.append(adjusted_rand_score(pa, pb))
    stability = (float(np.mean(aris)), float(np.std(aris))) if aris else (np.nan, np.nan)
    return dict(g=g_hat, g_draws=gs, labels=consensus, p_outlier=p_out,
                stability=stability, n_replicates=len(reps))
