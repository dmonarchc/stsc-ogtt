"""Visual atlases: our G and I waveform types, and the benchmark methods' families.

Figure 1 (atlas_GI_types): 4 x K panels. Row 1 raw glucose curves per type
(normal blue, abnormal red, class means bold), row 2 the unit waveforms,
rows 3-4 the same for insulin. Types ordered by normal share.

Figure 2 (benchmark_atlases_<var>): one row per method (ours first), one
column per family (largest family first), raw curves colored by class with
mean trends per class. Run for glucose and insulin.

Table (benchmark_summary): per method: g, coverage, out-of-sample
reconstruction RMSE from (family, A, x0) over 5 folds, bootstrap stability
(B=B_BENCH=50, phi=0.8, refit per subsample), level loading eta^2, largest family
share, and the per-family sign-contradiction share reported as an interval
[min, max] over families (a member contradicts when its gated waveform
pattern at eps=0.1 opposes the family consensus at any position).

    python 09_visual_benchmark.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, clinically_normal, ts_methods, B_BENCH
from stsclust.trends import waveform, realizable_trends, trend_cover, assign_types
from stsclust import trend_patterns, sobolev_distance_matrix
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ari

EPS = 0.1
T5 = [0, 30, 60, 90, 120]
FIG = os.path.join(ROOT, "figures")


def gated(Wm):
    P = np.sign(np.diff(Wm, axis=-1)); P[np.abs(np.diff(Wm, axis=-1)) < EPS] = 0
    return P.astype(int)


def contradiction_interval(W, lab):
    out = []
    for c in np.unique(lab[lab >= 0]):
        idx = np.flatnonzero(lab == c)
        cons = gated(W[idx].mean(0))
        P = gated(W[idx])
        out.append(float(np.mean([(p * cons == -1).any() for p in P])))
    return min(out), max(out)


def eta2_level(G, lab):
    ok = lab >= 0; m = G[ok].mean(1); l = lab[ok]; mu = m.mean()
    return float(sum((l == c).sum() * (m[l == c].mean() - mu) ** 2 for c in np.unique(l)) / ((m - mu) ** 2).sum())


def fit_ours_G(W, tr):
    P = trend_patterns(W[tr], k=1, thresholds=[np.full(4, EPS)])
    T = realizable_trends(5, 1)
    D = sobolev_distance_matrix(W[tr], k=1, dt=30.0)
    chosen, _, C = trend_cover(P, T, 15)
    lab, active, _ = assign_types(D, C, chosen, 15)
    templ = np.array([W[tr][lab == l].mean(0) for l in range(len(active))])
    return templ, [T[t] for t in active]


def assign_ours(W, te, templ, pats):
    P = trend_patterns(W[te], k=1, thresholds=[np.full(4, EPS)])
    out = np.zeros(len(te), int)
    for i, p in enumerate(P):
        comp = [j for j, c in enumerate(pats) if not np.any(p * c == -1)] or list(range(len(pats)))
        out[i] = comp[int(np.argmin([((W[te][i] - templ[j]) ** 2).mean() for j in comp]))]
    return out


def main():
    G, I, _ = load_cohort(); normal = clinically_normal(G, I)
    WG, WI = waveform(G), waveform(I)
    N = len(G)

    # ---------------- figure 1: our G and I atlases ------------------------
    labs = {}
    for var in ("G", "I"):
        d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
        r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
        labs[var] = (np.array(r["labels"]), r["types"], float(r["stability"]))
    K = max(len(labs["G"][1]), len(labs["I"][1]))
    fig, ax = plt.subplots(4, K, figsize=(2.2 * K, 9.0))
    for block, (var, X, W, ylab, ylim) in enumerate((("G", G, WG, "G [mg/dL]", (50, 300)), ("I", I, WI, "I [µU/mL]", (0, 300)))):
        lab, types = labs[var][0], labs[var][1]
        order = np.argsort([t["h"] for t in types])
        for col in range(K):
            araw, awave = ax[2 * block, col], ax[2 * block + 1, col]
            if col >= len(types):
                araw.axis("off"); awave.axis("off"); continue
            l = order[col]; tt = types[l]
            idx = np.flatnonzero(lab == l); iN = idx[normal[idx]]; iA = idx[~normal[idx]]
            for x in iA: araw.plot(T5, X[x], color="C3", lw=0.3, alpha=0.2)
            for x in iN: araw.plot(T5, X[x], color="C0", lw=0.3, alpha=0.2)
            if len(iN): araw.plot(T5, X[iN].mean(0), color="C0", lw=2)
            if len(iA): araw.plot(T5, X[iA].mean(0), color="C3", lw=2)
            araw.set_ylim(*ylim); araw.set_xticks(T5)
            araw.set_title(f"{tt['trend']}  n={tt['n']}, h={tt['h']:.2f}", fontsize=8)
            for x in idx: awave.plot(T5, W[x], color="0.65", lw=0.3, alpha=0.25)
            awave.plot(T5, W[idx].mean(0), color="k", lw=2)
            awave.set_ylim(-1.1, 1.1); awave.set_xticks(T5)
            if col == 0:
                araw.set_ylabel(ylab); awave.set_ylabel(f"waveform {var}")
    fig.suptitle("Waveform types of the pooled cohort (k=1, eps=0.1): glucose (top) and insulin (bottom); normal blue, abnormal red", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "atlas_GI_types.pdf")); fig.savefig(os.path.join(FIG, "atlas_GI_types.png"), dpi=110)

    # ---------------- benchmark methods ------------------------------------
    all_rows = []
    for VAR, X, WX, ylim in (("G", G, WG, (50, 300)), ("I", I, WI, (0, 300))):
        all_rows += benchmark(VAR, X, WX, ylim, normal, labs[VAR])
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT, "benchmark_summary.csv"), index=False)
    print(df.to_string(index=False))


def benchmark(VAR, G, WG, ylim, normal, labpair):
    N = len(G)
    Gz = (G - G.mean(1, keepdims=True)) / np.maximum(G.std(1, keepdims=True), 1e-9)
    Gd = np.diff(G, 1)
    DW = sobolev_distance_matrix(WG, k=1, dt=30.0)

    def kmed(Dm, g, rng, iters=30):
        meds = rng.choice(len(Dm), g, replace=False)
        for _ in range(iters):
            l = np.argmin(Dm[:, meds], axis=1)
            new = np.array([(lambda ii: ii[np.argmin(Dm[np.ix_(ii, ii)].sum(1))])(np.flatnonzero(l == c)) if (l == c).any() else meds[c] for c in range(g)])
            if np.array_equal(new, meds): break
            meds = new
        return np.argmin(Dm[:, meds], axis=1)

    ours_lab = labpair[0]
    g = int(len(labpair[1]))
    methods = {
        "STSC waveform types": None,
        "k-means raw (own k=2)": lambda F, rs: KMeans(2, n_init=10, random_state=rs).fit_predict(G[F]),
        "k-means raw": lambda F, rs: KMeans(g, n_init=10, random_state=rs).fit_predict(G[F]),
        "k-means z-scored": lambda F, rs: KMeans(g, n_init=10, random_state=rs).fit_predict(Gz[F]),
        "k-means differences": lambda F, rs: KMeans(g, n_init=10, random_state=rs).fit_predict(Gd[F]),
        "k-means waveform": lambda F, rs: KMeans(g, n_init=10, random_state=rs).fit_predict(WG[F]),
        "GMM waveform": lambda F, rs: GaussianMixture(g, random_state=rs, n_init=3).fit(WG[F]).predict(WG[F]),
        "Ward waveform": lambda F, rs: AgglomerativeClustering(g).fit_predict(WG[F]),
        "k-medoids D_s(w)": lambda F, rs: kmed(DW[np.ix_(F, F)], g, np.random.default_rng(rs)),
    }
    methods.update(ts_methods(WG, g))
    full = np.arange(N)
    rows, atlases = [], {}
    rng = np.random.default_rng(0)
    subs = [np.sort(rng.choice(N, int(0.8 * N), replace=False)) for _ in range(B_BENCH)]
    folds = np.array_split(np.random.default_rng(0).permutation(N), 5)
    x0 = G[:, :1]; Aamp = np.abs(G - x0).max(1, keepdims=True)
    for name, fn in methods.items():
        if fn is None:
            lab = ours_lab.copy(); stab = labpair[2]  # pipeline's own (B=50)
            sse = 0.0
            for f in range(5):
                te = folds[f]; tr = np.setdiff1d(full, te)
                templ, pats = fit_ours_G(WG, tr); la = assign_ours(WG, te, templ, pats)
                sse += ((G[te] - (x0[te] + Aamp[te] * templ[la])) ** 2).sum()
        else:
            lab = fn(full, 0)
            reps = [(idx, fn(idx, b)) for b, idx in enumerate(subs)]
            a = []
            for i in range(B_BENCH):
                for j in range(i + 1, B_BENCH):
                    c, ci, cj = np.intersect1d(reps[i][0], reps[j][0], return_indices=True)
                    a.append(ari(reps[i][1][ci], reps[j][1][cj]))
            stab = float(np.mean(a))
            sse = 0.0
            for f in range(5):
                te = folds[f]; tr = np.setdiff1d(full, te)
                la_tr = fn(tr, 100 + f)
                templ = np.array([WG[tr][la_tr == c].mean(0) for c in np.unique(la_tr)])
                # assign held-out to nearest template in waveform space
                la_te = np.argmin(((WG[te][:, None, :] - templ[None]) ** 2).mean(2), axis=1)
                sse += ((G[te] - (x0[te] + Aamp[te] * templ[la_te])) ** 2).sum()
        ok = lab >= 0
        cmin, cmax = contradiction_interval(WG, lab)
        rows.append(dict(variable=VAR, method=name, g=int(len(np.unique(lab[ok]))), coverage=round(float(ok.mean()), 3),
                         rmse_oos=round(float(np.sqrt(sse / N)) / np.sqrt(5) * np.sqrt(5), 2) if True else None,
                         stability=round(stab, 3), eta2_level=round(eta2_level(G, lab), 3),
                         largest_pct=round(100 * max((lab == c).sum() for c in np.unique(lab[ok])) / N, 1),
                         sign_mismatch_pct=f"[{100*cmin:.0f}, {100*cmax:.0f}]"))
        rows[-1]["rmse_oos"] = round(float(np.sqrt(sse / N)), 2)
        atlases[name] = lab
    # ---------------- figure 2: benchmark atlases --------------------------
    nrows = len(atlases)
    fig, ax = plt.subplots(nrows, g, figsize=(2.1 * g, 1.9 * nrows))
    for row, (name, lab) in enumerate(atlases.items()):
        fams = np.unique(lab[lab >= 0])
        h = {c: normal[lab == c].mean() for c in fams}
        order = sorted(fams, key=lambda c: -(lab == c).sum())
        for col in range(g):
            a = ax[row, col]
            if col >= len(order):
                a.axis("off"); continue
            c = order[col]; idx = np.flatnonzero(lab == c); iN = idx[normal[idx]]; iA = idx[~normal[idx]]
            for x in iA: a.plot(T5, G[x], color="C3", lw=0.25, alpha=0.18)
            for x in iN: a.plot(T5, G[x], color="C0", lw=0.25, alpha=0.18)
            if len(iN): a.plot(T5, G[iN].mean(0), color="C0", lw=1.8)
            if len(iA): a.plot(T5, G[iA].mean(0), color="C3", lw=1.8)
            a.set_ylim(*ylim); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"n={len(idx)}, h={h[c]:.2f}", fontsize=7)
            if col == 0:
                a.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
    var_name = "glucose" if VAR == "G" else "insulin"
    fig.suptitle(f"Benchmark atlases on the pooled {var_name} cohort (largest family first; normal blue, abnormal red)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"benchmark_atlases_{VAR}.pdf")); fig.savefig(os.path.join(FIG, f"benchmark_atlases_{VAR}.png"), dpi=110)
    return rows


if __name__ == "__main__":
    main()

