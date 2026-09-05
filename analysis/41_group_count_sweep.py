"""Exploratory: how do the benchmark methods' own metrics evolve with g?

Table III / Figure_2G/I hand every baseline the matched count (g=7 glucose,
g=8 insulin) and score it on RMSE, stability, eta^2, largest share and sign
mismatch (33_visual_benchmark.py). 11_own_granularity.py separately lets
each method pick its own g via its own internal rule (silhouette,
Calinski-Harabasz, or BIC) and reports only the composition at that one
selected g.

Neither shows the CURVE: how each of those metrics moves as g is swept, and
where each method's own internal criterion would place it on that curve.
This script does that, method by method, g = 2..20, for both variables. It
reuses the exact reconstruction/stability/eta^2/mismatch machinery of
33_visual_benchmark.py (same folds, same bootstrap scheme, same waveform-
space reconstruction regardless of clustering representation) so the g=7/8
points here should reproduce Table III's numbers as a sanity check.

This is NOT proposed to go into the manuscript. It is exploratory: it
answers "if we let each baseline search over g, what would it find, and how
does that compare to matched count and to our own pipeline's count" -- the
question the author asked after reading how Figure_2G/I was built.

Compute note: to keep runtime reasonable this uses B=20 bootstrap replicates
(vs. 30 in the matched-count benchmark) and KMeans n_init=5 (vs. 10); both
are noted in the output JSON. Every method is still refit from scratch at
every g, with no caching across g.

Writes:
    results/group_count_sweep_G.json, results/group_count_sweep_I.json
    results/group_count_sweep_G.csv,  results/group_count_sweep_I.csv
    Figures/group_count_sweep_G.pdf/.png, Figures/group_count_sweep_I.pdf/.png

    python 41_group_count_sweep.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, clinically_normal
from stsclust.trends import waveform, realizable_trends, trend_cover, assign_types
from stsclust import trend_patterns, sobolev_distance_matrix
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_score, calinski_harabasz_score

EPS = 0.1
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
GRID = list(range(2, 21))       # g = 2 .. 20
B_STAB = 20                     # bootstrap replicates for stability (33_ uses 30)
N_INIT_KM = 5                   # KMeans restarts (33_ uses 10)

# the reference-pipeline's own count and its matched-count Table III numbers,
# for a fixed comparison point on every panel.
#
# These used to be hardcoded here (transcribed by hand from Table III) and
# copy-pasted into 44_/45_ as well, so a data refresh moved every curve on
# these panels while the "ours" X marker silently kept the OLD cohort's
# values. They now come from results/group_count_ours_point.json, written by
# 40a_ours_reference_point.py -- run that first.
def _load_ours():
    p = os.path.join(OUT, "group_count_ours_point.json")
    if not os.path.exists(p):
        raise SystemExit(
            "results/group_count_ours_point.json is missing -- run 40a_ours_reference_point.py first "
            "(it needs 31_waveform_types.py and 33_visual_benchmark.py to have run).")
    return {v: d for v, d in json.load(open(p)).items() if not v.startswith("_")}


OURS = _load_ours()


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
    return (min(out), max(out)) if out else (0.0, 0.0)


def eta2_level(G, lab):
    ok = lab >= 0; m = G[ok].mean(1); l = lab[ok]; mu = m.mean()
    denom = ((m - mu) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(sum((l == c).sum() * (m[l == c].mean() - mu) ** 2 for c in np.unique(l)) / denom)


def kmed(Dm, g, rng, iters=30):
    meds = rng.choice(len(Dm), g, replace=False)
    for _ in range(iters):
        l = np.argmin(Dm[:, meds], axis=1)
        new = np.array([(lambda ii: ii[np.argmin(Dm[np.ix_(ii, ii)].sum(1))])(np.flatnonzero(l == c))
                        if (l == c).any() else meds[c] for c in range(g)])
        if np.array_equal(new, meds):
            break
        meds = new
    return np.argmin(Dm[:, meds], axis=1)


def sweep_variable(VAR, G, WG, normal):
    N = len(G)
    Gz = (G - G.mean(1, keepdims=True)) / np.maximum(G.std(1, keepdims=True), 1e-9)
    Gd = np.diff(G, 1)
    DW = sobolev_distance_matrix(WG, k=1, dt=30.0)
    full = np.arange(N)
    x0 = G[:, :1]; Aamp = np.abs(G - x0).max(1, keepdims=True)
    folds = np.array_split(np.random.default_rng(0).permutation(N), 5)
    rng0 = np.random.default_rng(0)
    subs = [np.sort(rng0.choice(N, int(0.8 * N), replace=False)) for _ in range(B_STAB)]

    # (name, fitter(F,g,rs)->labels, representation used for internal-criterion + silhouette, internal-rule)
    specs = [
        ("k-means raw", lambda F, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(G[F]),
         lambda F: G[F], "silhouette"),
        ("k-means z-scored", lambda F, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(Gz[F]),
         lambda F: Gz[F], "silhouette"),
        ("k-means differences", lambda F, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(Gd[F]),
         lambda F: Gd[F], "silhouette"),
        ("k-means waveform", lambda F, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(WG[F]),
         lambda F: WG[F], "silhouette"),
        ("GMM waveform", lambda F, g, rs: GaussianMixture(g, random_state=rs, n_init=3).fit(WG[F]).predict(WG[F]),
         lambda F: WG[F], "bic"),
        ("Ward waveform", lambda F, g, rs: AgglomerativeClustering(g).fit_predict(WG[F]),
         lambda F: WG[F], "silhouette"),
        ("k-medoids D_s(w)", lambda F, g, rs: kmed(DW[np.ix_(F, F)], g, np.random.default_rng(rs)),
         lambda F: None, None),   # no cheap Euclidean internal criterion for a precomputed metric embedding
    ]

    rows = []
    t_start = time.time()
    for name, fit, repr_fn, rule in specs:
        for g in GRID:
            lab = fit(full, g, 0)
            ok = lab >= 0
            if ok.sum() < g:  # degenerate fit (empty clusters), skip
                continue
            # internal criterion, on the SAME data/representation the method itself clusters on
            crit = None
            if rule == "silhouette":
                crit = float(silhouette_score(repr_fn(full), lab))
            elif rule == "bic":
                crit = float(-GaussianMixture(g, random_state=0, n_init=3).fit(WG).bic(WG))  # higher-is-better

            # out-of-sample reconstruction, 5-fold, always via waveform-space templates (33_'s convention)
            sse = 0.0
            for f in range(5):
                te = folds[f]; tr = np.setdiff1d(full, te)
                la_tr = fit(tr, g, 100 + f)
                cs = np.unique(la_tr[la_tr >= 0])
                if len(cs) == 0:
                    sse = np.nan; break
                templ = np.array([WG[tr][la_tr == c].mean(0) for c in cs])
                la_te = np.argmin(((WG[te][:, None, :] - templ[None]) ** 2).mean(2), axis=1)
                sse += ((G[te] - (x0[te] + Aamp[te] * templ[la_te])) ** 2).sum()
            rmse = float(np.sqrt(sse / N)) if not np.isnan(sse) else None

            # bootstrap stability: pairwise ARI over B_STAB refits on 80% subsamples
            reps = [(idx, fit(idx, g, 1000 + b)) for b, idx in enumerate(subs)]
            a = []
            for i in range(B_STAB):
                for j in range(i + 1, B_STAB):
                    c, ci, cj = np.intersect1d(reps[i][0], reps[j][0], return_indices=True)
                    if len(c) > 1:
                        a.append(ari(reps[i][1][ci], reps[j][1][cj]))
            stab = float(np.mean(a)) if a else None

            cmin, cmax = contradiction_interval(WG, lab)
            rows.append(dict(
                variable=VAR, method=name, g_requested=g, g_realized=int(len(np.unique(lab[ok]))),
                coverage=round(float(ok.mean()), 3),
                rmse_oos=round(rmse, 3) if rmse is not None else None,
                stability=round(stab, 3) if stab is not None else None,
                eta2_level=round(eta2_level(G, lab), 3),
                largest_pct=round(100 * max((lab == c).sum() for c in np.unique(lab[ok])) / N, 1),
                mismatch_min_pct=round(100 * cmin, 1), mismatch_max_pct=round(100 * cmax, 1),
                internal_rule=rule, internal_criterion=round(crit, 4) if crit is not None else None,
            ))
        print(f"  {VAR} / {name}: done ({time.time() - t_start:.0f}s elapsed)", file=sys.stderr)
    return rows


# fixed method -> color-cycle-position order, shared with 42_group_count_penalty.py, so the
# same method gets the same color across every companion figure regardless of a CSV's row order.
# k-medoids D_s(w) is deliberately excluded from every plot (2026-08-24, author's call): it
# directly minimizes D_s^k(w), so on the three D_s^k(w)-scored panels in 42_/43_ (silhouette,
# pseudo-F, gap) its position is close to tautological rather than an independent result, the
# same reason k-means-raw's old native-representation gap score wasn't a fair result either. The
# raw numbers are still in the CSVs (results/group_count_sweep_*_full.csv) for the record; only
# the figures drop it, everywhere, for a clean, uncluttered read.
CANONICAL_METHODS = ["k-means raw", "k-means z-scored", "k-means differences", "k-means waveform",
                      "GMM waveform", "Ward waveform"]


def plot_variable(VAR, df, outpath_stub):
    metrics = [("rmse_oos", "5-fold OOS RMSE"), ("stability", "bootstrap ARI stability"),
               ("eta2_level", "eta^2 (level loading)"), ("largest_pct", "largest group, % of cohort"),
               ("internal_criterion", "internal criterion, min-max normalized per method\n"
                                      "(silhouette in [-1,1] vs. BIC in the thousands are not comparable raw)")]
    methods = [m for m in CANONICAL_METHODS if m in df["method"].unique()]
    fig, ax = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), sharex=True)
    for m, (col, title) in enumerate(metrics):
        a = ax[m]
        for name in methods:
            d = df[df.method == name].sort_values("g_requested")
            if not d[col].notna().any():
                continue
            y = d[col]
            if col == "internal_criterion":
                sub = d.dropna(subset=[col])
                lo, hi = sub[col].min(), sub[col].max()
                y = (d[col] - lo) / (hi - lo) if hi > lo else d[col] * 0
            a.plot(d.g_requested, y, marker=".", lw=1.2, ms=4, label=name)
            if col == "internal_criterion":
                sub = d.dropna(subset=[col])
                if len(sub):
                    i = sub[col].idxmax()
                    yi = 1.0 if hi > lo else 0.0
                    a.scatter([sub.loc[i, "g_requested"]], [yi], marker="^", s=60,
                              color=a.lines[-1].get_color(), zorder=5, edgecolor="k", linewidths=0.6)
        a.axvline(OURS[VAR]["g"], color="k", ls="--", lw=1, alpha=0.6)
        if col in OURS[VAR]:
            a.scatter([OURS[VAR]["g"]], [OURS[VAR][col]], marker="X", s=140, color="k", zorder=6,
                      label="ours (STSC waveform types)" if m == 0 else None)
        a.set_title(title, fontsize=9); a.set_xlabel("g (groups requested)")
        a.set_xticks(GRID[::2])
    ax[0].set_ylabel(VAR)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{'glucose' if VAR == 'G' else 'insulin'}: benchmark metrics vs. requested group count g "
                 f"(dashed vline = our own g; X = our own pipeline's value at that g; no X on the internal-"
                 f"criterion panel, since our pipeline has no comparable within/between score to plot); "
                 f"^ marks each method's own internal-criterion peak", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(outpath_stub + ".pdf", bbox_inches="tight")
    fig.savefig(outpath_stub + ".png", dpi=120, bbox_inches="tight")


def main():
    G, I, _ = load_cohort(); normal = clinically_normal(G, I)
    WG, WI = waveform(G), waveform(I)
    all_rows = []
    for VAR, X, WX in (("G", G, WG), ("I", I, WI)):
        print(f"=== sweeping {VAR} ===", file=sys.stderr)
        rows = sweep_variable(VAR, X, WX, normal)
        all_rows += rows
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(OUT, f"group_count_sweep_{VAR}.csv"), index=False)
        with open(os.path.join(OUT, f"group_count_sweep_{VAR}.json"), "w") as f:
            json.dump(dict(grid=GRID, B_stability=B_STAB, kmeans_n_init=N_INIT_KM,
                            ours_matched_count=OURS[VAR], rows=rows), f, indent=2, default=float)
        plot_variable(VAR, df, os.path.join(FIG, f"group_count_sweep_{VAR}"))
        print(f"wrote results/group_count_sweep_{VAR}.{{json,csv}}, Figures/group_count_sweep_{VAR}.{{pdf,png}}")
    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    main()
