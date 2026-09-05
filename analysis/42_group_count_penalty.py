"""Exploratory follow-on to 41_group_count_sweep.py: metrics that CAN push
back against adding more groups, requested after the sweep showed that
RMSE/eta^2/largest-share improve with g almost by construction (more
templates can only fit at least as well; that's not evidence about g).

Adds three families of metric, joined to 41's output by (variable, method,
g_requested):

1. Penalized reconstruction (BIC/AIC-style). Each of the g waveform
   templates has d=4 free coordinates (w_0=0 always by construction of
   waveform(), Sec. sec:factorization, so it carries no information and is
   excluded). p = g*4. Scored on the IN-SAMPLE reconstruction SSE (full-data
   fit, not the 5-fold OOS SSE 41_ uses -- BIC/AIC are defined against a
   fitted-model deviance, not a cross-validated one, so this deliberately
   does not reuse 41_'s rmse_oos):
       bic_recon = N*ln(SSE/N) + p*ln(N)
       aic_recon = N*ln(SSE/N) + 2*p
   Lower is better; unlike RMSE alone these can and do turn back up once
   extra groups stop paying for their parameter cost.

2. D_s^k(w)-based silhouette and pseudo-F (the distance-matrix
   generalization of Calinski-Harabasz, i.e. the PERMANOVA/Anderson-2001
   pseudo-F: SST and SSW computed from pairwise D_s^k(w)^2 via the standard
   sum-of-squares identity, so it needs no Euclidean centroid). Applied to
   EVERY method's partition using the SAME distance matrix D_s^k(w) that
   the paper's own pipeline uses -- not each method's native representation.
   This is the point the author asked for: a raw-curve k-means partition
   that looks fine in raw-curve terms can still be scored as poor once
   re-read through a metric that penalizes trend/shape mismatch.

3. The gap statistic (Tibshirani, Walther & Hastie 2001): for each method,
   B_GAP=8 reference datasets are drawn uniformly over the per-feature
   bounding box of that method's own representation (or, for k-medoids, of
   the waveform, feeding a fresh D_s^k(w) reference distance matrix), the
   same method is refit on each reference at the same g, and
       Gap(g) = mean_b[ln W_g(reference_b)] - ln W_g(real)
   is reported with its simulation-error band s_g. W_g is the pooled
   within-cluster dispersion (k-means SSE-to-centroid for the Euclidean
   representations; the precomputed-distance identity sum_r (1/2n_r)
   sum_{i,j in r} d_ij^2 for k-medoids). A method with no real structure at
   a given g looks just as good on a uniform reference, so Gap(g) is flat or
   falling; real structure produces a rise.

None of this changes 41_'s already-delivered RMSE/stability numbers; this
script only adds columns, joined by (variable, method, g_requested), and
regenerates the combined figure. Reference fits use fewer restarts than the
real fits (documented below) purely for speed; the real per-(method,g) fit
uses the same settings as 41_ so the two files join on genuinely comparable
labels.

Writes:
    results/group_count_penalty_G.json, results/group_count_penalty_I.json
    results/group_count_sweep_G_full.csv, results/group_count_sweep_I_full.csv
        (= 41_'s columns + this script's columns, joined)
    Figures/group_count_penalty_G.pdf/.png, Figures/group_count_penalty_I.pdf/.png

    python 42_group_count_penalty.py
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
from stsclust.trends import waveform
from stsclust import sobolev_distance_matrix
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

FIG = os.path.join(ROOT, "figures")
GRID = list(range(2, 21))
N_INIT_KM = 5          # matches 41_'s real-fit setting
N_INIT_KM_REF = 3      # cheaper, for the gap statistic's null references only
B_GAP = 8
D_TEMPLATE = 4          # free coordinates per waveform template (w_0 = 0 always)
rng_global = np.random.default_rng(0)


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


def euclid_Wg(X, lab):
    total = 0.0
    for c in np.unique(lab[lab >= 0]):
        Xc = X[lab == c]
        if len(Xc) > 0:
            total += float(((Xc - Xc.mean(0)) ** 2).sum())
    return total


def precomputed_Wg(D, lab):
    total = 0.0
    for c in np.unique(lab[lab >= 0]):
        idx = np.flatnonzero(lab == c)
        if len(idx) > 1:
            total += float((D[np.ix_(idx, idx)] ** 2).sum() / (2 * len(idx)))
    return total


def pseudo_F(D, lab):
    """Distance-based Calinski-Harabasz generalization (Anderson 2001 pseudo-F)."""
    ok = lab >= 0
    idxall = np.flatnonzero(ok)
    labs = lab[idxall]
    g = len(np.unique(labs)); n = len(idxall)
    if g < 2 or g >= n:
        return None
    Dall = D[np.ix_(idxall, idxall)]
    sst = float((Dall ** 2).sum() / (2 * n))
    ssw = precomputed_Wg(Dall, labs)
    ssb = sst - ssw
    if ssw <= 0 or n - g <= 0:
        return None
    return (ssb / (g - 1)) / (ssw / (n - g))


def gap_statistic_euclid(X, fitter, g, B):
    """X: real feature matrix. fitter(Xin, g, rs) -> labels. Uniform-box references."""
    lab_real = fitter(X, g, 0)
    w_real = euclid_Wg(X, lab_real)
    lo, hi = X.min(0), X.max(0)
    logs = []
    for b in range(B):
        rng = np.random.default_rng(5000 + b)
        Xref = rng.uniform(lo, hi, size=X.shape)
        lab_ref = fitter(Xref, g, 200 + b)
        w_ref = euclid_Wg(Xref, lab_ref)
        if w_ref > 0:
            logs.append(np.log(w_ref))
    if not logs or w_real <= 0:
        return None, None
    logs = np.array(logs)
    gap = float(logs.mean() - np.log(w_real))
    sk = float(logs.std() * np.sqrt(1 + 1 / B))
    return gap, sk


def gap_statistic_precomputed(D_real, lab_real, ref_D_list, g, B):
    w_real = precomputed_Wg(D_real, lab_real)
    logs = []
    for b, D_ref in enumerate(ref_D_list):
        lab_ref = kmed(D_ref, g, np.random.default_rng(300 + b))
        w_ref = precomputed_Wg(D_ref, lab_ref)
        if w_ref > 0:
            logs.append(np.log(w_ref))
    if not logs or w_real <= 0:
        return None, None
    logs = np.array(logs)
    gap = float(logs.mean() - np.log(w_real))
    sk = float(logs.std() * np.sqrt(1 + 1 / B))
    return gap, sk


def run_variable(VAR, G, WG):
    N = len(G)
    Gz = (G - G.mean(1, keepdims=True)) / np.maximum(G.std(1, keepdims=True), 1e-9)
    Gd = np.diff(G, 1)
    DW = sobolev_distance_matrix(WG, k=1, dt=30.0)
    full = np.arange(N)
    x0 = G[:, :1]; Aamp = np.abs(G - x0).max(1, keepdims=True)

    specs = [
        ("k-means raw", lambda F, g, rs, ni=N_INIT_KM: KMeans(g, n_init=ni, random_state=rs).fit_predict(F if F.ndim == 2 else G[F]),
         "euclid", lambda idx: G[idx] if idx is not None else G),
        ("k-means z-scored", lambda F, g, rs, ni=N_INIT_KM: KMeans(g, n_init=ni, random_state=rs).fit_predict(F if F.ndim == 2 else Gz[F]),
         "euclid", lambda idx: Gz[idx] if idx is not None else Gz),
        ("k-means differences", lambda F, g, rs, ni=N_INIT_KM: KMeans(g, n_init=ni, random_state=rs).fit_predict(F if F.ndim == 2 else Gd[F]),
         "euclid", lambda idx: Gd[idx] if idx is not None else Gd),
        ("k-means waveform", lambda F, g, rs, ni=N_INIT_KM: KMeans(g, n_init=ni, random_state=rs).fit_predict(F if F.ndim == 2 else WG[F]),
         "euclid", lambda idx: WG[idx] if idx is not None else WG),
        ("GMM waveform", lambda F, g, rs: GaussianMixture(g, random_state=rs, n_init=3).fit(F if F.ndim == 2 else WG[F]).predict(F if F.ndim == 2 else WG[F]),
         "euclid", lambda idx: WG[idx] if idx is not None else WG),
        ("Ward waveform", lambda F, g, rs: AgglomerativeClustering(g).fit_predict(F if F.ndim == 2 else WG[F]),
         "euclid", lambda idx: WG[idx] if idx is not None else WG),
        ("k-medoids D_s(w)", None,   # unused: the g-loop and gap-statistic branches call kmed()/DW directly for "precomputed"
         "precomputed", None),
    ]

    rows = []
    t0 = time.time()
    for name, fit, kind, repr_fn in specs:
        # pre-draw B_GAP reference datasets ONCE per method (reused across every g)
        if kind == "euclid":
            X = repr_fn(None)
            lo, hi = X.min(0), X.max(0)
            refs = [np.random.default_rng(5000 + b).uniform(lo, hi, size=X.shape) for b in range(B_GAP)]
        else:
            lo, hi = WG.min(0), WG.max(0)
            refs_W = [np.random.default_rng(5000 + b).uniform(lo, hi, size=WG.shape) for b in range(B_GAP)]
            refs = [sobolev_distance_matrix(w, k=1, dt=30.0) for w in refs_W]

        for g in GRID:
            if kind == "euclid":
                lab = fit(full, g, 0)
            else:
                lab = kmed(DW, g, np.random.default_rng(0))
            ok = lab >= 0
            if ok.sum() < g:
                continue

            # 1. in-sample penalized reconstruction (always via waveform-space template, matching 33_/41_)
            cs = np.unique(lab[ok])
            templ = np.array([WG[lab == c].mean(0) for c in cs])
            remap = {c: i for i, c in enumerate(cs)}
            li = np.array([remap[c] if c in remap else -1 for c in lab])
            sse_in = float(((G - (x0 + Aamp * templ[np.clip(li, 0, None)])) ** 2)[ok].sum())
            p = len(cs) * D_TEMPLATE   # realized cluster count, not requested g (guards against empty clusters)
            bic_recon = N * np.log(sse_in / N) + p * np.log(N)
            aic_recon = N * np.log(sse_in / N) + 2 * p

            # 2. D_s^k(w)-based silhouette and pseudo-F, on every method's own labels
            sil_dsk = None
            try:
                if 2 <= g < ok.sum():
                    sil_dsk = float(silhouette_score(DW[np.ix_(np.flatnonzero(ok), np.flatnonzero(ok))],
                                                       lab[ok], metric="precomputed"))
            except Exception:
                pass
            pf_dsk = pseudo_F(DW, lab)

            # 3. gap statistic
            if kind == "euclid":
                Xg = repr_fn(None)
                w_real = euclid_Wg(Xg, lab)
                logs = []
                for b, Xref in enumerate(refs):
                    lab_ref = fit(Xref, g, 200 + b) if name != "GMM waveform" else \
                        GaussianMixture(g, random_state=200 + b, n_init=2).fit(Xref).predict(Xref)
                    w_ref = euclid_Wg(Xref, lab_ref)
                    if w_ref > 0:
                        logs.append(np.log(w_ref))
            else:
                w_real = precomputed_Wg(DW, lab)
                logs = []
                for b, D_ref in enumerate(refs):
                    lab_ref = kmed(D_ref, g, np.random.default_rng(300 + b))
                    w_ref = precomputed_Wg(D_ref, lab_ref)
                    if w_ref > 0:
                        logs.append(np.log(w_ref))
            if logs and w_real > 0:
                logs_a = np.array(logs)
                gap = float(logs_a.mean() - np.log(w_real))
                sk = float(logs_a.std() * np.sqrt(1 + 1 / B_GAP))
            else:
                gap, sk = None, None

            rows.append(dict(
                variable=VAR, method=name, g_requested=g,
                sse_insample=round(sse_in, 1), bic_recon=round(bic_recon, 2), aic_recon=round(aic_recon, 2),
                silhouette_Dsk=round(sil_dsk, 4) if sil_dsk is not None else None,
                pseudoF_Dsk=round(pf_dsk, 2) if pf_dsk is not None else None,
                gap=round(gap, 4) if gap is not None else None,
                gap_sk=round(sk, 4) if sk is not None else None,
            ))
        print(f"  {VAR} / {name}: done ({time.time() - t0:.0f}s elapsed)", file=sys.stderr)
    return rows


# must match 41_group_count_sweep.py's CANONICAL_METHODS exactly, so the same method gets the
# same color in both figures regardless of a CSV's (e.g. post-merge) row order. k-medoids D_s(w)
# is deliberately excluded (see 41_'s comment): it directly optimizes D_s^k(w), so its position
# on the three D_s^k(w)-scored panels here is close to tautological, not an independent result.
CANONICAL_METHODS = ["k-means raw", "k-means z-scored", "k-means differences", "k-means waveform",
                      "GMM waveform", "Ward waveform"]


def plot_variable(VAR, dfull, outstub, ours_g, ours_point=None):
    metrics = [("bic_recon", "BIC-penalized reconstruction\n(lower better)"),
               ("silhouette_Dsk", "silhouette under $D_s^k(w)$"),
               ("pseudoF_Dsk", "pseudo-F (CH) under $D_s^k(w)$"),
               ("gap", "gap statistic (higher better)")]
    methods = [m for m in CANONICAL_METHODS if m in dfull["method"].unique()]
    fig, ax = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 4.2), sharex=True)
    for m, (col, title) in enumerate(metrics):
        a = ax[m]
        for name in methods:
            d = dfull[dfull.method == name].sort_values("g_requested")
            if not d[col].notna().any():
                continue
            a.plot(d.g_requested, d[col], marker=".", lw=1.2, ms=4, label=name)
            if col == "gap":
                sk = d["gap_sk"].values
                a.fill_between(d.g_requested, d[col] - sk, d[col] + sk, alpha=0.08, color=a.lines[-1].get_color())
        a.axvline(ours_g, color="k", ls="--", lw=1, alpha=0.6)
        if ours_point is not None and col in ours_point:
            a.scatter([ours_g], [ours_point[col]], marker="X", s=140, color="k", zorder=6,
                      label="ours (STSC waveform types)" if m == 0 else None)
        a.set_title(title, fontsize=9); a.set_xlabel("g (groups requested)")
        a.set_xticks(GRID[::2])
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{'glucose' if VAR == 'G' else 'insulin'}: metrics that can penalize g "
                 f"(dashed vline = our own g; X = our own pipeline's value at that g); "
                 f"shaded band = gap statistic simulation error",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(outstub + ".pdf", bbox_inches="tight")
    fig.savefig(outstub + ".png", dpi=120, bbox_inches="tight")


def main():
    G, I, _ = load_cohort()
    WG, WI = waveform(G), waveform(I)
    # was hardcoded {"G": 7, "I": 8} -- the same class of bug as the "ours" marker itself:
    # this sets the dashed line and the marker's X POSITION, so a refresh that changes the
    # type count would move the curves and leave the marker at 7/8. Read it from the JSON.
    _op = os.path.join(OUT, "group_count_ours_point.json")
    if not os.path.exists(_op):
        raise SystemExit("results/group_count_ours_point.json is missing -- run 40a_ours_reference_point.py first.")
    ours_g = {v: d["g_ours"] for v, d in json.load(open(_op)).items() if not v.startswith("_")}
    for VAR, X, WX in (("G", G, WG), ("I", I, WI)):
        print(f"=== penalty metrics: {VAR} ===", file=sys.stderr)
        rows = run_variable(VAR, X, WX)
        dnew = pd.DataFrame(rows)
        dprev = pd.read_csv(os.path.join(OUT, f"group_count_sweep_{VAR}.csv"))
        dfull = dprev.merge(dnew, on=["variable", "method", "g_requested"], how="outer")
        dfull.to_csv(os.path.join(OUT, f"group_count_sweep_{VAR}_full.csv"), index=False)
        with open(os.path.join(OUT, f"group_count_penalty_{VAR}.json"), "w") as f:
            json.dump(dict(grid=GRID, B_GAP=B_GAP, d_template=D_TEMPLATE, rows=rows), f, indent=2, default=float)
        ours_point_path = os.path.join(OUT, "group_count_ours_point.json")
        ours_point = json.load(open(ours_point_path))[VAR] if os.path.exists(ours_point_path) else None
        plot_variable(VAR, dnew, os.path.join(FIG, f"group_count_penalty_{VAR}"), ours_g[VAR], ours_point)
        print(f"wrote results/group_count_sweep_{VAR}_full.csv, results/group_count_penalty_{VAR}.json, "
              f"Figures/group_count_penalty_{VAR}.{{pdf,png}}")


if __name__ == "__main__":
    main()
