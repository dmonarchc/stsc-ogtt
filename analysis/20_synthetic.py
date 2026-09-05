"""Synthetic excursions with a known trend pattern.

Every curve leaves a basal level after the perturbation and tries to return to
it inside the protocol window; the measuring window is fixed at 0-120 min and
sampled on n equally spaced points. The planted type of a curve is the sign
pattern of its noise-free first differences on that grid, i.e. the vocabulary
the method reads. Level x_0 and amplitude A are resampled from the glucose
cohort so the noise, given in mg/dL, has the same relative size as in the data.

Sweeps the number of points n, the noise sigma and the sample size N, and
reports the agreement (ARI) of the recovered types with the planted ones, the
coverage, the recovered and planted counts, and k-means on the waveform at the
planted count as a reference.

    python analysis/20_synthetic.py
writes results/synthetic_benchmark.csv and Figures_Final/Figure_S_synthetic.{pdf,png}.
"""
from __future__ import annotations
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort
from stsclust.trends import TrendTypeClustering, waveform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FIG = os.path.join(ROOT, "Figures_Final")
EPS, NMIN, T_END = 0.10, 15, 120.0
NPTS = (5, 7, 9, 13)
SIGMA = (0.0, 4.0, 8.0, 16.0)
NSAMP = (300, 1283)
SEEDS = (0, 1, 2)


def excursion(t, tp, a, beta, tp2, b):
    """Rise to a peak at tp and return toward the basal level, with an optional
    second phase (weight beta, peak tp2); shapes are gamma-like impulse responses."""
    f = (t / tp) ** a * np.exp(a * (1 - t / tp))
    if beta > 0:
        f = f + beta * (t / tp2) ** b * np.exp(b * (1 - t / tp2))
    return f


def sample(N, n, sigma, rng, x0_pool, A_pool):
    t = np.linspace(0.0, T_END, n)
    late = rng.uniform(size=N) < 0.12         # peak beyond the window: still rising at 120
    tp = np.where(late, rng.uniform(100.0, 170.0, N), rng.uniform(15.0, 95.0, N))
    a = rng.uniform(1.0, 2.5, N)              # width of the excursion; the rise starts at once, as after a glucose load
    beta = np.where(rng.uniform(size=N) < 0.55, rng.uniform(0.3, 1.2, N), 0.0)  # second phase: biphasic, late rebound
    tp2 = np.maximum(tp + 25.0, rng.uniform(70.0, 135.0, N))
    b = rng.uniform(4.0, 14.0, N)
    F = np.stack([excursion(t, tp[i], a[i], beta[i], tp2[i], b[i]) for i in range(N)])
    F = F / np.abs(F).max(1, keepdims=True)
    j = rng.integers(0, len(x0_pool), N)
    X = x0_pool[j, None] + A_pool[j, None] * F
    truth = np.sign(np.diff(X, axis=1)).astype(int)
    key = {tuple(r): k for k, r in enumerate(sorted({tuple(r) for r in truth}))}
    y = np.array([key[tuple(r)] for r in truth])
    Xn = X + rng.normal(0.0, sigma, X.shape)
    return Xn, y, t


def main():
    G, _, _ = load_cohort()
    x0_pool, A_pool = G[:, 0], np.abs(G - G[:, :1]).max(1)
    rows = []
    for n in NPTS:
        for N in NSAMP:
            for sigma in SIGMA:
                for seed in SEEDS:
                    rng = np.random.default_rng(1000 * seed + 10 * n + int(sigma))
                    X, y, t = sample(N, n, sigma, rng, x0_pool, A_pool)
                    counts = np.bincount(y)
                    g_planted = int((counts >= NMIN).sum())
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            m = TrendTypeClustering(k=1, n_min=NMIN, B=50, dt=t[1] - t[0], seed=seed, normalize=True, eps=EPS).fit(X)
                        lab, g_rec, share, stab = m.labels_, int(m.n_types_), float((m.g_distribution_ == m.n_types_).mean()), float(m.stability_[0])
                    except ValueError:   # no pattern reaches the occupancy floor: no types at all
                        lab, g_rec, share, stab = np.full(N, -1), 0, np.nan, np.nan
                    ok = lab >= 0
                    W = waveform(X)
                    km = KMeans(max(g_planted, 2), n_init=10, random_state=seed).fit_predict(W)
                    rows.append(dict(n=n, N=N, sigma=sigma, seed=seed, realizable=2 ** (n - 1), populated=int(len(counts)),
                                     planted=g_planted, largest_planted_pct=float(100 * counts.max() / N),
                                     recovered=g_rec, mode_share=share,
                                     coverage=float(ok.mean()), ari_ours=float(ari(y[ok], lab[ok])) if ok.sum() > 1 else np.nan,
                                     ari_kmeans=float(ari(y, km)), stability=stab))
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "synthetic_benchmark.csv"), index=False)
    plot(df)


def plot(df):
    """House style: 180 mm, 8 pt, no panel titles; each panel's legend below it and in a separate file."""
    import figstyle as fs
    fs.use()
    s = df.groupby(["n", "N", "sigma"]).mean(numeric_only=True).reset_index()
    print(s.round(3).to_string())
    fig, ax = plt.subplots(1, 3, figsize=(fs.FULL_WIDTH, 78 * fs.MM), gridspec_kw=dict(wspace=0.42))
    legends = []
    # a. agreement with the planted types against noise, n = 5
    H, L = [], []
    # sample size is encoded twice, by dash and by marker fill, so it survives the legend handle
    for N, ls, mfc in ((1283, "-", None), (300, (0, (4, 1.6)), "white")):
        d = s[(s.n == 5) & (s.N == N)]
        h1, = ax[0].plot(d.sigma, d.ari_ours, "k", ls=ls, marker="o", lw=1.6, mfc=mfc or "k")
        H.append(h1); L.append(f"ours, $N={N}$")
        h2, = ax[0].plot(d.sigma, d.ari_kmeans, color="#2a6fb5", ls=ls, marker="s", mfc=mfc or "#2a6fb5")
        H.append(h2); L.append(f"$k$-means, $N={N}$")
    ax[0].set_xlabel(r"noise $\sigma$ [mg/dL]"); ax[0].set_ylabel("ARI to the planted types"); ax[0].set_ylim(0, 1.02)
    legends.append((H, L, 1))
    # b. counts against n, sigma = 8, N = 1283
    d = s[(s.sigma == 8.0) & (s.N == 1283)]
    H, L = [], []
    for col, c, mk, lab in (("realizable", "0.78", "^", "realizable at $k=1$, $2^{n-1}$"),
                            ("populated", "0.55", "d", "populated by the sample"),
                            ("planted", "0.30", "s", r"populated above $N_{\min}$"),
                            ("recovered", "k", "o", "recovered by ours")):
        h, = ax[1].semilogy(d.n, d[col], color=c, marker=mk, lw=1.6 if col == "recovered" else 1.0)
        H.append(h); L.append(lab)
    ax[1].set_xlabel("points per curve $n$"); ax[1].set_ylabel("number of patterns"); ax[1].set_xticks(NPTS)
    legends.append((H, L, 1))
    # c. agreement and coverage against n; every curve here is ours, so colour is free for the noise level
    H, L = [], []
    for sigma, c in ((4.0, "#e0a06a"), (8.0, "#c2571a"), (16.0, "#7a3410")):
        d = s[(s.sigma == sigma) & (s.N == 1283)]
        h1, = ax[2].plot(d.n, d.ari_ours, color=c, marker="o"); H.append(h1); L.append(rf"ARI, $\sigma={sigma:g}$ mg/dL")
        h2, = ax[2].plot(d.n, d.coverage, color=c, ls=":", marker="x"); H.append(h2); L.append(rf"coverage, $\sigma={sigma:g}$ mg/dL")
    ax[2].set_xlabel("points per curve $n$"); ax[2].set_ylabel("ARI, coverage"); ax[2].set_ylim(0, 1.02); ax[2].set_xticks(NPTS)
    legends.append((H, L, 1))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.46)
    for a, l, (H, L, nc) in zip(ax, "abc", legends):
        bb = a.get_position()
        fig.text(bb.x0 - 0.055, bb.y1 + 0.01, l, fontweight="bold", fontsize=fs.FONT + 1, va="bottom", ha="left")
        fig.legend(H, L, loc="upper center", ncol=nc, bbox_to_anchor=((bb.x0 + bb.x1) / 2, bb.y0 - 0.26 * bb.height),
                   bbox_transform=fig.transFigure, handlelength=1.8, columnspacing=0.8, handletextpad=0.4, labelspacing=0.3)
        fs.save_legend(H, L, os.path.join(FIG, f"Figure_S_synthetic_legend_{l}.pdf"), ncol=1)
    fs.save(fig, os.path.join(FIG, "Figure_S_synthetic"))


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(os.path.join(OUT, "synthetic_benchmark.csv")))
    else:
        main()

