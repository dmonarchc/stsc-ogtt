"""Measurement noise and the trend encoding.

Adds noise to every point of every curve (glucose: additive, sigma in mg/dL;
insulin: proportional, coefficient of variation), then (a) re-encodes and
re-assigns the noisy curves to the reference types kept fixed, and (b) refits
the whole algorithm. Reports label retention and ARI against the reference
labels, by quartile of the excursion amplitude A, and the refitted count.

    python analysis/19_noise_injection.py
writes results/noise_injection.csv and results/noise_injection_refit.csv.
"""
from __future__ import annotations
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, DT, load_cohort
from stsclust.trends import TrendTypeClustering, waveform, compatible, absolute_thresholds
from stsclust.gate import trend_patterns
from stsclust.distance import scaled_differences
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.cluster import KMeans

EPS, NMIN, R_FIX, R_REFIT = 0.10, 15, 50, 20
SIG = {"G": (0.0, 2.0, 4.0, 8.0, 16.0), "I": (0.0, 0.05, 0.10, 0.20, 0.30)}


def fit(X, seed=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TrendTypeClustering(k=1, n_min=NMIN, B=50, dt=DT, seed=seed, normalize=True, eps=EPS).fit(X)


def dist_to_medoids(Wn, Wm, alpha, p=2.0):
    """D_s^1 between every noisy waveform and every reference medoid waveform,
    with the reference scales alpha (computed once on the clean cohort)."""
    dn = [d / DT**i for i, d in enumerate(scaled_differences(Wn, 1))]
    dm = [d / DT**i for i, d in enumerate(scaled_differences(Wm, 1))]
    D = np.zeros((len(Wn), len(Wm)))
    for i in range(2):
        if alpha[i] == 0:
            continue
        blk = dn[i][:, None, :] - dm[i][None, :, :]
        D += alpha[i] * np.mean(np.abs(blk) ** p, axis=2) ** (1 / p)
    return D


def reassign(Xn, trends, Wm, alpha):
    Wn = waveform(Xn)
    P = trend_patterns(Wn, k=1, thresholds=absolute_thresholds(Xn.shape[1], 1, EPS))
    C = np.stack([compatible(P, c) for c in trends], 1)
    D = dist_to_medoids(Wn, Wm, alpha)
    D[~C] = np.inf
    lab = np.where(np.isfinite(D).any(1), D.argmin(1), -1)
    return lab


def main():
    G, I, _ = load_cohort()
    rows, refit = [], []
    for VAR, X in (("G", G), ("I", I)):
        m0 = fit(X)
        L0, trends, Wm, alpha = m0.labels_, m0.trends_, waveform(X)[m0.medoids_], m0.alpha_
        A = np.abs(X - X[:, :1]).max(1)
        quart = np.digitize(A, np.percentile(A, [25, 50, 75]))
        # sanity: re-assigning the clean curves to the fixed types reproduces the reference labels
        L_clean = reassign(X, trends, Wm, alpha)
        ok = (L0 >= 0) & (L_clean >= 0)
        print(VAR, "clean re-assignment agrees with the plurality labels:", round(float((L_clean[ok] == L0[ok]).mean()), 3),
              "ARI", round(ari(L0[ok], L_clean[ok]), 3), flush=True)
        Lc = L_clean   # fixed-type part is measured against the clean deterministic assignment
        # reference: k-means on the clean waveform at the same count; noisy curves go to the nearest clean centroid
        km = KMeans(len(trends), n_init=10, random_state=0).fit(waveform(X)); Kc = km.labels_
        rng = np.random.default_rng(1)
        for sig in SIG[VAR]:
            for r in range(R_FIX):
                noise = rng.normal(0, 1, X.shape) * (sig if VAR == "G" else sig * X)
                Ln = reassign(X + noise, trends, Wm, alpha)
                Kn = km.predict(waveform(X + noise))
                for q in range(5):
                    sel = (quart == q) if q < 4 else np.ones(len(X), bool)
                    both = sel & (Lc >= 0)
                    rows.append(dict(variable=VAR, sigma=sig, draw=r, quartile=q + 1 if q < 4 else 0, n=int(both.sum()),
                                     retained=float((Ln[both] == Lc[both]).mean()), residual=float((Ln[sel] < 0).mean()),
                                     ari=float(ari(Lc[both & (Ln >= 0)], Ln[both & (Ln >= 0)])) if (both & (Ln >= 0)).sum() > 1 else np.nan,
                                     retained_kmeans=float((Kn[sel] == Kc[sel]).mean()), ari_kmeans=float(ari(Kc[sel], Kn[sel])),
                                     A_min=float(A[sel].min()), A_max=float(A[sel].max())))
            for r in range(R_REFIT):
                noise = rng.normal(0, 1, X.shape) * (sig if VAR == "G" else sig * X)
                m = fit(X + noise, seed=r)
                ok = (L0 >= 0) & (m.labels_ >= 0)
                Kr = KMeans(len(trends), n_init=10, random_state=r).fit_predict(waveform(X + noise))
                refit.append(dict(variable=VAR, sigma=sig, draw=r, g=int(m.n_types_), mode_share=float((m.g_distribution_ == m.n_types_).mean()),
                                  stability=float(m.stability_[0]), coverage=float((m.labels_ >= 0).mean()), ari_vs_ref=float(ari(L0[ok], m.labels_[ok])),
                                  ari_kmeans_refit=float(ari(Kc, Kr))))
            d = pd.DataFrame([x for x in rows if x["variable"] == VAR and x["sigma"] == sig and x["quartile"] == 0])
            e = pd.DataFrame([x for x in refit if x["variable"] == VAR and x["sigma"] == sig])
            print(VAR, "sigma", sig, "retained", round(d.retained.mean(), 3), "ARI(fixed)", round(d.ari.mean(), 3),
                  "| kmeans retained", round(d.retained_kmeans.mean(), 3), "ARI", round(d.ari_kmeans.mean(), 3),
                  "| refit g", e.g.value_counts().to_dict(), "ARI(refit)", round(e.ari_vs_ref.mean(), 3), "kmeans refit ARI", round(e.ari_kmeans_refit.mean(), 3), flush=True)
        # identifiability: A*eps/sigma > 1 (glucose at 16 mg/dL; insulin at CV 0.2 on the median level)
        if VAR == "G":
            print("G share with A*eps >= 16 mg/dL:", round(float((A * EPS >= 16).mean()), 3), "  >= 8:", round(float((A * EPS >= 8).mean()), 3))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "noise_injection.csv"), index=False)
    pd.DataFrame(refit).to_csv(os.path.join(OUT, "noise_injection_refit.csv"), index=False)


if __name__ == "__main__":
    main()

