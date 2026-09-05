"""Reconstruction error given the partition: deterministic, no folds.

Each curve is reconstructed from the mean waveform of the group it belongs to,

    xhat_i = x_i0 + A_i * wbar_{c_i},   wbar_c = mean of w_j over group c,

so there is no held-out set, no assignment step and no seed. Reports, per
method and variable, the per-timepoint profile, the error per informative
timepoint, the level and slope terms of the residual in physical units, and
the same residual read under D_s^1 (raw and waveform).

Our method leaves unassigned the curves compatible with none of the selected
patterns; those are excluded from its sums and from its N, which is the only
asymmetry with the benchmarked rows.

    python 07_reconstruction_insample.py
writes results/reconstruction_insample.csv
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_cohort, ts_methods
from stsclust.trends import waveform
from stsclust.distance import scaled_differences, order_scales
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
DT = 30.0


def alphas(X, dt=DT):
    d = [D / dt ** i for i, D in enumerate(scaled_differences(X, 1))]
    s = order_scales(d)
    a = np.zeros(2); a[s > 0] = 1.0 / s[s > 0]
    return a


def terms(R, alpha, dt=DT):
    t0 = np.sqrt(np.mean(R ** 2, 1))
    t1 = np.sqrt(np.mean((np.diff(R, 1) / dt) ** 2, 1))
    return alpha[0] * t0, alpha[1] * t1


rows = []
G, I, _ = load_cohort()
for VAR, X in (("G", G), ("I", I)):
    W = waveform(X); N = len(X)
    rec = [x for x in json.load(open(os.path.join(OUT, f"waveform_types_{VAR}.json")))
           if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    g = len(rec["types"])
    Xz = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-9)
    Xd = np.diff(X, 1)
    x0 = X[:, :1]; A = np.abs(X - x0).max(1, keepdims=True)
    a_raw, a_wav = alphas(X), alphas(W)
    labs = {"no grouping": np.zeros(N, int),
            "STSC waveform types": np.array(rec["labels"]),
            "k-means raw": KMeans(g, n_init=10, random_state=0).fit_predict(X),
            "k-means z-scored": KMeans(g, n_init=10, random_state=0).fit_predict(Xz),
            "k-means differences": KMeans(g, n_init=10, random_state=0).fit_predict(Xd),
            "k-means waveform": KMeans(g, n_init=10, random_state=0).fit_predict(W),
            "GMM waveform": GaussianMixture(g, random_state=0, n_init=3).fit(W).predict(W),
            "Ward waveform": AgglomerativeClustering(g).fit_predict(W)}
    labs.update({name: fn(np.arange(N), 0) for name, fn in ts_methods(W, g).items()})
    for name, lab in labs.items():
        keep = lab >= 0; n = int(keep.sum())
        T = np.array([W[lab == c].mean(0) for c in np.unique(lab[keep])])
        idx = {c: k for k, c in enumerate(np.unique(lab[keep]))}
        L = np.array([idx[c] for c in lab[keep]])
        R = X[keep] - (x0[keep] + A[keep] * T[L])
        RW = W[keep] - T[L]
        prof = np.sqrt((R ** 2).mean(0))
        lvl, slp = terms(R, a_raw); wl, ws = terms(RW, a_wav)
        rows.append(dict(variable=VAR, method=name, n=n,
                         rmse=round(float(np.sqrt((R ** 2).sum() / (4 * n))), 2),
                         rmse_curve=round(float(np.sqrt((R ** 2).sum() / n)), 2),
                         t0=round(float(prof[0]), 4), t30=round(float(prof[1]), 2),
                         t60=round(float(prof[2]), 2), t90=round(float(prof[3]), 2),
                         t120=round(float(prof[4]), 2),
                         lvl_raw=round(float(np.sqrt((R ** 2).mean(1)).mean()), 2),
                         slp_raw=round(float(np.sqrt(((np.diff(R, 1) / DT) ** 2).mean(1)).mean()), 4),
                         D_raw=round(float((lvl + slp).mean()), 3),
                         D_wave=round(float((wl + ws).mean()), 3)))
        print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "reconstruction_insample.csv"), index=False)
print("wrote results/reconstruction_insample.csv")

