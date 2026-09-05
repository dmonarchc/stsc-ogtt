"""Sensitivity of the type count to the resolution eps and the occupancy floor
N_min (heatmap), and ablation of the distance D_s^1 (value term only,
difference term only, both, and the ratio w_0/w_1).

    python analysis/18_sensitivity.py
writes results/sensitivity_eps_nmin.csv and results/ablation_distance.csv;
21_figure_sensitivity.py draws the figure from them.
"""
from __future__ import annotations
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, DT, load_cohort
from stsclust.trends import TrendTypeClustering
from sklearn.metrics import adjusted_rand_score as ari

EPS = (0.05, 0.075, 0.10, 0.125, 0.15, 0.20)
NMIN = (5, 10, 15, 20, 25, 30, 40, 60)
W = {"(1,0)": (1, 0), "(0,1)": (0, 1), "(1,1)": (1, 1), "(4,1)": (4, 1), "(2,1)": (2, 1), "(1,2)": (1, 2), "(1,4)": (1, 4)}


def fit(X, eps, n_min, w=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TrendTypeClustering(k=1, n_min=n_min, B=50, dt=DT, seed=0, normalize=True, eps=eps, w=w).fit(X)


def main():
    G, I, _ = load_cohort()
    rows, abl = [], []
    for VAR, X in (("G", G), ("I", I)):
        for eps in EPS:
            for n_min in NMIN:
                m = fit(X, eps, n_min)
                rows.append(dict(variable=VAR, eps=eps, n_min=n_min, g=int(m.n_types_), g_full=len(m.full_trends_),
                                 mode_share=float((m.g_distribution_ == m.n_types_).mean()), stability=float(m.stability_[0]),
                                 coverage=float((m.labels_ >= 0).mean())))
                print(rows[-1], flush=True)
        ref = fit(X, 0.10, 15)
        for name, w in W.items():
            m = fit(X, 0.10, 15, w=np.array(w, float))
            ok = (ref.labels_ >= 0) & (m.labels_ >= 0)
            abl.append(dict(variable=VAR, w=name, g=int(m.n_types_), stability=float(m.stability_[0]),
                            coverage=float((m.labels_ >= 0).mean()), ari_vs_ref=float(ari(ref.labels_[ok], m.labels_[ok])),
                            changed_pct=float(100 * (ref.labels_[ok] != m.labels_[ok]).mean()) if name != "(1,1)" else 0.0))
            print(abl[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "sensitivity_eps_nmin.csv"), index=False)
    da = pd.DataFrame(abl); da.to_csv(os.path.join(OUT, "ablation_distance.csv"), index=False)
    # the labels of (1,1) and the ablations are label-permuted between runs, so
    # changed_pct is only meaningful after matching; recompute from ARI in the text.
    # The figure of these two files is drawn by 21_figure_sensitivity.py.
    print(da.to_string(index=False))


if __name__ == "__main__":
    main()

