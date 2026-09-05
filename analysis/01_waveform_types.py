"""Waveform types at absolute resolution: x = x_0 + A w, types on w.

Every record is factored into level x_0, amplitude A = max|x - x_0| and a
unit waveform w. Trend types are found on w with an ABSOLUTE gate eps
(fraction of the excursion per 30-min step; order m scaled by
sqrt(C(2m,m)/2)), wildcard compatibility, greedy cover and metric assignment
under D_s^k(w); the Monte Carlo of stsclust.trends gives the count, its
replicate support, the stability and the residual. Amplitude and level are
reported per type as physical severity coordinates.

    python 01_waveform_types.py [--variable G] [--seeds 0 1 2 3]

Writes results/waveform_types_<variable>.json (+ _table.csv).
"""
from __future__ import annotations
import os, sys, json, argparse, itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari, adjusted_mutual_info_score as ami
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_cohort, clinically_normal, DT
from stsclust.trends import TrendTypeClustering

EPS = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3)
K = (1, 2)


def phasic(X, thr=4.5):
    out = np.zeros(len(X), int)
    for i, x in enumerate(X):
        fell = False
        for j in range(1, len(x)):
            if x[j] < x[j - 1]: fell = True
            elif fell and x[j] - x[j - 1] >= thr: out[i] = 1; break
    return out


def fmt(c, n1=4):
    return "".join('+' if s > 0 else '-' for s in c[:n1]) + ("|" + "".join('+' if s > 0 else '-' for s in c[n1:]) if len(c) > n1 else "")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variable", default="G"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--n_min", type=int, default=15)
    a = ap.parse_args()
    G, I, _ = load_cohort(); normal = clinically_normal(G, I)
    X = G if a.variable == "G" else I
    R_peak, R_ph = X.argmax(1), phasic(X)
    _ref = os.path.join(OUT, f"labels_{a.variable}.npy")   # labels of an earlier pipeline; optional, not part of the paper
    ref = np.load(_ref) if os.path.exists(_ref) else np.full(len(X), -1)
    rows = []
    for k, eps, seed in itertools.product(K, EPS, a.seeds):
        m = TrendTypeClustering(k=k, n_min=a.n_min, B=50, dt=DT, seed=seed, normalize=True, eps=eps).fit(X)
        lab = m.labels_; ok = lab >= 0; A = m.amplitude_; L = m.level_
        types = []
        for l in range(m.n_types_):
            idx = np.flatnonzero(lab == l)
            types.append(dict(trend=fmt(m.trends_[l], X.shape[1] - 1), n=int(len(idx)), h=float(normal[idx].mean()),
                              rho_amp=float(spearmanr(A[idx], normal[idx])[0]) if len(idx) > 5 else None,
                              rho_level=float(spearmanr(L[idx], normal[idx])[0]) if len(idx) > 5 else None,
                              amp_median=float(np.median(A[idx])), level_median=float(np.median(L[idx]))))
        both = ok & (ref >= 0)
        rec = dict(k=k, eps=eps, n_min=a.n_min, seed=seed, g=int(m.n_types_), mode_share=float((m.g_distribution_ == m.n_types_).mean()),
                   g_draws=np.bincount(m.g_distribution_).tolist(), stability=float(m.stability_[0]), stability_sd=float(m.stability_[1]),
                   coverage=float(ok.mean()), residual_p50=int((m.residual_frequency_ > 0.5).sum()),
                   largest_share=float(max((lab == l).sum() for l in range(m.n_types_)) / len(X)), smallest=int(min((lab == l).sum() for l in range(m.n_types_))),
                   ami_peak=float(ami(R_peak[ok], lab[ok])), ami_phasic=float(ami(R_ph[ok], lab[ok])), ari_vs_reference=float(ari(ref[both], lab[both])) if both.sum() > 1 else None,
                   h_min=float(min(t["h"] for t in types)), h_max=float(max(t["h"] for t in types)),
                   types=types, labels=lab.tolist(), p_residual=m.residual_frequency_.tolist())
        rows.append(rec)
        print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rec.items() if kk in ("k", "eps", "seed", "g", "mode_share", "stability", "coverage", "residual_p50", "largest_share", "smallest", "ami_peak", "ami_phasic", "h_min", "h_max")}, flush=True)
        if seed == a.seeds[0]:
            print("    ", [(t["trend"], t["n"], round(t["h"], 2), round(t["rho_amp"], 2) if t["rho_amp"] is not None else None) for t in types], flush=True)
    json.dump(rows, open(os.path.join(OUT, f"waveform_types_{a.variable}.json"), "w"))
    pd.DataFrame([{kk: v for kk, v in r.items() if kk not in ("labels", "p_residual", "types", "g_draws")} | {"types": "; ".join(f"{t['trend']} n={t['n']} h={t['h']:.2f}" for t in r["types"])} for r in rows]).round(3).to_csv(os.path.join(OUT, f"waveform_types_{a.variable}_table.csv"), index=False)


if __name__ == "__main__":
    main()

