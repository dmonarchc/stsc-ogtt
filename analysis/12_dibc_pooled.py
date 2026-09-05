"""DIB-C on the pooled cohort, for the sentence in Sec. VI / App. E that
compares its group count and stability with ours.

Uses benchmarks/dibc.py in its replicate-free adaptation (alpha = 0.05,
minor-cluster threshold = the n_min of the reference cell), scored exactly as
the class-conditional battery in attic/analysis/scripts/stage3_dibc.py:
stability is the mean pairwise ARI over B = 50 subsamples at phi = 0.8, seed 0;
magnitude loading is the eta^2 of the per-curve mean level; trend coherence is
the first-difference sign agreement of 02_baselines.py.

    python 12_dibc_pooled.py

Writes results/dibc_pooled.json.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, POOLED_G, POOLED_I
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
from dibc import dibc
from sklearn.metrics import adjusted_rand_score as ari, adjusted_mutual_info_score as ami

ALPHA, B, PHI, SEED = 0.05, 50, 0.8, 0


def eta2(v, lab):
    lab = np.asarray(lab); ok = lab >= 0
    v = np.asarray(v, float)[ok]; lab = lab[ok]
    m = v.mean()
    return float(sum((lab == c).sum() * (v[lab == c].mean() - m) ** 2
                     for c in np.unique(lab)) / ((v - m) ** 2).sum())


def trend_coherence(X, lab):
    S = np.sign(np.diff(X, axis=1)); lab = np.asarray(lab); out = []
    for c in np.unique(lab[lab >= 0]):
        s = S[lab == c]
        if len(s) < 2: continue
        out.append(np.mean([max(np.mean(s[:, j] == v) for v in (-1, 0, 1)) for j in range(s.shape[1])]))
    return float(np.mean(out))


def stability(X, alpha, min_size, seed=SEED, B=B, phi=PHI):
    """Verbatim from stage3_dibc.py: refit per subsample, pairwise ARI on the overlap."""
    rng = np.random.default_rng(seed)
    N = len(X); n_sub = int(phi * N); reps = []
    for _ in range(B):
        idx = np.sort(rng.choice(N, n_sub, replace=False))
        reps.append((idx, dibc(X[idx], alpha=alpha, min_size=min_size)))
    aris = []
    for a in range(B):
        for b in range(a + 1, B):
            ia, la = reps[a]; ib, lb = reps[b]
            _, ca, cb = np.intersect1d(ia, ib, return_indices=True)
            aris.append(ari(la[ca], lb[cb]))
    return float(np.mean(aris)), float(np.std(aris))


def main():
    G, I, _ = load_cohort()
    out = {"alpha": ALPHA, "B": B, "phi": PHI, "seed": SEED, "variables": {}}
    for var, X, dials in (("G", G, POOLED_G), ("I", I, POOLED_I)):
        _wt = [x for x in json.load(open(os.path.join(OUT, f"waveform_types_{var}.json"))) if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
        ours = np.array(_wt["labels"])   # the waveform types of the paper (31_)
        ok = ours >= 0
        n_min = dials["n_min"]
        lab = dibc(X, alpha=ALPHA, min_size=n_min)
        sizes = np.bincount(lab)
        s_mean, s_std = stability(X, ALPHA, n_min)
        rec = dict(
            n_min=n_min, g=int(len(sizes)),
            sizes=sorted(sizes.tolist(), reverse=True),
            largest_share=float(sizes.max() / len(lab)),
            stsc_g=int(len(np.unique(ours[ok]))),
            ari_vs_stsc=float(ari(ours[ok], lab[ok])),
            ami_vs_stsc=float(ami(ours[ok], lab[ok])),
            eta2_magnitude=eta2(X.mean(1), lab),
            trend_coherence=trend_coherence(X, lab),
            stability_mean=s_mean, stability_std=s_std,
            alpha_sensitivity={str(a): dict(g=int(len(np.unique(l := dibc(X, alpha=a, min_size=n_min)))),
                                            largest_share=float(np.bincount(l).max() / len(l)))
                               for a in (0.01, 0.05, 0.10, 0.20)},
            n_min_sensitivity={str(m): int(len(np.unique(dibc(X, alpha=ALPHA, min_size=m))))
                               for m in (10, 13, 15, 20)},
            labels=lab.tolist(),
        )
        out["variables"][var] = rec
        print(f"{var}: DIB-C g={rec['g']} (largest {rec['largest_share']:.2f}), ours g={rec['stsc_g']}, "
              f"ARI {rec['ari_vs_stsc']:.3f} AMI {rec['ami_vs_stsc']:.3f}, eta2 {rec['eta2_magnitude']:.3f}, "
              f"coherence {rec['trend_coherence']:.3f}, stability {s_mean:.3f} ± {s_std:.3f}")
        print("   alpha ->", {a: v["g"] for a, v in rec["alpha_sensitivity"].items()},
              " n_min ->", rec["n_min_sensitivity"])
    with open(os.path.join(OUT, "dibc_pooled.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("written:", os.path.join(OUT, "dibc_pooled.json"))


if __name__ == "__main__":
    main()

