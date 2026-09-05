"""Audit of the sign-mismatch column of the matched-count benchmark.

Table I reports, per method, the per-family share of members whose gated
waveform pattern (eps = 0.1) opposes the family consensus at any position,
summarised as [min, max] over families. Ours reads [0, 0]. This script asks
what that number depends on and whether it is a fair yardstick for the others.

Five checks, all on the same full-cohort partitions Table I uses:

  A. summary form. [min, max] over families vs. the pooled cohort share, with
     the size of the family that supplies the max.
  B. gate width. The same statistic at eps = 0, 0.02, 0.05, 0.1, 0.2. eps = 0
     is the strict-sign reading, where a gated 0 can no longer absorb a small
     opposing move; our guarantee is stated at 0.1 and is not defined at 0.
  C. consensus rule. gated(mean waveform), as in 33_, vs. a per-position sign
     vote of the members. A mean can be dragged by amplitude; a vote cannot.
  D. repair. Each method keeps its own templates and g, but every curve is
     reassigned to the nearest template it does not contradict (the rule our
     assignment uses). What is left after repair is mismatch intrinsic to the
     partition; what repair removes was an artifact of assigning by distance
     alone. This is the like-for-like number.
  E. ambiguity and coverage, for ours: how many curves are compatible with
     more than one chosen trend, how the tie was resolved, and what the
     unassigned residual (coverage < 1) would contribute if forced in.

    python 08_mismatch_audit.py

Of what it writes, the manuscript uses three columns of `mismatch_audit.csv`:
`pooled_eps0.1`, `pooled_after_repair` and `pooled_eps0.0`, which are the three
trend-mismatch columns of Table I. The rest (the intermediate resolutions, the
vote consensus, the per-group intervals and the size of the worst group) is kept
as the record behind the fairness argument, in case a referee asks for it.

"""
from __future__ import annotations
import os, sys, json, importlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, ts_methods
from stsclust.trends import waveform, compatible
from stsclust import sobolev_distance_matrix
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture


def gated(Wm, eps):
    d = np.diff(Wm, axis=-1)
    P = np.sign(d)
    P[np.abs(d) < eps] = 0
    return P.astype(int)


def consensus(W, idx, eps, rule):
    if rule == "mean":
        return gated(W[idx].mean(0), eps)
    P = gated(W[idx], eps)                       # per-position majority sign
    return np.sign(P.sum(0)).astype(int)


def mismatch(W, lab, eps=0.1, rule="mean"):
    """(min, max, pooled, size of the argmax family, per-family shares)."""
    per, sizes, bad_tot = [], [], 0
    for c in np.unique(lab[lab >= 0]):
        idx = np.flatnonzero(lab == c)
        cons = consensus(W, idx, eps, rule)
        bad = (gated(W[idx], eps) * cons[None, :] == -1).any(1)
        per.append(float(bad.mean())); sizes.append(len(idx)); bad_tot += int(bad.sum())
    per = np.array(per)
    return dict(min=per.min(), max=per.max(), pooled=bad_tot / int((lab >= 0).sum()),
                n_argmax=sizes[int(per.argmax())], per=per.tolist(), sizes=sizes)


def repaired(W, lab, eps=0.1):
    """Same templates, same g: each curve to the nearest template it does not
    contradict (ours' assignment rule), then the same mismatch statistic."""
    fams = np.unique(lab[lab >= 0])
    templ = np.array([W[lab == c].mean(0) for c in fams])
    cons = np.array([gated(t, eps) for t in templ])
    P = gated(W, eps)
    new = np.full(len(W), -1)
    for i in range(len(W)):
        ok = [j for j in range(len(fams)) if not np.any(P[i] * cons[j] == -1)]
        pool = ok if ok else list(range(len(fams)))
        new[i] = pool[int(np.argmin([((W[i] - templ[j]) ** 2).mean() for j in pool]))]
    return new, float(np.mean([len(np.flatnonzero(~np.any(P[i] * cons == -1, axis=1))) == 0
                               for i in range(len(W))]))


def partitions(VAR, X, W, g):
    Xz = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-9)
    Xd = np.diff(X, 1)
    return {
        "k-means raw": KMeans(g, n_init=10, random_state=0).fit_predict(X),
        "k-means z-scored": KMeans(g, n_init=10, random_state=0).fit_predict(Xz),
        "k-means differences": KMeans(g, n_init=10, random_state=0).fit_predict(Xd),
        "k-means waveform": KMeans(g, n_init=10, random_state=0).fit_predict(W),
        "GMM waveform": GaussianMixture(g, random_state=0, n_init=3).fit(W).predict(W),
        "Ward waveform": AgglomerativeClustering(g).fit_predict(W),
    } | {name: fn(np.arange(len(W)), 0) for name, fn in ts_methods(W, g).items()}


def main():
    G, I, _ = load_cohort()
    out_rows, notes = [], {}
    for VAR, X in (("G", G), ("I", I)):
        W = waveform(X)
        d = json.load(open(os.path.join(OUT, f"waveform_types_{VAR}.json")))
        r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
        ours = np.array(r["labels"]); g = len(r["types"])
        trends = [t["trend"] for t in r["types"]]
        labs = {"STSC waveform types": ours}
        labs.update(partitions(VAR, X, W, g))

        for name, lab in labs.items():
            row = dict(variable=VAR, method=name, g=int(len(np.unique(lab[lab >= 0]))),
                       coverage=round(float((lab >= 0).mean()), 3))
            for eps in (0.0, 0.02, 0.05, 0.1, 0.2):
                m = mismatch(W, lab, eps=eps)
                row[f"pooled_eps{eps}"] = round(100 * m["pooled"], 1)
                if eps == 0.1:
                    row["interval_eps0.1"] = f"[{100*m['min']:.0f}, {100*m['max']:.0f}]"
                    row["n_worst_family"] = m["n_argmax"]
                    row["pooled_vote"] = round(100 * mismatch(W, lab, 0.1, "vote")["pooled"], 1)
            new, _ = repaired(W, lab, 0.1)
            mr = mismatch(W, new, 0.1)
            row["pooled_after_repair"] = round(100 * mr["pooled"], 1)
            row["interval_after_repair"] = f"[{100*mr['min']:.0f}, {100*mr['max']:.0f}]"
            row["moved_by_repair_pct"] = round(100 * float(np.mean(new != np.where(lab >= 0, lab, new))), 1)
            out_rows.append(row)
            print(row, flush=True)

        # --- E. ambiguity and coverage, ours -------------------------------
        C = np.stack([compatible(gated(W, 0.1), np.array([1 if ch == '+' else -1 for ch in t]))
                      for t in trends], axis=1)                      # (N, g)
        deg = C.sum(1)
        assigned = ours >= 0
        D = sobolev_distance_matrix(W, k=1, dt=30.0)
        med = [np.flatnonzero(ours == l)[int(np.argmin(D[np.ix_(np.flatnonzero(ours == l), np.flatnonzero(ours == l))].sum(1)))]
               for l in range(g)]
        second = []
        for i in np.flatnonzero(assigned & (deg > 1)):
            cand = [l for l in range(g) if C[i, l]]
            dd = sorted((D[i, med[l]], l) for l in cand)
            second.append(dd[1][0] - dd[0][0] if len(dd) > 1 else np.nan)
        notes[VAR] = dict(
            n=int(len(W)), g=g, trends=trends,
            fully_specified_pct=round(100 * float(np.mean((gated(W, 0.1) != 0).all(1))), 1),
            mean_gated_zeros=round(float(np.mean((gated(W, 0.1) == 0).sum(1))), 2),
            compatible_with_1=int((deg == 1).sum()), compatible_with_2plus=int((deg > 1).sum()),
            compatible_with_0=int((deg == 0).sum()),
            ambiguous_pct=round(100 * float((deg > 1).mean()), 1),
            unassigned=int((~assigned).sum()),
            unassigned_ambiguous=int(((~assigned) & (deg > 1)).sum()),
            median_margin_ambiguous=round(float(np.nanmedian(second)), 4) if second else None,
            margin_below_10pct_of_median_D=round(100 * float(np.mean(np.array(second) < 0.1 * np.median(D[D > 0]))), 1) if second else None,
        )
        print(VAR, notes[VAR], flush=True)

    df = pd.DataFrame(out_rows)
    df.to_csv(os.path.join(OUT, "mismatch_audit.csv"), index=False)
    with open(os.path.join(OUT, "mismatch_audit.json"), "w") as f:
        json.dump(notes, f, indent=2, default=float)
    print(df.to_string(index=False))
    print("\nwrote results/mismatch_audit.csv and results/mismatch_audit.json")


if __name__ == "__main__":
    main()

