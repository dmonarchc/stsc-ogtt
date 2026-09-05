"""Single source of truth for the "ours" (STSC waveform types) reference
marker that 41_/42_/43_/44_/45_ draw as a black X on their group-count panels.

WHY THIS EXISTS (2026-08-25, found during the data refresh). The "ours"
marker had three separate origins, none of them reproducible:

  1. `41_group_count_sweep.py`'s module-level `OURS` dict -- HARDCODED
     numbers, transcribed by hand from Table III ("Table III's matched-count
     numbers", per its own comment).
  2. `44_combined_grid_figure.py` and `45_split_panels.py`'s `OURS_SWEEP`
     dicts -- the SAME hardcoded numbers, copy-pasted into two more files.
  3. `results/group_count_ours_point.json` -- an orphan file that NO script
     in the tree ever created. 42_ reads it guarded by os.path.exists, 43_
     reads it unconditionally, modifies only its gap fields, writes it back.
     Its other fields therefore survived untouched from whenever it was
     first written by hand or by a script since lost.

Consequence, verified: after the 2026-08-25 refresh to N=1283, that JSON
still carried `n_covered` 1307 (glucose) and 1327 (insulin) -- exactly
1328-21 and 1328-1, i.e. the PREVIOUS cohort's coverage -- and with them
stale `bic_recon`, `silhouette_Dsk` and `pseudoF_Dsk`. The hardcoded dicts
still carried the previous Table III's RMSE/stability/eta^2/largest. So
every "ours" X marker except the gap-statistic one (which 43_ does
recompute each run) was plotting the OLD cohort's point on top of NEW
cohort curves. Nothing errored; the numbers simply never moved.

This script recomputes every one of those values from current artifacts and
writes them to `results/group_count_ours_point.json`, which 41_/44_/45_ now
read instead of hardcoding. Run it after 31_ and 33_, and BEFORE 41_ (hence
the 40a_ prefix: it sorts between the 40_ scripts and 41_).

WHAT COMES FROM WHERE
  g_ours, n_covered      results/waveform_types_<VAR>.json, reference row
                         (k=1, eps=0.1, seed=0) -- the same row 43_ uses
  rmse_oos, stability,   results/benchmark_summary.csv, the "STSC waveform
  eta2_level,            types" row -- the recomputed Table III, so these
  largest_pct            stop being hand-transcribed constants
  bic_recon,             recomputed here with 42_'s OWN formulas and
  silhouette_Dsk,        helpers (imported from it, not re-implemented) on
  pseudoF_Dsk            the reference labels
  gap, gap_sk            NOT touched -- 43_ owns these and recomputes them
                         every run; preserved when this script rewrites

BIC DENOMINATOR -- a judgment call, flagged not buried. 42_ computes
bic_recon = N*ln(SSE/N) + p*ln(N) with N = the FULL cohort and SSE summed
over assigned records only. For every baseline that is the same thing (they
assign everyone). Ours leaves a residual (21 glucose, 1 insulin at N=1283),
so the two differ. This script uses 42_'s convention verbatim -- N = full
cohort -- so the marker is computed by the same arithmetic as the curve it
is plotted against, which is the only way the comparison means anything.
`bic_recon_covered_denom` is stored alongside as the N = n_covered variant,
so the size of the choice is visible rather than hidden. Nothing plots it.

Writes:
    results/group_count_ours_point.json

    python 40a_ours_reference_point.py
"""
from __future__ import annotations
import os, sys, json, importlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_cohort
from stsclust.trends import waveform
from stsclust import sobolev_distance_matrix
from sklearn.metrics import silhouette_score

m42 = importlib.import_module("42_group_count_penalty")   # reuse its exact helpers/constants
D_TEMPLATE = m42.D_TEMPLATE
pseudo_F = m42.pseudo_F

OURS_METHOD_NAME = "STSC waveform types"   # as it appears in benchmark_summary.csv
PATH = os.path.join(OUT, "group_count_ours_point.json")


def reference_labels(var):
    """The reference-setting labels, from the same row 43_ reads."""
    d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    return np.array(r["labels"]), len(r["types"])


def penalty_metrics(X, lab):
    """42_'s three D_s^k(w)/penalized metrics, its formulas, on ours' labels."""
    N = len(X)
    W = waveform(X)
    DW = sobolev_distance_matrix(W, k=1, dt=30.0)
    ok = lab >= 0
    n_cov = int(ok.sum())

    x0 = X[:, :1]
    Aamp = np.abs(X - x0).max(1, keepdims=True)
    cs = np.unique(lab[ok])
    templ = np.array([W[lab == c].mean(0) for c in cs])
    remap = {c: i for i, c in enumerate(cs)}
    li = np.array([remap[c] if c in remap else -1 for c in lab])
    sse_in = float(((X - (x0 + Aamp * templ[np.clip(li, 0, None)])) ** 2)[ok].sum())
    p = len(cs) * D_TEMPLATE

    bic_full = N * np.log(sse_in / N) + p * np.log(N)                 # 42_'s convention
    bic_cov = n_cov * np.log(sse_in / n_cov) + p * np.log(n_cov)      # the alternative, for the record

    sil = float(silhouette_score(DW[np.ix_(np.flatnonzero(ok), np.flatnonzero(ok))],
                                  lab[ok], metric="precomputed"))
    pf = pseudo_F(DW, lab)
    return dict(n_covered=n_cov, n_total=int(N), sse_insample=round(sse_in, 1),
                bic_recon=round(float(bic_full), 2),
                bic_recon_covered_denom=round(float(bic_cov), 2),
                silhouette_Dsk=round(sil, 4),
                pseudoF_Dsk=round(float(pf), 2) if pf is not None else None)


def sweep_metrics(var):
    """Ours' matched-count row of the recomputed Table III, replacing the
    constants that used to be hardcoded in 41_/44_/45_."""
    df = pd.read_csv(os.path.join(OUT, "benchmark_summary.csv"))
    row = df[(df.variable == var) & (df.method == OURS_METHOD_NAME)]
    if len(row) != 1:
        raise RuntimeError(
            f"benchmark_summary.csv has {len(row)} rows for ({var}, {OURS_METHOD_NAME}); expected exactly 1. "
            "Re-run 33_visual_benchmark.py before this script.")
    row = row.iloc[0]
    return dict(g=int(row["g"]), rmse_oos=round(float(row["rmse_oos"]), 2),
                stability=round(float(row["stability"]), 4),
                eta2_level=round(float(row["eta2_level"]), 4),
                largest_pct=round(float(row["largest_pct"]), 2))


def main():
    G, I, _ = load_cohort()
    prev = json.load(open(PATH)) if os.path.exists(PATH) else {}
    out = {}
    for var, X in (("G", G), ("I", I)):
        lab, g_ours = reference_labels(var)
        rec = dict(g_ours=int(g_ours))
        rec.update(sweep_metrics(var))
        rec.update(penalty_metrics(X, lab))
        if rec["g"] != rec["g_ours"]:
            raise RuntimeError(
                f"{var}: benchmark_summary.csv says ours has g={rec['g']} but waveform_types_{var}.json's "
                f"reference row has {rec['g_ours']} types. One of them is stale -- re-run 31_ and 33_.")
        # 43_ owns the gap fields; carry whatever it last wrote, untouched
        for k in ("gap", "gap_sk"):   # gap_native* deliberately not carried -- see 43_
            if k in prev.get(var, {}):
                rec[k] = prev[var][k]
        out[var] = rec

    out["_provenance"] = dict(
        written_by="analysis/40a_ours_reference_point.py",
        sources=["results/waveform_types_{G,I}.json (k=1, eps=0.1, seed=0)",
                 "results/benchmark_summary.csv (STSC waveform types row)",
                 "recomputed with 42_group_count_penalty.py's helpers"],
        gap_fields_owned_by="analysis/43_gap_under_our_distance.py (preserved here, never recomputed)",
        bic_denominator="full cohort N (42_'s convention); bic_recon_covered_denom is the n_covered variant",
    )
    with open(PATH, "w") as f:
        json.dump(out, f, indent=2)

    print(f"wrote {PATH}")
    for var in ("G", "I"):
        r = out[var]
        gap = f"{r['gap']:.4f}" if "gap" in r else "(none yet -- 43_ will add it)"
        print(f"  {var}: g={r['g_ours']} n_covered={r['n_covered']}/{r['n_total']} "
              f"rmse={r['rmse_oos']} stab={r['stability']} eta2={r['eta2_level']} largest={r['largest_pct']}% "
              f"bic={r['bic_recon']} sil={r['silhouette_Dsk']} pseudoF={r['pseudoF_Dsk']} gap={gap}")


if __name__ == "__main__":
    main()
