"""Shared setup for every analysis script in this folder.

Every script here runs standalone:      python 0N_name.py
and is importable:                      from analysis import 0N_name

The only things they share are here: where the data lives, the dial settings
that produced the numbers in the paper, and two helpers used in more than one
place. Nothing else is global.
"""
from __future__ import annotations
import os
import numpy as np

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# make the package importable however this script was invoked
for _p in (ROOT, os.path.join(ROOT, "stsclust")):   # package dir LAST -> ends up first on sys.path
    if _p not in sys.path:
        sys.path.insert(0, _p)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

DT = 30.0          # minutes between OGTT samples
GRID = np.array([0.0, 30.0, 60.0, 90.0, 120.0])

# The configurations the paper reports. Nothing here is searched at runtime;
# the search itself is 05_robustness.py.
POOLED_G = dict(k=2, q=70.0, n_min=15, B=50, seed=0, dt=DT)   # glucose,  ghat = 19
POOLED_I = dict(k=2, q=70.0, n_min=13, B=50, seed=0, dt=DT)   # insulin,  ghat = 15 (was 16 pre-2026-08-25 refresh)
CLASS_CONDITIONAL = {
    "G_normal":   dict(k=2, q=50.0, n_min=15, B=50, seed=0, dt=DT),
    "G_abnormal": dict(k=2, q=15.0, n_min=20, B=50, seed=0, dt=DT),
}
ADMISSIBLE_CELLS = [(15.0, 20), (30.0, 20), (50.0, 15), (50.0, 20), (70.0, 15), (70.0, 20)]


def load_cohort():
    """Returns G, I (N x 5, mg/dL and uU/mL) and the clinical normality mask."""
    d = np.load(os.path.join(DATA, "cleaned_data.npz"))
    return d["G"], d["I"], d["normal_primary"]


def cohort_fingerprint():
    """A short hash of the actual cohort arrays, for cache invalidation.

    Exists because 24_dial_sweep_G.py's resume cache was keyed on the dial
    settings alone: after the 2026-08-25 refresh it found all 197 cells
    already present, computed nothing, and left results/dial_sweep_G.json
    holding N=1328 numbers under a run that reported success. Any script
    that reuses prior work must key it on THIS, not just on parameters.
    """
    import hashlib
    G, I, normal = load_cohort()
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(G, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(I, dtype=np.float64).tobytes())
    # The LABEL must be in the hash, not just the curves. On 2026-09-02 the
    # normality criterion changed (Contreras 2020 -> Olivera-Nappa 2022) while
    # G and I stayed byte-identical, so a curves-only fingerprint was unchanged
    # and 24_'s cache would have served 80 cells whose auc / h_min / h_max /
    # rho_1h columns are all functions of exactly that label. The guard added
    # to prevent stale caches would itself have served a stale cache.
    h.update(np.ascontiguousarray(normal, dtype=np.bool_).tobytes())
    return f"N{len(G)}-{h.hexdigest()[:12]}"


def clinically_normal(G, I):
    """The criteria of Olivera-Nappa et al. 2022, applied to raw curves.

    THE OPERATIVE DEFINITION as of 2026-09-02. A subject is normal iff:
      (i)   fasting glycemia < 100 mg/dL and fasting insulinemia < 15 uU/mL
      (ii)  glycemia does not exceed 160 mg/dL, and does not persist above
            140 mg/dL after 2 h
      (iii) insulinemia does not exceed 100 uU/mL, and does not persist above
            60 uU/mL after 2 h

    Gives 454/1283 normal (35.4%), 829 abnormal (64.6%).

    This REPLACES the Contreras et al. 2020 criteria used through
    2026-09-01 (kept below as clinically_normal_contreras2020 for
    provenance and sensitivity checks). Two clauses differ, and both
    tighten:
      - "insulinemia does not exceed 100 uU/mL" is a ceiling the old rule
        had NO counterpart for at all. It alone reclassifies 130 subjects.
      - "does not persist above 60 uU/mL after 2 h" is read here as
        I(120) <= 60, exactly parallel to the glucose clause G(120) <= 140
        that the old rule already used and that the manuscript already
        states in prose. The old rule instead asked only that insulin dip
        to 60 or below at SOME post-load timepoint, which is much weaker;
        76 subjects fail the new reading.
    The change is strictly one-directional: 174 subjects move normal ->
    abnormal, none the other way (the new rule is nested inside the old).

    INTERPRETATION FLAGGED, NOT ASSUMED: "does not persist above X after
    2 h" is read as the value AT the 120-min mark, for both analytes. The
    alternative reading -- above at BOTH 90 and 120 min -- gives 484
    normal (37.7%) instead of 454, differing on 30 subjects. Reading A is
    used because the glucose half of that same sentence is already
    operationalized that way in this codebase and in the manuscript, and
    the source sentence phrases both analytes identically, so they should
    be read identically. If the author prefers the persistence reading,
    change the two clauses marked (ii)/(iii) below and re-run; nothing
    else in the pipeline needs touching.
    """
    return ((G[:, 0] < 100) & (I[:, 0] < 15)          # (i)   fasting
            & (G.max(1) <= 160) & (G[:, -1] <= 140)   # (ii)  glycemia
            & (I.max(1) <= 100) & (I[:, -1] <= 60))   # (iii) insulinemia


def clinically_normal_contreras2020(G, I):
    """The SUPERSEDED criteria of Contreras et al. 2020 (retired 2026-09-02).

    Kept so the change is auditable and so any "under the previous
    criterion..." sensitivity statement can be recomputed rather than
    remembered. Gives 628/1283 (48.9%) on the current cohort, and gave
    647/1328 (48.7%) on the pre-refresh export. Not used by any live
    analysis path.
    """
    return ((G[:, 0] < 100) & (I[:, 0] < 15) & (G.max(1) <= 160)
            & (G[:, -1] <= 140) & (I[:, 1:].min(1) <= 60))


def normal_glucose_arm(G):
    """The glucose-side clauses of the criteria of Contreras et al. 2020.

    Fasting below 100 mg/dL, peak at or below 160 mg/dL, and 120-min value at
    or below 140 mg/dL. Says nothing about insulin.
    """
    return (G[:, 0] < 100) & (G.max(1) <= 160) & (G[:, -1] <= 140)


def normal_insulin_arm(I):
    """The insulin-side clauses of Olivera-Nappa et al. 2022.

    Fasting below 15 uU/mL, never exceeding 100 uU/mL, and at or below
    60 uU/mL at 120 min. Says nothing about glucose. Passes 628 of 1283
    (was 954 under the Contreras 2020 reading -- this arm is where almost
    all of the criterion change lands; the glucose arm is untouched at
    761).
    """
    return (I[:, 0] < 15) & (I.max(1) <= 100) & (I[:, -1] <= 60)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def save(name, obj):
    """Write a result next to the others, as JSON."""
    import json
    p = os.path.join(OUT, name if name.endswith(".json") else name + ".json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print(f"wrote {p}")
    return p


# The two time-series-specific benchmarked methods (added 2026-09-03, referee
# item 4): k-Shape and DTW k-means (DBA barycenters, Sakoe-Chiba radius 1),
# both on the waveform w. They are defined here once so that 33_, 56_ and 61_
# fit the same partitions. n_init=2 keeps the 110 refits per method and
# variable of 33_ within an hour; soft-DTW was tried and is ~50x slower.
B_BENCH = 50   # subsample replicates for the benchmarked methods (was 30; now equal to ours)


def ts_methods(W, g):
    """dict name -> fn(F, rs): labels of the rows F of W, random state rs."""
    from tslearn.clustering import KShape, TimeSeriesKMeans
    import warnings

    def kshape(F, rs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return KShape(n_clusters=g, n_init=2, random_state=rs).fit_predict(W[F][:, :, None])

    def dtw(F, rs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return TimeSeriesKMeans(n_clusters=g, metric="dtw", n_init=2, random_state=rs,
                                    metric_params={"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 1}
                                    ).fit_predict(W[F][:, :, None])
    return {"k-Shape waveform": kshape, "DTW k-means waveform": dtw}
