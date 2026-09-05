"""Build data/cleaned_data.npz from the new source export (2026-08-25 refresh).

Author replaced data/OGTT_full_dataset.xlsx (1332 rows, the export behind
every number currently in main.tex) with data/Dataset_OGTT-I_paper_clustering.xlsx
(1285 rows) -- the same underlying cohort after
manually deleting rows the author judged incomplete, PLUS three new columns
that were never available before: "Sexo" (sex), "edad" (age), "ano" (year of
test). No script anywhere in the live or attic tree ever built the previous
cleaned_data.npz from raw (flagged in notes/FILE_SORT_REPORT.md's findings);
this script is the first checked-in, reproducible version of that step, and
its cleaning rule is copied byte-for-byte from the last place it was found
written down (attic/analysis/scripts/common.py's clean_split/missingness_mask,
recovered from an earlier session's attic) rather than re-derived, so this
is a continuation of the established rule, not a new one.

Cleaning rule (Contreras et al. 2020's own missing-data convention, unchanged
from the prior pipeline): a subject is dropped if ANY glucose reading is NaN
or <= 30 mg/dL, or ANY insulin reading is NaN or <= 0 uU/mL -- these
thresholds encode "sentinel/missing", not "physiologically low", since a
true OGTT reading essentially never falls that low at a random timepoint.

IMPORTANT, and the reason this script exists rather than a one-liner: the
author's manual "delete incomplete reports" pass in Excel evidently used a
different notion of "incomplete" than this rule (probably: any BLANK cell).
It removed all 47 fully-blank-having rows (0 NaNs remain anywhere in the new
file) but left 2 rows with exactly this sentinel pattern -- an isolated,
physiologically implausible crash to single digits at one timepoint while
neighboring timepoints are normal:
    two subjects, each with a single-digit glucose reading at one timepoint while
    the neighbouring timepoints are unremarkable (the individual values and their
    record numbers are kept out of this public copy)
Both are excluded here for consistency with the established rule and with
how the ORIGINAL 1332 -> 1328 exclusion was performed (also 30/0-threshold
sentinel rows, not blank cells). Final N = 1285 - 2 = 1283.

This is a genuine judgment call, not a mechanical fact -- flagged rather
than silently applied. If the author disagrees (e.g. believes these 2 rows
are real, or believes the source export encodes missingness differently
now), the fix is a one-line change to G_MISSING_MAX/I_MISSING_MAX below,
not a rewrite.

Demographics (Sexo/edad/ano) are cleaning-irrelevant (not part of the
clinical-normality criteria) and are carried through untouched, keyed to
the same kept_idx/row order as G/I, for 18_demographics.py to summarize.

Writes:
    data/cleaned_data.npz   G, I (N x 5 each), normal_primary, normal_strict,
                            kept_idx, t, sex, age, year, reg_id
    results/cohort_build_log.json   full exclusion accounting

    python 00_build_cohort.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, DATA, OUT, clinically_normal, save

SRC_XLSX = os.path.join(DATA, "Dataset_OGTT-I_paper_clustering.xlsx")
T_GRID = np.array([0.0, 30.0, 60.0, 90.0, 120.0])

G_COLS = ["Glucosa basal", "Glucosa 30 min", "Glucosa 60 min", "Glucosa 90", "Glucosa 120 min"]
I_COLS = ["Insulina basal", "Insulina 30 min", "Insulina 60 min", "Insulina 90", "Insulina 120 min"]

G_MISSING_MAX = 30.0   # G <= 30 mg/dL at any timepoint -> missing-coded (unchanged from prior pipeline)
I_MISSING_MAX = 0.0    # I <= 0 uU/mL at any timepoint -> missing-coded (unchanged from prior pipeline)


def normal_strict(G, I):
    """The 'strict' variant of the SUPERSEDED Contreras et al. 2020 criteria.

    Retained only for byte-parity with the previous cleaned_data.npz. As of
    2026-09-02 the operative criterion is Olivera-Nappa et al. 2022 (see
    common.clinically_normal), which this does NOT implement -- in
    particular it has no insulin ceiling. Do not read normal_strict as any
    kind of current label; nothing live uses it."""
    c1 = G[:, 0] < 100.0
    c2 = I[:, 0] < 15.0
    c3 = (G <= 160.0).all(axis=1)
    c4 = ~((G[:, 3] > 140.0) & (G[:, 4] > 140.0))
    c5 = I[:, 4] <= 60.0
    return c1 & c2 & c3 & c4 & c5


def main():
    df = pd.read_excel(SRC_XLSX, sheet_name="OGTT-I")
    n_source = len(df)
    G = df[G_COLS].to_numpy(dtype=float)
    I = df[I_COLS].to_numpy(dtype=float)

    g_miss = np.isnan(G) | (G <= G_MISSING_MAX)
    i_miss = np.isnan(I) | (I <= I_MISSING_MAX)
    bad = g_miss.any(axis=1) | i_miss.any(axis=1)

    # NOTE: excluded_detail carries the source record numbers of the excluded rows
    # and lands in results/cohort_build_log.json, which .gitignore keeps out of the
    # repository. Do not commit that file.
    excluded_detail = []
    for r in np.flatnonzero(bad):
        parts = []
        for j in np.flatnonzero(g_miss[r]):
            v = G[r, j]
            parts.append(f"{G_COLS[j]}=" + ("NaN" if np.isnan(v) else f"{v:g} (<= {G_MISSING_MAX:g} mg/dL)"))
        for j in np.flatnonzero(i_miss[r]):
            v = I[r, j]
            parts.append(f"{I_COLS[j]}=" + ("NaN" if np.isnan(v) else f"{v:g} (<= {I_MISSING_MAX:g} uU/mL)"))
        excluded_detail.append(dict(row_index=int(r), nro_reg=int(df.iloc[r]["Nro reg"]), reason="; ".join(parts)))

    kept = ~bad
    Gk, Ik = G[kept], I[kept]
    kept_idx = np.flatnonzero(kept)

    sex = df["Sexo"].to_numpy(dtype=str)[kept]  # fixed-width str, not object -- loads without allow_pickle
    age = df["edad"].to_numpy(dtype=int)[kept]
    year = df["ano" if "ano" in df.columns else "año"].to_numpy(dtype=int)[kept]
    reg_id = df["Nro reg"].to_numpy(dtype=int)[kept]

    normal_primary = clinically_normal(Gk, Ik)
    normal_strict_mask = normal_strict(Gk, Ik)

    np.savez(os.path.join(DATA, "cleaned_data.npz"),
             G=Gk, I=Ik, normal_primary=normal_primary, normal_strict=normal_strict_mask,
             kept_idx=kept_idx, t=T_GRID, sex=sex, age=age, year=year, reg_id=reg_id)

    log = dict(
        source_file="Dataset_OGTT-I_paper_clustering.xlsx (2026-08-25 refresh, replaces OGTT_full_dataset.xlsx)",
        n_source_rows=n_source,
        n_excluded_missing_coded=int(bad.sum()),
        n_analyzed=int(kept.sum()),
        missing_coded_thresholds=dict(G_le=G_MISSING_MAX, I_le=I_MISSING_MAX),
        excluded_detail=excluded_detail,
        n_normal_primary=int(normal_primary.sum()),
        n_normal_strict=int(normal_strict_mask.sum()),
        note="Both excluded rows had 0 NaNs (the author's manual cleanup already removed blank-field "
             "rows); they were caught by the separate sentinel-value rule (isolated implausible dip to "
             "single-digit mg/dL at one timepoint amid otherwise normal neighbors) -- same rule, same "
             "thresholds, as the original 1332->1328 cleaning. Flagged as a judgment call in this "
             "script's docstring, not asserted as fact.",
    )
    save("cohort_build_log", log)

    print(f"source rows: {n_source}")
    print(f"excluded (missing-coded): {bad.sum()} rows")
    print(f"N analyzed: {kept.sum()}")
    print(f"normal_primary: {normal_primary.sum()}/{kept.sum()} = {100*normal_primary.mean():.1f}%")
    print(f"normal_strict:  {normal_strict_mask.sum()}/{kept.sum()} = {100*normal_strict_mask.mean():.1f}%")
    print(f"sex: {dict(zip(*np.unique(sex, return_counts=True)))}")
    print(f"age: median {np.median(age):.0f}, range {age.min()}-{age.max()}")
    print(f"year: {dict(zip(*np.unique(year, return_counts=True)))}")


if __name__ == "__main__":
    main()
