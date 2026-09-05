"""Single compressed figure combining 41_group_count_sweep.py's and
42_/43_'s panels into one 5-row x 4-column grid, at the author's request
(2026-08-24), instead of four separate PDFs.

Layout:
    col 0: glucose, matched-count sweep   (5 rows: RMSE, stability, eta^2,
           largest share, internal criterion)
    col 1: insulin,  matched-count sweep  (same 5 rows)
    col 2: glucose, D_s^k(w)-penalized    (4 rows: BIC-recon, silhouette_Dsk,
           pseudoF_Dsk, gap_Dsk)
    col 3: insulin,  D_s^k(w)-penalized   (same 4 rows)

Columns 2-3 only have 4 rows of real data (there is no D_s^k(w)-side
counterpart to "internal criterion" -- see 42_'s panel-5 discussion), so
row 4 (0-indexed) under those two columns is deliberately blank: it exists
only to carry the shared x-axis (tick labels + "g (groups requested)")
at the same height as row 4 of columns 0-1, so the whole figure's bottom
edge reads as one aligned axis instead of a staggered one. Every other row
has its x-ticks/labels stripped, since all nine metrics share the same
g = 2..20 grid -- the point of compressing into one figure at all.

k-medoids D_s(w) stays excluded from every panel (see 41_'s CANONICAL_METHODS
comment); "ours" (STSC waveform types) is marked with a black X wherever a
comparable value exists, same convention as 42_/43_.

2026-08-24 polish pass, per author request:
    - column 1 shares its y-limits with column 0 (per row), column 3 with
      column 2 (per row); the shared companion column (1, 3) then drops its
      y-ticks/labels entirely, since they'd just repeat column 0/2's scale.
    - fewer ticks on every remaining axis; tick-label size 8pt everywhere;
      all other text (axis labels, legend) 10pt.
    - no titles anywhere (neither the per-column headers nor a suptitle).
    - figure resized so the tight-cropped output is <=160 mm wide, with a
      roughly square aspect ratio (down from the previous 19x11.5 in sheet).

Reads only the already-computed CSVs/JSON (results/group_count_sweep_*_full.csv,
results/group_count_ours_point.json) -- no refitting, this is a pure replot.

Writes:
    Figures/group_count_combined.pdf/.png

    python 44_combined_grid_figure.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT

FIG = os.path.join(ROOT, "figures")
GRID = list(range(2, 21))
XTICKS = [2, 6, 10, 14, 18]  # sparser than 41_/42_'s GRID[::2]
CANONICAL_METHODS = ["k-means raw", "k-means z-scored", "k-means differences", "k-means waveform",
                      "GMM waveform", "Ward waveform"]
# Was hardcoded here (and identically in the companion file and in 41_),
# transcribed by hand from Table III -- so a data refresh moved every curve
# while the "ours" X marker kept the OLD cohort's values. Now read from
# results/group_count_ours_point.json (written by 40a_ours_reference_point.py).
def _load_ours_sweep():
    p = os.path.join(OUT, "group_count_ours_point.json")
    if not os.path.exists(p):
        raise SystemExit(
            "results/group_count_ours_point.json is missing -- run 40a_ours_reference_point.py first.")
    return {v: d for v, d in json.load(open(p)).items() if not v.startswith("_")}


OURS_SWEEP = _load_ours_sweep()

# group_count_ours_point.json stores the gap-statistic value under the key
# "gap" (43_'s naming), not "gap_Dsk" (the CSV/PENALTY_ROWS column name) --
# without this alias the "ours" X marker silently fails to plot on the gap
# stat. panel for BOTH glucose and insulin (caught by the author 2026-08-24,
# on the split-out panel_penalty.py; same bug existed here).
OURS_POINT_KEY_ALIAS = {"gap_Dsk": "gap"}

TICK_SIZE = 8
LABEL_SIZE = 10

SWEEP_ROWS = [
    ("rmse_oos", "OOS RMSE", "value"),
    ("stability", "ARI stability", "value"),
    ("eta2_level", "$\\eta^2$ (level)", "value"),
    ("largest_pct", "largest grp (%)", "value"),
    ("internal_criterion", "internal crit.", "internal"),
]
PENALTY_ROWS = [
    ("bic_recon", "BIC recon.", "value"),
    ("silhouette_Dsk", "silhouette", "value"),
    ("pseudoF_Dsk", "pseudo-F", "value"),
    ("gap_Dsk", "gap stat.", "gap"),
]


def main():
    data = {VAR: pd.read_csv(os.path.join(OUT, f"group_count_sweep_{VAR}_full.csv")) for VAR in ("G", "I")}
    ours_point = json.load(open(os.path.join(OUT, "group_count_ours_point.json")))
    if not all("gap" in d for v, d in ours_point.items() if not v.startswith("_")):
        print("WARNING: group_count_ours_point.json has no gap value yet -- the gap panel's "
              "'ours' marker will be MISSING from this figure. Run 43_gap_under_our_distance.py first.",
              file=sys.stderr)

    col_var = {0: "G", 1: "I", 2: "G", 3: "I"}
    col_block = {0: "sweep", 1: "sweep", 2: "penalty", 3: "penalty"}

    # ~160mm = 6.30in; tight-cropped output will end up at or under the
    # figsize below, and the panels are close to square once the legend
    # strip and axis labels are accounted for.
    fig, ax = plt.subplots(5, 4, figsize=(6.15, 6.3),
                            gridspec_kw=dict(hspace=0.55, wspace=0.10,
                                              left=0.10, right=0.99, top=0.97, bottom=0.135))
    colors = {}

    for c in range(4):
        VAR, block = col_var[c], col_block[c]
        df = data[VAR]
        rows = SWEEP_ROWS if block == "sweep" else PENALTY_ROWS
        gline = 7 if VAR == "G" else 8

        for r in range(5):
            a = ax[r, c]
            if r >= len(rows):
                # blank carrier row: only reason it exists is to hold the shared x-axis
                a.set_xlim(1.3, 20.7)
                a.set_ylim(0, 1)
                a.set_yticks([])
                for s in ("top", "left", "right"):
                    a.spines[s].set_visible(False)
                continue

            col, label, kind = rows[r]
            for name in CANONICAL_METHODS:
                d = df[df.method == name].sort_values("g_requested")
                if not d[col].notna().any():
                    continue
                y = d[col]
                if kind == "internal":
                    sub = d.dropna(subset=[col])
                    lo, hi = sub[col].min(), sub[col].max()
                    y = (d[col] - lo) / (hi - lo) if hi > lo else d[col] * 0
                line, = a.plot(d.g_requested, y, marker=".", lw=1.0, ms=3, label=name)
                colors[name] = line.get_color()
                if kind == "gap":
                    sk = d["gap_Dsk_sk"]
                    a.fill_between(d.g_requested, y - sk, y + sk, alpha=0.10, color=line.get_color())
                if kind == "internal":
                    sub = d.dropna(subset=[col])
                    if len(sub):
                        i = sub[col].idxmax()
                        yi = 1.0 if hi > lo else 0.0
                        a.scatter([sub.loc[i, "g_requested"]], [yi], marker="^", s=36,
                                  color=line.get_color(), zorder=5, edgecolor="k", linewidths=0.5)

            a.axvline(gline, color="k", ls="--", lw=1, alpha=0.6)
            oval = OURS_SWEEP[VAR].get(col) if block == "sweep" \
                else ours_point[VAR].get(OURS_POINT_KEY_ALIAS.get(col, col))
            if oval is not None:
                a.scatter([gline], [oval], marker="X", s=100, color="k", zorder=6,
                          label="ours (STSC waveform types)")

            a.set_xlim(1.3, 20.7)
            if c in (0, 2):
                a.set_ylabel(label, fontsize=LABEL_SIZE)

        # strip x-ticks everywhere in this column except the bottom row (real or carrier)
        for r in range(4):
            ax[r, c].set_xticks(XTICKS)
            ax[r, c].set_xticklabels([])
        ax[4, c].set_xlim(1.3, 20.7)
        ax[4, c].set_xticks(XTICKS)
        ax[4, c].set_xticklabels(XTICKS, fontsize=TICK_SIZE)
        ax[4, c].set_xlabel("g (groups requested)", fontsize=LABEL_SIZE)

    # --- standardize y-limits between companion columns (0<->1, 2<->3) ---
    for c_left, c_right, nrows in ((0, 1, 5), (2, 3, 4)):
        for r in range(nrows):
            a0, a1 = ax[r, c_left], ax[r, c_right]
            lo = min(a0.get_ylim()[0], a1.get_ylim()[0])
            hi = max(a0.get_ylim()[1], a1.get_ylim()[1])
            a0.set_ylim(lo, hi)
            a1.set_ylim(lo, hi)

    # --- tick cosmetics: fewer ticks, larger labels; drop y-ticks/labels
    #     entirely on the companion columns (1, 3) since they now share
    #     column 0/2's scale exactly ---
    for c in range(4):
        for r in range(5):
            a = ax[r, c]
            a.tick_params(axis="x", labelsize=TICK_SIZE)
            if c in (1, 3):
                a.set_yticks([])
            else:
                a.yaxis.set_major_locator(MaxNLocator(nbins=4))
                a.tick_params(axis="y", labelsize=TICK_SIZE)

    handles = [plt.Line2D([0], [0], color=colors[m], marker=".", lw=1.4) for m in CANONICAL_METHODS]
    labels = list(CANONICAL_METHODS)
    handles.append(plt.Line2D([0], [0], color="k", marker="X", lw=0, markersize=10))
    labels.append("ours (STSC types)")
    handles.append(plt.Line2D([0], [0], color="0.4", marker="^", lw=0, markersize=8,
                               markeredgecolor="k"))
    labels.append("own internal-crit. peak")
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=LABEL_SIZE,
               bbox_to_anchor=(0.5, -0.10), frameon=False)

    fig.savefig(os.path.join(FIG, "group_count_combined.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "group_count_combined.png"), dpi=140, bbox_inches="tight")
    print("wrote Figures/group_count_combined.pdf/.png")


if __name__ == "__main__":
    main()
