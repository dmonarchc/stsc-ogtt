"""Auxiliary version of Figure_1: mean curves only (no individual member
traces), raw-record rows only (glucose, insulin -- rows 1 and 3 of the
canonical Figure_1, i.e. no waveform rows), scaled down 1.5x from the
canonical Figure_1's per-column/per-row size.

Same conventions as the canonical Figure_1/Figure_2G/2I: FONT=8, ylim
(0,300)/yticks [0,200] shared across every panel (tick labels column 0
only), xticks [0,60] (tick labels bottom row only), no titles/axis
labels/legend, largest-family-first columns matching Figure_1's own
ordering.

STANDALONE script -- does not touch Figure_1.pdf. Writes only:

    Figures_Final/Figure_1_aux.pdf
    Figures_Final/Figure_1_aux.png

    python 03_production_figures_fig1_aux.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, clinically_normal

T5 = [0, 30, 60, 90, 120]
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
FONT = 8


def load_types(var):
    d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    return np.array(r["labels"]), r["types"]


def figure_1_aux(G, I, normal, col_w_in, row_h_in):
    types = {v: load_types(v) for v in ("G", "I")}
    K = max(len(types[v][1]) for v in types)
    nrows = 2  # raw-record rows only: glucose, insulin
    fig, ax = plt.subplots(nrows, K, figsize=(col_w_in * K, row_h_in * nrows),
                            gridspec_kw=dict(left=0.04, right=0.995, top=0.995, bottom=0.06,
                                              hspace=0.15, wspace=0.12))
    for row, (var, X) in enumerate((("G", G), ("I", I))):
        lab, tt = types[var]
        order = np.argsort([-t["n"] for t in tt])  # largest first
        for col in range(K):
            a = ax[row, col]
            if col >= len(tt):
                a.axis("off"); continue
            l = order[col]
            idx = np.flatnonzero(lab == l); iN = idx[normal[idx]]; iA = idx[~normal[idx]]
            if len(iN): a.plot(T5, X[iN].mean(0), color="C0", lw=1.1, alpha=0.85)
            if len(iA): a.plot(T5, X[iA].mean(0), color="C3", lw=1.1, alpha=0.85)
            a.set_ylim(0, 300)
            a.set_xlim(T5[0] - 6, T5[-1] + 6)
            a.set_xticks([0, 60]); a.set_yticks([0, 200])
            a.tick_params(axis="both", labelsize=FONT, length=2.0, width=0.5)
            if row != nrows - 1:
                a.tick_params(axis="x", labelbottom=False)
            if col != 0:
                a.tick_params(axis="y", labelleft=False)
    fig.savefig(os.path.join(FIG, "Figure_1_aux.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, "Figure_1_aux.png"), dpi=200, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main():
    G, I, _ = load_cohort(); normal = clinically_normal(G, I)
    # canonical Figure_1 uses col_w_in=0.818, row_h_in=1.05; "1.5 times
    # smaller" divides both by 1.5.
    figure_1_aux(G, I, normal, col_w_in=0.818 / 1.5, row_h_in=1.05 / 1.5)
    print("written:", os.path.join(FIG, "Figure_1_aux.pdf"))


if __name__ == "__main__":
    main()

