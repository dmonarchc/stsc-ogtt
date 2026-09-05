"""Figure_4 redesign (2026-08-25), per author decision: drop the additive
no-interaction model entirely (both its fitted-residual panel and the
assumption it rests on -- logit(p_ij) = alpha + beta_G[i] + beta_I[j] -- were
judged to cost more in unstated assumptions than they returned in insight).
Keep only the observed-share heatmap (former panel A), restyled, plus two
new single-column auxiliary heatmaps of the marginal health share per type,
one per variable, meant to be assembled by hand alongside the main grid.

All three figures share the same data population as the original analysis
(the N=1261 of 1283 subjects with a type label on BOTH axes [was 1306 of
1328 pre-2026-08-25 data refresh], k=1/eps=0.1/
seed=0 -- see 05_conditional_family_health.py for why the other 22 are
excluded) and, for the auxiliary strips, the marginal per-type health share
on that exact population (row/column sums of the same n_ij/k_ij used by the
main heatmap) rather than the slightly different published Table tab:types
h (computed on each axis's own full labeled set); the two agree to within
~1 point (see 05_conditional_family_health.py's marginal_check output), so
this is a consistency choice, not a substantive difference.

No model is fit anywhere in this script -- every plotted number is a
directly observed proportion k/n.

Style, per author spec:
  - colormap: sequential single hue, white (h=0, least healthy) to dark
    blue (h=1, most healthy) -- NOT diverging, no red. Built from the
    dataviz skill's documented sequential blue ramp (steps 100-700),
    anchored at pure white, so no value is eyeballed.
  - main heatmap width <= 60mm; per-cell count (n) annotated at >= 6pt.
  - no axis labels, legend, colorbar or title anywhere; tick labels
    (the type-rank numbers) at 8pt.
  - the two auxiliary strips use the exact same square size (mm) as the
    main heatmap's cells, so they can be placed directly alongside it:
    glucose is a 7x1 column (matches the main heatmap's row axis), insulin
    a 1x8 row (matches the main heatmap's column axis, so it can sit
    directly above/below it aligned column-for-column).

Writes:
    Figures_Final/Figure_4.pdf, Figure_4.png                    (main, 7x8)
    Figures_Final/Figure_4_G_aux.pdf, Figure_4_G_aux.png         (7x1)
    Figures_Final/Figure_4_I_aux.pdf, Figure_4_I_aux.png         (1x8)
    Figures_Final/Figure_4_colorbar.pdf, Figure_4_colorbar.png   (horizontal colorscale, 0-100%)

    python 06_figure4_heatmap_v2.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.colorbar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, clinically_normal

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT_TICK = 8
FONT_NUM = 6.0  # "at least 6pt" -- use the floor to leave the most room for cell size under the 60mm cap

# sequential single-hue ramp: white (unhealthy) -> dark blue (healthy),
# anchored on the dataviz skill's documented sequential blue steps
# (100..700), not eyeballed.
_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = mcolors.LinearSegmentedColormap.from_list("white_blue_seq", _RAMP)


def load_types(var):
    d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    return np.array(r["labels"]), r["types"]


def _text_color(rgba):
    r, g, b, _ = rgba
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "black" if lum > 0.6 else "white"


def build_cells(labG, labI, normal, n_g, n_i):
    idx = labG * n_i + labI
    n_flat = np.bincount(idx, minlength=n_g * n_i).astype(float).reshape(n_g, n_i)
    k_flat = np.bincount(idx, weights=normal.astype(float), minlength=n_g * n_i).reshape(n_g, n_i)
    return n_flat, k_flat


def main_heatmap(n_ij, k_ij, order_G, order_I, square_in, outname):
    n_g, n_i = len(order_G), len(order_I)
    N = n_ij[np.ix_(order_G, order_I)]
    K = k_ij[np.ix_(order_G, order_I)]
    H = np.divide(K, N, out=np.full_like(N, np.nan), where=N > 0)

    fig, a = plt.subplots(1, 1, figsize=(square_in * n_i, square_in * n_g))
    a.imshow(H, cmap=CMAP, vmin=0, vmax=1, aspect="equal")
    for gi in range(n_g):
        for ii in range(n_i):
            if N[gi, ii] > 0:
                a.text(ii, gi, str(int(N[gi, ii])), ha="center", va="center", fontsize=FONT_NUM,
                       color=_text_color(CMAP(0 if np.isnan(H[gi, ii]) else H[gi, ii])))
    a.set_xticks(range(n_i)); a.set_xticklabels(range(1, n_i + 1))
    a.set_yticks(range(n_g)); a.set_yticklabels(range(1, n_g + 1))
    a.tick_params(axis="both", labelsize=FONT_TICK, length=2.0, width=0.5)
    for spine in a.spines.values():
        spine.set_visible(False)
    fig.savefig(os.path.join(FIG, f"{outname}.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, f"{outname}.png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def aux_strip(n_marg, k_marg, order, square_in, outname, vertical=True):
    """vertical=True: Kx1 (rows stacked top to bottom, rank 1 at top) --
    matches the main heatmap's G axis (its rows). vertical=False: 1xK
    (columns left to right, rank 1 first) -- matches the main heatmap's I
    axis (its columns), so this strip can sit directly above/below it with
    cells aligned column-for-column."""
    K = len(order)
    Nm = n_marg[order]; Km = k_marg[order]
    h = np.divide(Km, Nm, out=np.full_like(Nm, np.nan), where=Nm > 0)
    h2d = h.reshape(K, 1) if vertical else h.reshape(1, K)

    figsize = (square_in, square_in * K) if vertical else (square_in * K, square_in)
    fig, a = plt.subplots(1, 1, figsize=figsize)
    a.imshow(h2d, cmap=CMAP, vmin=0, vmax=1, aspect="equal")
    for r in range(K):
        if Nm[r] > 0:
            pos = (0, r) if vertical else (r, 0)
            a.text(*pos, str(int(Nm[r])), ha="center", va="center", fontsize=FONT_NUM,
                   color=_text_color(CMAP(0 if np.isnan(h[r]) else h[r])))
    if vertical:
        a.set_xticks([])
        a.set_yticks(range(K)); a.set_yticklabels(range(1, K + 1))
    else:
        a.set_yticks([])
        a.set_xticks(range(K)); a.set_xticklabels(range(1, K + 1))
    a.tick_params(axis="both", labelsize=FONT_TICK, length=2.0, width=0.5)
    for spine in a.spines.values():
        spine.set_visible(False)
    fig.savefig(os.path.join(FIG, f"{outname}.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, f"{outname}.png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def colorbar_legend(square_in, n_i, outname, height_in=0.16):
    """Standalone horizontal colorscale for the CMAP used above, width-matched
    to the main heatmap (n_i columns wide) so it lines up if placed directly
    below it. Ticks at 0/50/100%; no title (add a label by hand if wanted,
    same convention as the rest of this figure's pieces)."""
    fig, a = plt.subplots(1, 1, figsize=(square_in * n_i, height_in))
    cb = matplotlib.colorbar.ColorbarBase(a, cmap=CMAP, norm=mcolors.Normalize(vmin=0, vmax=1),
                                           orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.set_xticklabels(["0", "50", "100"])
    cb.ax.tick_params(labelsize=FONT_TICK, length=2.0, width=0.5)
    cb.outline.set_linewidth(0.5)
    fig.savefig(os.path.join(FIG, f"{outname}.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, f"{outname}.png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main():
    G, I, _ = load_cohort()
    normal = clinically_normal(G, I)
    labG_all, ttG = load_types("G")
    labI_all, ttI = load_types("I")
    n_g, n_i = len(ttG), len(ttI)
    rank_G = {l: r for r, l in enumerate(sorted(range(n_g), key=lambda l: -ttG[l]["n"]))}
    rank_I = {l: r for r, l in enumerate(sorted(range(n_i), key=lambda l: -ttI[l]["n"]))}
    order_G = sorted(range(n_g), key=lambda l: rank_G[l])  # label indices, rank-1-first
    order_I = sorted(range(n_i), key=lambda l: rank_I[l])

    both = (labG_all >= 0) & (labI_all >= 0)
    labG, labI, norm = labG_all[both], labI_all[both], normal[both]
    print(f"n_included={both.sum()} (of {len(labG_all)})")

    n_ij, k_ij = build_cells(labG, labI, norm, n_g, n_i)
    n_marg_G, k_marg_G = n_ij.sum(1), k_ij.sum(1)  # row sums, over I
    n_marg_I, k_marg_I = n_ij.sum(0), k_ij.sum(0)  # column sums, over G

    square_in = float(sys.argv[1]) if len(sys.argv) > 1 else 0.27
    main_heatmap(n_ij, k_ij, order_G, order_I, square_in, "Figure_4")
    aux_strip(n_marg_G, k_marg_G, order_G, square_in, "Figure_4_G_aux")
    aux_strip(n_marg_I, k_marg_I, order_I, square_in, "Figure_4_I_aux", vertical=False)
    colorbar_legend(square_in, n_i, "Figure_4_colorbar")
    print("written Figure_4.pdf, Figure_4_G_aux.pdf, Figure_4_I_aux.pdf, Figure_4_colorbar.pdf; "
          "square_in =", square_in)


if __name__ == "__main__":
    main()

