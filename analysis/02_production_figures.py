"""Production figures for the waveform-type method, written to Figures_Final/.

Figure_1.pdf  4 x K: glucose types (raw curves; unit waveforms) over insulin
              types (raw; waveforms), largest family first, normal blue and
              abnormal red with bold class means. Ticks on every panel
              (labels only in column 0 / the bottom row), no titles, no
              axis labels; type identity lives in fig:atlas's caption.
Figure_2G.pdf, Figure_2I.pdf  Benchmark grids on the pooled glucose and
              insulin cohorts, one row per competing method (k-means
              raw/z/differences/waveform, GMM waveform, Ward waveform, all
              at matched count; k-medoids on D_s(w) is excluded everywhere
              in this paper, see Table tab:benchmark), largest family
              first. No overall title.
Figure_3.pdf  1 x 2: glucose types (left), insulin types (right), x = type
              rank (1 = largest, matching Figure_1's ordering, nominal --
              no line connects types). y = percentage of each type's
              members passing the glucose arm, the insulin arm and their
              conjunction, dodged per type with Wilson 95% CI whiskers.
              2026-08-25 redesign: supersedes an earlier MDS-embedding-plus
              -soft-index-histogram design (see the *_lines_variant.py and
              *_pointrange_variant.py scripts for the discarded drafts and
              why the MDS panel didn't earn its place -- with only K=7/8
              medoid points, any 2D embedding looks "separated" regardless
              of whether D_s^k(w) carries clinical signal).

    python 02_production_figures.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort, clinically_normal, normal_glucose_arm, normal_insulin_arm, wilson
from stsclust.trends import waveform
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

T5 = [0, 30, 60, 90, 120]
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def load_types(var):
    d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    return np.array(r["labels"]), r["types"]


def figure_1(G, I, WG, WI, normal, col_w_in, row_h_in):
    """Atlas of waveform types, 4 x K: glucose raw / glucose waveform / insulin
    raw / insulin waveform, one column per type, largest family first.

    2026-08-25 polish pass, matching figure_2's design language exactly (see
    its docstring for the full rationale):
        - y-ticks on every panel; raw-record rows share [0, 200] on a (0,300)
          range (both variables, same as Figure_2G/2I); waveform rows share
          [-1, 0, 1] on a (-1.1, 1.1) range -- +-1 are the definitional
          bounds of the unit waveform, 0 its rest level. Tick LABELS only in
          column 0.
        - x-ticks fixed at [0, 60] on every panel, unrotated; tick LABELS
          only in the true bottom row (the insulin-waveform row).
        - every tick label at 8pt (FONT).
        - no panel titles, no axis labels, no legend. Type identity (trend,
          n, h) that used to sit in the panel title now lives once, as an
          ordered list, in fig:atlas's caption in main.tex.
        - member curves and class/type-mean curves both thinner and
          alpha < 1, mirroring figure_2's raw-row treatment for the two raw
          rows; waveform rows get the analogous gray-member/black-mean
          treatment at the same lw/alpha.
        - col_w_in/row_h_in tuned empirically (render, measure via pdfinfo,
          rescale) so the figure lands under 170mm including whitespace.
    """
    types = {v: load_types(v) for v in ("G", "I")}
    K = max(len(types[v][1]) for v in types)
    nrows = 4
    fig, ax = plt.subplots(nrows, K, figsize=(col_w_in * K, row_h_in * nrows),
                            gridspec_kw=dict(left=0.04, right=0.995, top=0.995, bottom=0.06,
                                              hspace=0.15, wspace=0.12))
    for block, (var, X, W) in enumerate((("G", G, WG), ("I", I, WI))):
        lab, tt = types[var]
        order = np.argsort([-t["n"] for t in tt])          # largest first
        raw_row, wave_row = 2 * block, 2 * block + 1
        for col in range(K):
            araw, awave = ax[raw_row, col], ax[wave_row, col]
            if col >= len(tt):
                araw.axis("off"); awave.axis("off"); continue
            l = order[col]
            idx = np.flatnonzero(lab == l); iN = idx[normal[idx]]; iA = idx[~normal[idx]]
            for x in iA: araw.plot(T5, X[x], color="C3", lw=0.2, alpha=0.12)
            for x in iN: araw.plot(T5, X[x], color="C0", lw=0.2, alpha=0.12)
            if len(iN): araw.plot(T5, X[iN].mean(0), color="C0", lw=1.1, alpha=0.85)
            if len(iA): araw.plot(T5, X[iA].mean(0), color="C3", lw=1.1, alpha=0.85)
            araw.set_ylim(0, 300)
            araw.set_xlim(T5[0] - 6, T5[-1] + 6)
            araw.set_xticks([0, 60]); araw.set_yticks([0, 200])

            for x in idx: awave.plot(T5, W[x], color="0.65", lw=0.2, alpha=0.15)
            awave.plot(T5, W[idx].mean(0), color="k", lw=1.1, alpha=0.9)
            awave.set_ylim(-1.1, 1.1)
            awave.set_xlim(T5[0] - 6, T5[-1] + 6)
            awave.set_xticks([0, 60]); awave.set_yticks([-1, 0, 1])

            for a, row in ((araw, raw_row), (awave, wave_row)):
                a.tick_params(axis="both", labelsize=FONT, length=2.0, width=0.5)
                if row != nrows - 1:
                    a.tick_params(axis="x", labelbottom=False)
                if col != 0:
                    a.tick_params(axis="y", labelleft=False)
    fig.savefig(os.path.join(FIG, "Figure_1.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, "Figure_1.png"), dpi=200, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


FONT = 8  # every tick/axis-label in figure_2 (2026-08-25 polish) and figure_3 (2026-08-25 redesign)


def figure_2(G, WG, normal, var, g, ylim, yticks, xticks, col_w_in, row_h_in):
    """Benchmark composition grid, one row per matched-count baseline (kept in
    sync with Table tab:benchmark's baseline rows -- see the module docstring
    and the 2026-08-25 notes below), one column per group, largest first.

    2026-08-25 polish pass, per author request (two rounds):
        - y-ticks on every panel, shared range per figure (glucose/insulin),
          tick LABELS only in column 0.
        - x-ticks (the protocol timepoints) on every panel, tick LABELS only
          in the bottom row.
        - every text element (tick labels) at 8pt.
        - no panel titles, no axis labels (xlabel/ylabel text), no legend.
        - member curves and class-mean curves both made thinner AND given
          alpha < 1 (previously only member curves carried any transparency;
          the bold means were fully opaque at lw~1.8-2.0).
        - col_w_in/row_h_in are tuned empirically (render, measure the tight
          bbox via pdfinfo, rescale) so that Figure_2I (g=8, the wider of the
          pair) lands well under 170mm INCLUDING whitespace; Figure_2G (g=7)
          then shares the same per-column width and comes out narrower, so a
          subplot is the same physical size in both figures.

    2026-08-25, second round -- the author's own follow-up corrections:
        - $k$-medoids $D_s(w)$ dropped (also dropped from Table tab:benchmark
          and the "eight/seven alternatives" and "seven/six baselines" counts
          in the prose -- see the cross-check note in the delivery).
        - y-ticks reduced to exactly [0, 200] (ylim widened to (0,300) on
          BOTH variables so 0 is inside range on glucose too; it previously
          started at 50).
        - x-ticks reduced to exactly [0, 60], and NO LONGER ROTATED -- two
          short labels fit unrotated even in a narrow column, unlike the
          five-timepoint set the first round needed to rotate.
        - no more per-row method-name labels in the figure itself; the
          method order is instead spelled out once, in the caption
          (fig:benchG's caption now reads "Rows, top to bottom: ...").
    """
    Gz = (G - G.mean(1, keepdims=True)) / np.maximum(G.std(1, keepdims=True), 1e-9)
    Gd = np.diff(G, 1)

    # Kept exactly in sync with Table tab:benchmark's matched-count baseline
    # rows (6 of them, after dropping k-medoids; "ours" and the self-selected
    # own-k=2 row are not part of this g-column grid). If a row is ever
    # dropped from the table, drop it here too.
    methods = {
        "k-means raw": KMeans(g, n_init=10, random_state=0).fit_predict(G),
        "k-means z-scored": KMeans(g, n_init=10, random_state=0).fit_predict(Gz),
        "k-means differences": KMeans(g, n_init=10, random_state=0).fit_predict(Gd),
        "k-means waveform": KMeans(g, n_init=10, random_state=0).fit_predict(WG),
        "GMM waveform": GaussianMixture(g, random_state=0, n_init=3).fit(WG).predict(WG),
        "Ward waveform": AgglomerativeClustering(g).fit_predict(WG),
    }
    nrows = len(methods)
    fig, ax = plt.subplots(nrows, g, figsize=(col_w_in * g, row_h_in * nrows),
                            gridspec_kw=dict(left=0.04, right=0.995, top=0.995, bottom=0.06,
                                              hspace=0.15, wspace=0.12))
    for row, (name, lab) in enumerate(methods.items()):
        fams = np.unique(lab[lab >= 0])
        order = sorted(fams, key=lambda c: -(lab == c).sum())
        for col in range(g):
            a = ax[row, col]
            if col >= len(order):
                a.axis("off"); continue
            c = order[col]; idx = np.flatnonzero(lab == c); iN = idx[normal[idx]]; iA = idx[~normal[idx]]
            for x in iA: a.plot(T5, G[x], color="C3", lw=0.2, alpha=0.12)
            for x in iN: a.plot(T5, G[x], color="C0", lw=0.2, alpha=0.12)
            if len(iN): a.plot(T5, G[iN].mean(0), color="C0", lw=1.1, alpha=0.85)
            if len(iA): a.plot(T5, G[iA].mean(0), color="C3", lw=1.1, alpha=0.85)
            a.set_ylim(*ylim)
            a.set_xlim(T5[0] - 6, T5[-1] + 6)
            a.set_xticks(xticks); a.set_yticks(yticks)
            a.tick_params(axis="both", labelsize=FONT, length=2.0, width=0.5)
            if row != nrows - 1:
                a.tick_params(axis="x", labelbottom=False)
            if col != 0:
                a.tick_params(axis="y", labelleft=False)
    fig.savefig(os.path.join(FIG, f"Figure_2{var}.pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(FIG, f"Figure_2{var}.png"), dpi=200, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


# validated 3-slot categorical palette (dataviz skill, light mode; all-pairs PASS)
ARM_COLORS = {"glucose arm": "#2a78d6", "insulin arm": "#eb6834", "conjunction": "#1baf7a"}
ARM_DODGE = {"glucose arm": -0.22, "insulin arm": 0.0, "conjunction": 0.22}


def figure_3(G, I, arms, fig_w_in, fig_h_in):
    """SUPERSEDES the 2026-08-24 MDS-scatter-plus-soft-index-histogram design
    (see 02_production_figures_lines_variant.py and
    02_production_figures_pointrange_variant.py for the two intermediate
    drafts and their rationale). 2026-08-25 replacement, following author
    discussion: an MDS embedding of only K=7/8 medoid points is close to
    guaranteed to look "separated" regardless of whether D_s^k(w) carries any
    clinical signal, so it was never a real test of anything, and the
    per-subject hat-h histogram it fed reduces, without loss for this
    figure's purpose, to the per-type pass share plotted here directly.

    One panel per variable. x: type rank (1 = largest, matching Figure_1's
    column order), nominal -- no line connects types, since rank order
    carries no metric meaning. y: percentage of each type's members passing
    the glucose arm, insulin arm and conjunction, dodged so all three are
    visible per type, with Wilson 95% CI whiskers (the three are NOT
    independent within a type -- conjunction is the intersection of the two
    arms on the same members -- see fig:arms's caption in main.tex).
    """
    cols = ["glucose arm", "insulin arm", "conjunction"]
    fig, ax = plt.subplots(1, 2, figsize=(fig_w_in, fig_h_in))
    handles = {}
    for block, var in enumerate(("G", "I")):
        lab, tt = load_types(var)
        fams = list(range(len(tt)))
        order_by_rank = sorted(fams, key=lambda l: -tt[l]["n"])  # 1 = largest
        K = len(order_by_rank)
        a = ax[block]
        for cname, passer in zip(cols, arms):
            pct, lo, hi = [], [], []
            for l in order_by_rank:
                idx = lab == l
                n = int(idx.sum()); k = int(passer[idx].sum())
                p_lo, p_hi = wilson(k, n)
                pct.append(100.0 * k / n); lo.append(100.0 * p_lo); hi.append(100.0 * p_hi)
            xs = np.arange(1, K + 1) + ARM_DODGE[cname]
            yerr = np.array([np.array(pct) - np.array(lo), np.array(hi) - np.array(pct)])
            h = a.errorbar(xs, pct, yerr=yerr, fmt="o", color=ARM_COLORS[cname], markersize=3.2,
                            elinewidth=1.0, capsize=2.0, capthick=1.0, markeredgewidth=0, alpha=0.9)
            handles[cname] = h
        a.axhline(50, color="0.55", linestyle="--", linewidth=0.8, zorder=0)
        a.set_xticks(np.arange(1, K + 1))
        a.set_xlim(0.5, K + 0.5)
        a.set_ylim(0, 100)
        a.tick_params(axis="both", labelsize=FONT, length=2.0, width=0.5)
        a.set_xlabel(f"{'glucose' if var == 'G' else 'insulin'} type (1 = largest)", fontsize=FONT)
        if block == 0:
            a.set_ylabel("% of type passing (Wilson 95% CI)", fontsize=FONT)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
    fig.legend([handles[c] for c in cols], cols, loc="upper center", ncol=3, fontsize=FONT,
               frameon=False, bbox_to_anchor=(0.5, 1.06), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure_3.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, "Figure_3.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    G, I, _ = load_cohort(); normal = clinically_normal(G, I)
    WG, WI = waveform(G), waveform(I)
    arms = (normal_glucose_arm(G), normal_insulin_arm(I), normal)
    # col_w_in/row_h_in tuned empirically (2026-08-25) so Figure_1 (K=8
    # columns, matching Figure_2I's column count) lands under 170mm; see the
    # 2026-08-25 note in figure_1's docstring.
    figure_1(G, I, WG, WI, normal, col_w_in=0.818, row_h_in=1.05)
    # col_w_in/row_h_in tuned empirically (2026-08-25) so Figure_2I (g=8, the
    # wider pair member) lands well under 170mm including whitespace; see the
    # 2026-08-25 note in figure_2's docstring. ylim now (0,300) on both
    # variables (was (50,300) on glucose) so the shared [0,200] y-ticks land
    # inside range on both.
    figure_2(G, WG, normal, "G", 7, (0, 300), [0, 200], [0, 60], col_w_in=0.818, row_h_in=0.731)
    figure_2(I, WI, normal, "I", 8, (0, 300), [0, 200], [0, 60], col_w_in=0.818, row_h_in=0.731)
    # fig_w_in/fig_h_in tuned empirically (2026-08-25) so Figure_3 lands under
    # 170mm including the top legend; see the note in figure_3's docstring.
    figure_3(G, I, arms, fig_w_in=6.94, fig_h_in=3.0)
    print("written:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()

