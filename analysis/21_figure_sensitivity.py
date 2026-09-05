"""Supplementary figure: eps x N_min heatmaps (70_) and label retention under
noise by amplitude quartile (71_). House style: 180 mm, 8 pt, no panel titles,
legend below the panels and also in a separate file.

    python analysis/21_figure_sensitivity.py
writes Figures_Final/Figure_S_sensitivity.{pdf,png} and Figure_S_sensitivity_legend.pdf.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT
import figstyle as fs
import matplotlib.pyplot as plt

FIG = os.path.join(ROOT, "figures")


def main():
    fs.use()
    hm = pd.read_csv(os.path.join(OUT, "sensitivity_eps_nmin.csv"))
    nz = pd.read_csv(os.path.join(OUT, "noise_injection.csv"))
    rf = pd.read_csv(os.path.join(OUT, "noise_injection_refit.csv"))
    fig, ax = plt.subplots(1, 4, figsize=(fs.FULL_WIDTH, 64 * fs.MM), gridspec_kw=dict(width_ratios=[1, 1, 1.1, 1.1], wspace=0.55))
    # a, b: heatmaps (glucose, insulin)
    for a, VAR in zip(ax[:2], ("G", "I")):
        d = hm[hm.variable == VAR].pivot(index="n_min", columns="eps", values="g")
        s = hm[hm.variable == VAR].pivot(index="n_min", columns="eps", values="mode_share")
        a.imshow(d.values, cmap="viridis", vmin=2, vmax=8, origin="lower", aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                a.text(j, i, f"{int(d.values[i, j])}\n{100*s.values[i, j]:.0f}%", ha="center", va="center", fontsize=5,
                       color="w" if d.values[i, j] < 6 else "k", linespacing=0.9)
        a.set_xticks(range(d.shape[1])); a.set_xticklabels([f"{e:g}" for e in d.columns], rotation=45, ha="right", rotation_mode="anchor")
        a.set_yticks(range(d.shape[0])); a.set_yticklabels([str(n) for n in d.index])
        a.set_xlabel(r"resolution $\varepsilon$"); a.set_ylabel(r"occupancy floor $N_{\min}$")
        a.plot(list(d.columns).index(0.10), list(d.index).index(15), "s", color="r", ms=13, mfc="none", mew=1.2)
        for side in ("top", "right"):
            a.spines[side].set_visible(True)
    # c, d: retention under noise (glucose, insulin)
    cols = ("#3a8f4f", "#2a6fb5", "#c2571a", "#b03030")
    handles, labels = [], []
    for a, VAR, unit in zip(ax[2:], ("G", "I"), (r"noise $\sigma$ [mg/dL]", r"noise $\sigma$ (CV)")):
        d = nz[nz.variable == VAR]
        for q, c in zip((1, 2, 3, 4), cols):
            m = d[d.quartile == q].groupby("sigma").retained.mean()
            h, = a.plot(m.index, m.values, color=c, marker="o")
            if VAR == "G":
                handles.append(h); labels.append(f"ours, quartile {q} of $A$ (smallest to largest)" if q in (1, 4) else f"ours, quartile {q} of $A$")
        m = d[d.quartile == 0].groupby("sigma").retained_kmeans.mean()
        h, = a.plot(m.index, m.values, "k--", lw=0.9)
        if VAR == "G":
            handles.append(h); labels.append("$k$-means on the waveform, all curves")
        g = rf[rf.variable == VAR].groupby("sigma").g.agg(lambda x: "/".join(str(v) for v in sorted(set(x))))
        for sg, txt in g.items():
            a.text(sg, 1.04, txt, ha="center", va="bottom", fontsize=6.5)
        a.set_ylim(0, 1.15); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a.set_xlabel(unit)
        a.set_ylabel("share keeping their type")
    labels = ["ours, $A$ quartile 1 (smallest)", "ours, $A$ quartile 2", "ours, $A$ quartile 3", "ours, $A$ quartile 4 (largest)",
              "$k$-means on the waveform, all"]
    fig.subplots_adjust(left=0.065, right=0.99, top=0.93, bottom=0.38)
    for a, l in zip(ax, "abcd"):
        bb = a.get_position()
        fig.text(bb.x0 - 0.045, bb.y1 + 0.01, l, fontweight="bold", fontsize=fs.FONT + 1, va="bottom", ha="left")
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.5, handletextpad=0.5)
    fs.save(fig, os.path.join(FIG, "Figure_S_sensitivity"))
    fs.save_legend(handles, labels, os.path.join(FIG, "Figure_S_sensitivity_legend.pdf"), ncol=1)


if __name__ == "__main__":
    main()

