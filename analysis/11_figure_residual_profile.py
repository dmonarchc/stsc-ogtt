"""Figure: where the reconstruction error sits along the curve.

Replaces the per-timepoint table. Two panels, glucose and insulin, sharing the
protocol grid on x and carrying their own units on y. One line per method. House
style (figstyle.py): 180 mm wide, 8 pt, no panel titles, legend below the panels
and also written on its own for placement by hand.

Color encodes what the eta^2 column of Table I measures, not method identity:
the two partitions that cut the cohort by level (raw curves, first differences)
share one hue, the four that cut it by shape share another, and ours is drawn in
ink, heavier, since it is the reference rather than a seventh competitor. Within
a family the methods separate by line style and marker, so identity never rests
on color alone. The fasting point is exact for every method, which the shared
origin shows directly.

    python 11_figure_residual_profile.py
writes Figures_Final/Figure_S_residual_profile.{pdf,png} and
Figure_S_residual_profile_legend.pdf
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT
import figstyle as fs
import matplotlib.pyplot as plt

T5 = [0, 30, 60, 90, 120]
FIG = os.path.join(ROOT, "Figures_Final"); os.makedirs(FIG, exist_ok=True)
FONT = fs.FONT

LEVEL, SHAPE, OURS, TS = "#c2571a", "#2a6fb5", "#1a1a1a", "#3a8f4f"     # validated pair + ink + time-series methods
STYLE = {                       # method -> (color, linestyle, marker, label)
    "STSC waveform types": (OURS,  "-",   "o", "ours"),
    "k-means raw":         (LEVEL, "-",   "s", r"$k$-means, raw"),
    "k-means differences": (LEVEL, "--",  "^", r"$k$-means, differences"),
    "k-means z-scored":    (SHAPE, "-",   "v", r"$k$-means, $z$-scored"),
    "k-means waveform":    (SHAPE, "--",  "D", r"$k$-means, waveform"),
    "GMM waveform":        (SHAPE, "-.",  "P", "GMM, waveform"),
    "Ward waveform":       (SHAPE, ":",   "X", "Ward, waveform"),
    "k-Shape waveform":    (TS,    "-",   "<", r"$k$-Shape, waveform"),
    "DTW k-means waveform": (TS,   "--",  ">", r"DTW $k$-means, waveform"),
}
ORDER = list(STYLE)


def main():
    fs.use()
    d = pd.read_csv(os.path.join(OUT, "reconstruction_insample.csv")).set_index(["variable", "method"])
    fig, ax = plt.subplots(1, 2, figsize=(fs.FULL_WIDTH, 70 * fs.MM), gridspec_kw=dict(wspace=0.22))
    handles = {}
    for a, (VAR, unit) in zip(ax, (("G", r"mg/dL"), ("I", r"$\mu$U/mL"))):
        for m in ORDER:
            c, ls, mk, lab = STYLE[m]
            y = [d.loc[(VAR, m)][k] for k in ("t0", "t30", "t60", "t90", "t120")]
            first = m == "STSC waveform types"
            h, = a.plot(T5, y, color=c, linestyle=ls, marker=mk,
                        linewidth=1.9 if first else 1.0, markersize=3.6 if first else 2.6,
                        alpha=1.0 if first else 0.85, zorder=3 if first else 2,
                        markeredgecolor="white", markeredgewidth=0.35 if first else 0.25)
            handles.setdefault(lab, h)
        a.set_xticks(T5)
        a.set_xlabel("time (min)")
        a.set_ylabel(f"rms residual ({unit})")
        a.set_ylim(bottom=0)
        a.grid(axis="y", color="0.88", linewidth=0.5, zorder=0)
        a.set_axisbelow(True)

    # the legend is grouped by family, one column each: ours with the two
    # level-based methods, the four shape-based ones, the two time-series ones
    from matplotlib.lines import Line2D
    blank = Line2D([], [], color="none")
    handles[" "], handles["  "], handles["   "] = blank, blank, blank
    keys = ["ours", " ", r"$k$-means, raw", r"$k$-means, differences",
            r"$k$-means, $z$-scored", r"$k$-means, waveform", "GMM, waveform", "Ward, waveform",
            r"$k$-Shape, waveform", r"DTW $k$-means, waveform", "  ", "   "]
    H = [handles[k] for k in keys]
    L = [k if k.strip() else "" for k in keys]
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.42)
    for a, l in zip(ax, "ab"):
        bb = a.get_position()
        fig.text(bb.x0 - 0.05, bb.y1 + 0.01, l, fontweight="bold", fontsize=FONT + 1, va="bottom", ha="left")
    fig.legend(H, L, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.4, columnspacing=2.0, handletextpad=0.5, labelspacing=0.35)
    fs.save(fig, os.path.join(FIG, "Figure_S_residual_profile"))
    real = [k for k in keys if k.strip()]
    fs.save_legend([handles[k] for k in real], real,
                   os.path.join(FIG, "Figure_S_residual_profile_legend.pdf"), ncol=1)

if __name__ == "__main__":
    main()


CAPTION = (
    r"\textbf{The reconstruction error is not spread evenly along the curve.} Root-mean-square residual "
    r"of the reconstruction of Table~\ref{tab:benchmark} at each point of the protocol grid, in \si{mg/dL} "
    r"(glucose, \textbf{a}) and \si{\micro U/mL} (insulin, \textbf{b}), at the matched counts $g=7$ and $g=8$. The fasting point is exact for every method. Color "
    r"separates the partitions that cut the cohort by level (orange) from those that cut it by shape (blue) "
    r"and the two time-series methods (green); ours is in black.")

TEXFRAG = (r"""\begin{figure}[!ht]
  \centering
  \includegraphics[width=\linewidth]{Figure_S_residual_profile}
  \caption{%s}\label{fig:residual_profile}
\end{figure}
""" % CAPTION)

if __name__ == "__main__":
    out = os.path.join(OUT, "tables", "figure_residual_profile.tex")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(TEXFRAG)
    print("wrote results/tables/figure_residual_profile.tex")

