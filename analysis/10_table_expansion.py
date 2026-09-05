"""Assemble the benchmark table of the main text.

The reconstruction reported is the deterministic one: given the partition, each
curve is reconstructed from the mean waveform of its own group, with no folds
and no assignment step (61_). The trend mismatch columns come from 56_, and
stability, eta^2 and the largest-group share from 33_.

    python 10_table_expansion.py
writes results/tables/benchmark_main.tex
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT

TAB = os.path.join(OUT, "tables"); os.makedirs(TAB, exist_ok=True)
NAME = {"STSC waveform types": "ours", "k-means raw": r"$k$-means, raw",
        "k-means z-scored": r"$k$-means, $z$-scored", "k-means differences": r"$k$-means, differences",
        "k-means waveform": r"$k$-means, waveform", "GMM waveform": "GMM, waveform",
        "Ward waveform": "Ward, waveform", "k-Shape waveform": r"$k$-Shape, waveform",
        "DTW k-means waveform": r"DTW $k$-means, waveform"}
ORDER = list(NAME)


def main():
    base = pd.read_csv(os.path.join(OUT, "benchmark_summary.csv")).set_index(["variable", "method"])
    mis = pd.read_csv(os.path.join(OUT, "mismatch_audit.csv")).set_index(["variable", "method"])
    ins = pd.read_csv(os.path.join(OUT, "reconstruction_insample.csv")).set_index(["variable", "method"])

    # ------------------------------------------------------------ main table
    # the caption as it stands in the manuscript; the column definitions live
    # in the text, so nothing here repeats them
    CAP_MAIN = (
        r"Benchmark at matched count ($g=7$ glucose, $g=8$ insulin; reference setting). Every method assigns "
        r"the whole cohort except ours, which leaves unassigned the $21$ glucose and $1$ insulin curves "
        r"compatible with none of the selected patterns.")
    L = [r"\begin{table}[!ht]", rf"\caption{{{CAP_MAIN}}}\label{{tab:benchmark}}",
         r"\begin{ruledtabular}", r"\begin{tabular}{lrrrr|rrr}",
         r" & \multicolumn{4}{c|}{independent of $D_s^k(w)$} & \multicolumn{3}{c}{trend mismatch (\%)} \\",
         r"\cline{2-5}\cline{6-8}",
         r"method & RMSE & stab. & $\eta^2$ & largest "
         r"& \multicolumn{1}{c}{$\varepsilon\!=\!0.1$} & \multicolumn{1}{c}{reassigned} "
         r"& \multicolumn{1}{c}{$\varepsilon\!=\!0$} \\ \hline"]
    for VAR, unit in (("G", r"glucose ($g=7$)"), ("I", r"insulin ($g=8$)")):
        L.append(rf"\multicolumn{{8}}{{l}}{{{unit}}}\\")
        L.append(rf"\emph{{no grouping}} ($g=1$) & {ins.loc[(VAR, 'no grouping')].rmse:.1f} "
                 r"& --- & --- & 100\% & --- & --- & --- \\")
        for m in ORDER:
            b, u = base.loc[(VAR, m)], mis.loc[(VAR, m)]
            L.append(f"{NAME[m]} & {ins.loc[(VAR, m)].rmse:.1f} & {b.stability:.3f} & {b.eta2_level:.3f} & "
                     f"{b.largest_pct:.1f}\\% & "
                     f"{u['pooled_eps0.1']:.1f} & {u.pooled_after_repair:.1f} & {u['pooled_eps0.0']:.1f} \\\\")
            if m == "STSC waveform types":
                L.append(r"\hline")
        if VAR == "G":
            L.append(r"\hline")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(TAB, "benchmark_main.tex"), "w").write("\n".join(L) + "\n")

    print("wrote results/tables/benchmark_main.tex")


if __name__ == "__main__":
    main()

