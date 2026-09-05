#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper from data/cleaned_data.npz.
# Order matters: each script reads the results of the ones before it.
set -e
cd "$(dirname "$0")"
P=${PYTHON:-python}
[ -f data/cleaned_data.npz ] || $P data/make_sample_data.py
$P analysis/01_waveform_types.py --variable G      # types, Table II, eps plateau, k=2 refinement
$P analysis/01_waveform_types.py --variable I
$P analysis/02_production_figures.py                # Figure_1, Figure_3 (Figs. 1 and 2) and the atlases Figure_2G/2I (Figs. S1, S2)
$P analysis/03_production_figures_fig1_aux.py
$P analysis/04_classconditional_check.py            # class-restricted rerun (Sec. VI)
$P analysis/05_conditional_family_health.py         # Cramer's V, additive logistic model (Sec. VI)
$P analysis/06_figure4_heatmap_v2.py                # Figure_4 (Fig. 3)
$P analysis/07_reconstruction_insample.py           # Table I: RMSE
$P analysis/08_mismatch_audit.py                    # Table I: trend mismatch
$P analysis/09_visual_benchmark.py                  # Table I: stability, eta^2, largest (slow: k-Shape, DTW)
$P analysis/10_table_expansion.py                   # results/tables/benchmark_main.tex
$P analysis/11_figure_residual_profile.py           # Figure S3
$P analysis/12_dibc_pooled.py                       # the DIB-C sentence of Sec. VII
$P analysis/13_ours_reference_point.py             # Appendix D
$P analysis/14_group_count_sweep.py
$P analysis/15_group_count_penalty.py
$P analysis/16_gap_under_our_distance.py
$P analysis/17_combined_grid_figure.py              # Figure S4
$P analysis/18_sensitivity.py                       # Appendix E
$P analysis/19_noise_injection.py
$P analysis/20_synthetic.py
$P analysis/21_figure_sensitivity.py                # the two figures of Appendix E

