# stsc-ogtt: replication material for *Using waveform types, discrete Sobolev distances, and trend compatibility to cluster short time series of clinical data*

Everything needed to reproduce the numbers, tables and figures of the manuscript,
and nothing else. The clinical cohort (1283 paired five-point OGTTs) cannot be
shared; `data/` holds a sample in the same format, and `data/make_sample_data.py`
writes a synthetic one so that every script runs end to end. With either, the
scripts run; only with the full cohort do they return the values of the paper.

## Layout

    stsclust/        installable method package (MIT license)
        src/stsclust/  package implementation
        tests/         package tests
    analysis/        one script per part of the paper, run in the order of run_all.sh
    benchmarks/      DIB-C, the precursor compared in Sec. VII
    data/            cleaned_data.npz (sample or synthetic) and the generator
    results/         what the scripts write: JSON, CSV, results/tables/*.tex
    figures/         what the scripts draw
    run_all.sh       the whole chain, in order

## Setup

    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pip install -e stsclust
    pytest stsclust/tests                                   # optional, ~1 min

Versions in `requirements.txt` are the ones behind every number in the paper
(numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, tslearn 0.9.0). Newer versions
of scikit-learn change the random initialization of k-means and GMM, and the
benchmark columns move in the third decimal.

## Data

`data/cleaned_data.npz` holds `G` and `I`, float arrays of shape (N, 5) with the
glycemia (mg/dL) and insulinemia (uU/mL) at 0, 30, 60, 90 and 120 min,
`normal_primary`, a boolean of length N with the clinical criterion of Sec. V,
and `t`, the grid. `analysis/00_build_cohort.py` documents how the file was
built from the raw export (cleaning rule and criterion); it needs the raw file
and is kept for provenance only. `analysis/common.clinically_normal` is the
criterion itself.

    python data/make_sample_data.py        # synthetic cohort, N=600, if no data file is present

## Run

    ./run_all.sh                            # or: PYTHON=python3 ./run_all.sh

About 2 h on a laptop with the full cohort, most of it in
`09_visual_benchmark.py` (k-Shape and DTW k-means refit 110 times each for the
stability column) and in the Appendix D sweeps (`41_`--`43_`). Every script also
runs standalone (`python analysis/NN_name.py`) once the ones before it have run.

## What each script backs

| script | part of the paper |
|---|---|
| `01_waveform_types` | the 7 glucose and 8 insulin types, Table II, the plateau in eps, the k=2 refinement (Sec. VI) |
| `02_production_figures`, `_fig1_aux` | Figs. 1 and 2; the benchmark atlases (Figs. S1, S2) |
| `04_classconditional_check` | the class-restricted rerun (Sec. VI) |
| `05_conditional_family_health`, `06_figure4_heatmap_v2` | Cramer's V, the additive logistic model, Fig. 3 |
| `07_reconstruction_insample`, `08_mismatch_audit`, `09_visual_benchmark`, `10_table_expansion` | Table I, one column block each; `57_` writes `results/tables/benchmark_main.tex` |
| `11_figure_residual_profile` | Fig. S3 |
| `12_dibc_pooled` + `benchmarks/dibc.py` | the DIB-C sentence of Sec. VII |
| `13_ours_reference_point`, `41_`, `42_`, `43_`, `17_combined_grid_figure` | Appendix D and Fig. S4 |
| `18_sensitivity`, `19_noise_injection`, `20_synthetic`, `21_figure_sensitivity` | Appendix E and its two figures |

`common.py` holds the data path, the parameters of the paper, the clinical
criterion, and the two time-series methods of Table I; `figstyle.py` the figure
style. The benchmark table is assembled from three scripts that refit the same
partitions independently; `results/benchmark_summary.csv` (from `33_`) and
`results/reconstruction_insample.csv` (from `61_`) must agree on `eta2_level`
and `largest_pct` for every method, which is the check that the three ran in
the same environment.

## Expected values with the full cohort

7 glucose and 8 insulin types at k=1, eps=0.1, N_min=15 (coverage 0.984 and
0.999; residual 21 and 1 curves); Table I as printed in the paper, e.g. ours
RMSE 15.9 / 24.1, stability 0.818 / 0.738, eta^2 0.262 / 0.025; Cramer's V 0.350;
deviance 57.80 on 42 degrees of freedom. With the synthetic data the counts and
values differ, and that is expected.

## Citation

See `stsclust/CITATION.cff`. The code is released under the MIT license.

