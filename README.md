# stsc-ogtt: replication material for *Using waveform types, discrete Sobolev distances, and trend compatibility to cluster short time series of clinical data*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217803.svg)](https://doi.org/10.5281/zenodo.25217803)

This repository contains the code needed to run the manuscript replication pipeline.

Reproducing the exact numerical results, tables, and figures reported in the manuscript requires the full clinical cohort, which cannot be distributed.

`data/` provides sample/synthetic data in the expected input format, and `data/make_sample_data.py` can generate a synthetic cohort so that the complete pipeline can be exercised end to end. The private clinical cohort is not distributed as part of this repository.

With the sample or synthetic data, all scripts can be executed and the complete workflow can be tested. Only the full clinical cohort reproduces the values reported in the paper.

## Layout

```text
LICENSE             repository licensing overview
LICENSES/           detailed license texts
    MIT.txt         MIT license for source code
    CC-BY-4.0.txt   CC BY 4.0 license for research materials
CITATION.cff        citation metadata
requirements.txt    compatibility entry point for experiment installation
stsclust/           installable implementation of the method
    pyproject.toml  package metadata and dependency declarations
    README.md       package documentation and usage
    src/stsclust/   package implementation
    tests/          package tests
analysis/           replication scripts, numbered by execution order
benchmarks/         DIB-C, the precursor compared in Sec. VII
data/               sample/synthetic cohort and data generator
results/            generated JSON, CSV, and LaTeX tables
figures/            primary generated figures
run_all.sh          canonical end-to-end execution order
```

`stsclust/` is kept as a self-contained Python project. The replication scripts under `analysis/` use that implementation but remain separate from the package itself.

For package-specific installation, usage, API notes, and tests, see [`stsclust/README.md`](stsclust/README.md).

## Setup

### Python version

The replication pipeline was tested and validated with **Python 3.12**.

The installable `stsclust` package declares **Python >= 3.10** in `stsclust/pyproject.toml`. The experimental dependency set should be installed using Python 3.12 as recommended below; the package minimum does not imply that every experimental dependency supports Python 3.10.

For reproducing the environment used to validate the manuscript results, **Python 3.12 is recommended**.

### Linux / macOS

```bash
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "./stsclust[experiments,dev]"
python -m pip check
python -m pytest stsclust/tests -v
```

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e "./stsclust[experiments,dev]"
python -m pip check
python -m pytest stsclust/tests -v
```

Run the setup commands from the repository root. The editable installation uses the local `stsclust/` project, not a separately installed copy of the package.

The package tests are optional for running the replication pipeline, but they provide a quick check that the core implementation is working correctly. To install the package and experimental dependencies without the development tools, use:

```bash
python -m pip install -e "./stsclust[experiments]"
```

For the library alone, use:

```bash
python -m pip install -e ./stsclust
```

The compatibility command `python -m pip install -r requirements.txt` also installs the local package with the experimental dependencies. It is an alternative to the experimental installation command above, not an additional step.

### Dependencies

All direct package dependencies are declared in [`stsclust/pyproject.toml`](stsclust/pyproject.toml), which is the single source of truth for installation:

- **Core:** NumPy, SciPy, and scikit-learn.
- **`experiments` extra:** manuscript-specific versions of the core dependencies, together with pandas, matplotlib, tslearn, and openpyxl (used for reading the original clinical export in `analysis/00_build_cohort.py`).
- **`dev` extra:** pytest and ruff.

The `experiments` extra preserves the following version pins from the original manuscript requirements:

| Dependency | Version |
|---|---|
| NumPy | `2.2.6` |
| SciPy | `1.15.3` |
| scikit-learn | `1.7.2` |
| tslearn | `0.9.0` |
| pandas | `>=2.2` |
| matplotlib | `>=3.9` |
| openpyxl | `>=3.1` |

The original manuscript requirements fixed the first four versions. The remaining three use minimum versions, and transitive dependencies are resolved by pip. These specifications are not a complete lock of the historical manuscript environment.

Newer versions of scikit-learn may change the random initialization of k-means and GMM, causing some benchmark values to move in the third decimal place.

The updated installation procedure was validated on Windows with Python 3.12.10: `pip check` reported no broken requirements, all seven declared core/experimental dependencies could be imported, and all nine package tests passed. The complete scientific pipeline was previously validated for the `v0.3.0` baseline; it was not rerun as part of this packaging update.

## Data

### Data availability

The full clinical OGTT cohort is private and cannot be publicly distributed. This restriction applies both to the original clinical export and to any processed files containing patient-level clinical data. Neither the repository nor its public archival releases should include these restricted data or outputs that disclose individual patient information.

The public sample/synthetic workflow is provided to validate the computational implementation without access to the private cohort. Synthetic results must not be interpreted as the clinical results reported in the manuscript. Exact numerical reproduction requires the restricted clinical cohort.

### Data format

The expected input file, `data/cleaned_data.npz`, contains:

- `G`: glycemia curves, shape `(N, 5)`, in mg/dL
- `I`: insulinemia curves, shape `(N, 5)`, in uU/mL
- `normal_primary`: boolean clinical classification of length `N`
- `t`: sampling grid at 0, 30, 60, 90, and 120 minutes

The full clinical cohort contains 1283 paired five-point OGTT curves.

`analysis/00_build_cohort.py` documents how `cleaned_data.npz` was constructed from the original clinical export, including the cleaning rule and clinical criterion. The raw clinical source file cannot be distributed, so this script is retained for provenance and is not part of the public replication run.

The operative clinical criterion is implemented in `analysis/common.py` as `clinically_normal`.

If no `data/cleaned_data.npz` file is available, a synthetic cohort can be generated with:

```bash
python data/make_sample_data.py
```

The synthetic cohort has `N=600` and follows the expected input structure. Its purpose is to exercise the complete computational pipeline, not to reproduce the clinical results of the manuscript.

## Run

The canonical execution order is defined in `run_all.sh`.

```bash
./run_all.sh
```

A specific Python executable can also be supplied:

```bash
PYTHON=python3 ./run_all.sh
```

The script first checks whether `data/cleaned_data.npz` exists. If it does not, `data/make_sample_data.py` generates the synthetic cohort automatically.

With the full clinical cohort, the complete run takes approximately 2 hours on a laptop. Most of the runtime is spent in:

- `09_visual_benchmark.py`, where k-Shape and DTW k-means are repeatedly refit for the stability estimates
- the Appendix D sweeps:
  `14_group_count_sweep.py` through `16_gap_under_our_distance.py`

Individual scripts can also be run directly:

```bash
python analysis/NN_name.py
```

provided that their upstream outputs have already been generated.

`run_all.sh` is the canonical source of truth for execution order.

## Pipeline order

The replication pipeline runs in the following order:

```text
01_waveform_types.py
01_waveform_types.py --variable I
02_production_figures.py
03_production_figures_fig1_aux.py
04_classconditional_check.py
05_conditional_family_health.py
06_figure4_heatmap_v2.py
07_reconstruction_insample.py
08_mismatch_audit.py
09_visual_benchmark.py
10_table_expansion.py
11_figure_residual_profile.py
12_dibc_pooled.py
13_ours_reference_point.py
14_group_count_sweep.py
15_group_count_penalty.py
16_gap_under_our_distance.py
17_combined_grid_figure.py
18_sensitivity.py
19_noise_injection.py
20_synthetic.py
21_figure_sensitivity.py
```

`01_waveform_types.py` is run once for glucose and once for insulin.

`00_build_cohort.py` precedes this sequence conceptually, but requires the private raw clinical export and is therefore retained for provenance rather than included in `run_all.sh`.

## What each script backs

| script | part of the paper |
|---|---|
| `01_waveform_types` | the 7 glucose and 8 insulin types, Table II, the plateau in eps, and the k=2 refinement (Sec. VI) |
| `02_production_figures`, `03_production_figures_fig1_aux` | Figs. 1 and 2; benchmark atlases (Figs. S1, S2) |
| `04_classconditional_check` | class-restricted rerun (Sec. VI) |
| `05_conditional_family_health`, `06_figure4_heatmap_v2` | Cramer's V, additive logistic model, and Fig. 3 |
| `07_reconstruction_insample`, `08_mismatch_audit`, `09_visual_benchmark`, `10_table_expansion` | Table I, one column block each; `10_table_expansion` writes `results/tables/benchmark_main.tex` |
| `11_figure_residual_profile` | Fig. S3 |
| `12_dibc_pooled` + `benchmarks/dibc.py` | DIB-C comparison in Sec. VII |
| `13_ours_reference_point`, `14_group_count_sweep`, `15_group_count_penalty`, `16_gap_under_our_distance`, `17_combined_grid_figure` | Appendix D and Fig. S4 |
| `18_sensitivity`, `19_noise_injection`, `20_synthetic`, `21_figure_sensitivity` | Appendix E and its two figures |

`common.py` contains the shared data paths, manuscript parameters, clinical criterion, and the two time-series benchmark methods used in Table I.

`figstyle.py` contains the shared figure styling.

The benchmark table is assembled from multiple scripts that independently refit the same partitions. As a consistency check, `results/benchmark_summary.csv`, generated by `09_visual_benchmark.py`, and `results/reconstruction_insample.csv`, generated by `07_reconstruction_insample.py`, must agree on `eta2_level` and `largest_pct` for every method.

Agreement between these outputs helps verify that the relevant benchmark calculations were generated under the same pipeline configuration.

## Expected values with the full cohort

With the full clinical cohort, the manuscript reports:

- 7 glucose waveform types
- 8 insulin waveform types
- `k=1`
- `eps=0.1`
- `N_min=15`
- glucose coverage: 0.984
- insulin coverage: 0.999
- residual curves: 21 glucose and 1 insulin

Representative Table I values for the proposed method include:

- RMSE: 15.9 / 24.1
- stability: 0.818 / 0.738
- eta^2: 0.262 / 0.025

Additional reported values include:

- Cramer's V: 0.350
- deviance: 57.80 on 42 degrees of freedom

With the sample or synthetic cohort, group counts, metrics, tables, and figures will differ. This is expected.

## Release status

`v0.3.0` establishes the current reproducibility baseline for the STSC-OGTT repository.

The complete pipeline has been tested end to end using the local installable `stsclust` package and the analysis sequence defined in `run_all.sh`.

The repository is structured to support manuscript reproducibility, implementation validation, and inspection of the computational workflow while keeping both the raw and processed private clinical data outside public version control.

Generated outputs are excluded from version control where appropriate, and the public sample/synthetic data workflow can be used to exercise the complete pipeline without access to the private clinical cohort.

Future releases may include maintenance, documentation, testing, and reproducibility improvements without changing the role of `v0.3.0` as the current clean research baseline.

A versioned archival release of the repository is planned for Zenodo. The archive will contain the software, replication scripts, documentation, synthetic/sample materials cleared for public distribution, and research outputs cleared for public release. The restricted clinical data will not be included. GitHub remains the development repository; the Zenodo release will provide a fixed, citable snapshot. Its DOI will be added when the archive is published.

## Contact

For questions regarding the repository, implementation, or reproducibility:

- **Daniel Cisternas** — Maintainer and Developer  
  Email: [cisternasdelriodaniel@gmail.com](mailto:cisternasdelriodaniel@gmail.com)

For scientific correspondence regarding the manuscript and methodology:

- **Seba Contreras** — Corresponding Author  
  Email: [contreras@buaa.edu.cn](mailto:contreras@buaa.edu.cn)

## Citation

If you use this software or replication material, please cite the manuscript:

*Using waveform types, discrete Sobolev distances, and trend compatibility to cluster short time series of clinical data* (2026). arXiv preprint, arXiv:2611.33623.

- Preprint: <https://arxiv.org/abs/2611.33623>
- DOI: [10.48550/arXiv.2611.33623](https://doi.org/10.48550/arXiv.2611.33623)

For complete citation metadata, including the authors, see [`CITATION.cff`](CITATION.cff).

The DOI of the versioned Zenodo software archive will be added separately once it is available.

For package documentation and usage, see [`stsclust/README.md`](stsclust/README.md).

## License

Source code and software are released under the [MIT License](LICENSES/MIT.txt).

Publicly released analysis outputs, figures, tables, and other research materials are released under the [Creative Commons Attribution 4.0 International License](LICENSES/CC-BY-4.0.txt), subject to any separately stated third-party rights or restrictions.

Neither the MIT license nor the CC BY 4.0 license grants access to or permission to use, redistribute, or publish the private clinical cohort, its raw export, or processed patient-level clinical data. These data are not covered by the repository's public licenses. Only research materials cleared for public release are included in the public distribution.

See [`LICENSE`](LICENSE) for the repository licensing overview.
