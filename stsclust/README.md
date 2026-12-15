# stsclust

Reference implementation of **STSC**, a method for clustering short time series
using discrete Sobolev distances and sign-pattern (generalized ordinal)
coarse-graining.

This directory contains the reusable implementation of the STSC method used by
the manuscript replication pipeline in the parent repository.

## Package layout

```text
stsclust/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── src/
│   └── stsclust/
│       ├── __init__.py
│       ├── cluster.py
│       ├── distance.py
│       ├── estimator.py
│       ├── gate.py
│       ├── metrics.py
│       ├── synthetic.py
│       └── trends.py
└── tests/
    └── test_stsclust.py
```

The package uses a `src` layout so that the importable implementation is kept
separate from packaging metadata, tests, and repository-level analysis code.

## Installation

From this directory:

```bash
python -m pip install -e .
```

From the root of the manuscript replication repository:

```bash
python -m pip install -e stsclust
```

## Quick start

```python
from stsclust import STSClustering, planted_classes

X, y = planted_classes(
    n_series=250,
    n_points=5,
    noise=0.04,
)

model = STSClustering(
    k=2,
    q=30.0,
    n_min=8,
    B=50,
).fit(X)

print(model.n_groups_)
print(model.labels_)
print(model.outlier_frequency_)
print(model.stability_)
```

`model.labels_` uses `-1` for curves reported as outliers.

The number of groups is selected by the STSC procedure rather than supplied as
a fixed clustering target.

## Uneven sampling grids

For unevenly sampled series, provide the sampling grid through `t`:

```python
import numpy as np

t = np.array([0.0, 0.1, 0.3, 0.5, 0.8])

model = STSClustering(
    k=2,
    q=30.0,
    n_min=8,
    B=50,
    t=t,
).fit(X)
```

For distance computation only:

```python
from stsclust import sobolev_distance_matrix

D = sobolev_distance_matrix(X, k=2, t=t)
```

## Main components

- `distance` — discrete Sobolev distance computation, scaling, weighting, and
  uneven-grid support.
- `gate` — percentile gates, trend patterns, and compatibility classes.
- `cluster` — seeded cluster growth, filtering, merging, Monte Carlo consensus,
  outlier frequencies, and stability estimation.
- `metrics` — clustering metrics defined for the STSC distance representation.
- `synthetic` — labeled synthetic short-time-series generator.
- `estimator` — `STSClustering`, the high-level estimator interface.

## Tests

Run the package test suite from this directory:

```bash
python -m pytest tests
```

Or from the parent repository:

```bash
python -m pytest stsclust/tests
```

The current suite contains tests for:

- distance properties
- duplicate-series behavior
- pseudometric kernel behavior
- Möller-Levet reduction
- gate behavior
- synthetic recovery
- end-to-end estimator execution
- uneven sampling grids

## Relationship to the replication repository

This package contains the reusable implementation of the STSC method.

The parent repository contains the manuscript-specific workflow:

```text
stsclust/src/stsclust/   reusable method implementation
stsclust/tests/          package tests
analysis/                manuscript replication pipeline
run_all.sh               canonical pipeline execution order
```

Changes to the manuscript analysis should therefore remain separate from the
core implementation whenever possible.

## Status

This package is distributed as part of the public manuscript replication repository.
A standalone release and distribution through PyPI are planned as part of future development.

The implementation is installable in editable mode and the current package test
suite passes successfully. Additional API, documentation, packaging, and
release work is planned before a standalone public PyPI release.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
