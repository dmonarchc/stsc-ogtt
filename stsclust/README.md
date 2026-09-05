# stsclust

Reference implementation of **STSC**: clustering short time series with discrete
Sobolev distances and sign-pattern (generalized ordinal) coarse-graining.
Companion code to the manuscript `the manuscript`; every rule mirrors the text
exactly, as hardened by a two-round adversarial math review (`math_review_log.md`).

## Install & use

```bash
pip install -e .          # dev install; tests: python -m pytest tests/
```

```python
from stsclust import STSClustering, planted_classes

X, y = planted_classes(n_series=250, n_points=5, noise=0.04)   # labeled synthetic
model = STSClustering(k=2, q=30.0, n_min=8, B=50).fit(X)
model.n_groups_            # ĝ selected by Monte-Carlo mode (no preset k)
model.labels_              # consensus labels (-1 = reported outlier)
model.outlier_frequency_   # per-series flag frequency
model.stability_           # mean pairwise ARI across replicates
```

Uneven grids: pass `t=np.array([...])` (divided differences replace scaled
forward differences). Distance only: `sobolev_distance_matrix(X, k, p, t=...)`.

## Modules

`distance` (D_s^k, length-normalized default, robust weights with floor guard) ·
`gate` (type-7 percentile gates, trend patterns, compatibility classes) ·
`cluster` (Stage 1–2 seeded growth with IQR fence/re-screen/merge + pool offer +
gate escalation; Stage 3 Monte-Carlo consensus with Hungarian medoid matching,
outlier frequencies, ARI stability) · `metrics` (D_s^k-silhouette, CH_s with
domain guards) · `synthetic` (planted shape-class generator) · `estimator`.

## Status (15 Aug 2026)

v0.1.0a0 — pipeline faithful to the reviewed spec; 9/9 tests pass (metric
axioms incl. all-triples triangle inequality, Möller-Levet equivalence,
pseudometric kernel = grid polynomials, gate behavior, synthetic recovery,
uneven-grid smoke). First honest numbers on 5-class planted shapes, default
dials, STSC *self-selecting* its group count vs. baselines *given* true k=5:
ARI 0.70 (n=5), 0.70 (n=8), 0.53 (n=12) vs. k-means 0.76-0.77. Tuning (q,
n_min, p_init) and the full E1/E2 battery are the student plan's next step —
treat current numbers as a floor, not a claim.
