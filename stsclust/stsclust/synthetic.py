"""Planted-shape-class generator, used by the test suite as a recovery fixture.

Not a benchmark reported in the paper: the manuscript benchmarks only on the cohort.
"""
from __future__ import annotations

import numpy as np

SHAPES = ("monotone", "early_peak", "late_plateau", "biphasic", "flat")


def _shape(name: str, tt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0.8, 1.2)
    if name == "monotone":  # saturating rise
        tau = rng.uniform(0.25, 0.45)
        return a * (1 - np.exp(-tt / tau))
    if name == "early_peak":  # fast peak, return to baseline
        tp = rng.uniform(0.15, 0.3)
        return a * (tt / tp) * np.exp(1 - tt / tp)
    if name == "late_plateau":  # slow rise to plateau, late mild decline
        tp = rng.uniform(0.55, 0.75)
        return a * np.clip(tt / tp, None, 1.0) * (1 - 0.2 * np.clip(tt - tp, 0, None))
    if name == "biphasic":  # double bump
        return a * (np.exp(-((tt - 0.25) ** 2) / 0.012) + 0.8 * np.exp(-((tt - 0.7) ** 2) / 0.015))
    if name == "flat":
        return a * 0.15 * np.ones_like(tt)
    raise ValueError(name)


def planted_classes(n_series: int = 300, n_points: int = 5, noise: float = 0.05,
                    classes=SHAPES, seed: int = 0):
    """Returns (X, y): series on a uniform grid over [0,1], iid Gaussian noise."""
    rng = np.random.default_rng(seed)
    tt = np.linspace(0, 1, n_points)
    X = np.empty((n_series, n_points))
    y = rng.integers(0, len(classes), n_series)
    for r in range(n_series):
        X[r] = _shape(classes[y[r]], tt, rng) + rng.normal(0, noise, n_points)
    return X, y
