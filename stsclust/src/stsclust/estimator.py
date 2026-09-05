"""sklearn-style front-end."""
from __future__ import annotations

import numpy as np

from .cluster import monte_carlo
from .distance import sobolev_distance_matrix


class STSClustering:
    """Sobolev-distance + sign-pattern clustering of short time series.

    Parameters mirror the manuscript: k (difference order), q (gate percentile),
    n_min (minimum compatibility-class size), p (norm), B/phi (Monte Carlo),
    p_init (Stage-2 seed percentile), t (uneven grid) / dt (uniform step), and
    w (per-order user weights of Eq. (6); None means w_i = 1 for every order).

    After fit, `alpha_` holds the realized weights alpha_i = w_i / s_i, with s_i
    the robust per-order scale of Eq. (7).
    """

    def __init__(self, k=2, q=30.0, n_min=10, p=2.0, B=50, phi=0.8,
                 p_init=25.0, dt=1.0, t=None, seed=0, w=None, tau=0.0, mutual=True, assign_tau=None):
        self.k, self.q, self.n_min, self.p = k, q, n_min, p
        self.B, self.phi, self.p_init = B, phi, p_init
        self.dt, self.t, self.seed = dt, t, seed
        self.w = w        # per-order user weights of Eq. (6); None means w_i = 1
        self.tau = tau    # symbolic tolerance of Stage 2b; 0 = exact classes
        self.mutual = mutual  # Stage 2b radius: mutual (min) resists chaining
        self.assign_tau = assign_tau  # Stage 2c: symbolic tolerance for the
                                      # residual pass; None = purely metric

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.D_, self.alpha_ = sobolev_distance_matrix(
            X, k=self.k, p=self.p, dt=self.dt, t=self.t, w=self.w, return_weights=True)
        res = monte_carlo(X, self.D_, tau=self.tau, mutual=self.mutual,
                          assign_tau=self.assign_tau, k=self.k, q=self.q, n_min=self.n_min,
                          B=self.B, phi=self.phi, t=self.t, p_init=self.p_init,
                          seed=self.seed)
        self.n_groups_ = res["g"]
        self.labels_ = res["labels"]
        self.outlier_frequency_ = res["p_outlier"]
        self.stability_ = res["stability"]
        self.g_distribution_ = res["g_draws"]
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
