"""Tests: metric axioms (property-based), Möller-Levet equivalence, kernel of the
pseudometric, gate behavior, pipeline smoke + synthetic recovery sanity."""
import numpy as np
import pytest

from stsclust import (STSClustering, planted_classes, sobolev_distance_matrix,
                      trend_patterns)
from stsclust.distance import scaled_differences

RNG = np.random.default_rng(42)


def rand_X(N=40, n=6):
    return RNG.normal(0, 1, (N, n)) * 10 + 100


class TestMetricAxioms:
    def test_axioms(self):
        X = rand_X()
        D = sobolev_distance_matrix(X, k=2)
        assert np.all(D >= 0)
        assert np.allclose(D, D.T)
        assert np.allclose(np.diag(D), 0)
        # identity of indiscernibles (alpha_0 > 0): off-diagonal strictly positive
        assert D[np.triu_indices_from(D, 1)].min() > 0
        # triangle inequality, all triples
        N = len(D)
        for a in range(N):
            viol = D[a][None, :] - (D[a][:, None] + D)  # D[a,c] - (D[a,b]+D[b,c])
            assert viol.max() <= 1e-9

    def test_duplicate_rows_zero(self):
        X = rand_X(10)
        X[3] = X[7]
        D = sobolev_distance_matrix(X, k=2)
        assert D[3, 7] == pytest.approx(0, abs=1e-12)

    def test_pseudometric_kernel_grid_polynomials(self):
        # w = (0,0,1): null space must contain differences by degree-<=1 polynomials
        X = rand_X(6, 7)
        tgrid = np.arange(7.0)
        Y = X + (3.0 + 2.0 * tgrid)[None, :]  # add linear polynomial to every row
        with pytest.warns(UserWarning):
            D = sobolev_distance_matrix(np.vstack([X, Y]), k=2, w=np.array([0, 0, 1.0]))
        for r in range(6):
            assert D[r, 6 + r] == pytest.approx(0, abs=1e-9)


class TestMollerLevet:
    def test_reduction(self):
        X = rand_X(15, 5)
        # plain norms, k=1, alpha=(0,1): equals sqrt(sum slope mismatch^2), dt=1
        D = sobolev_distance_matrix(X, k=1, w=np.array([0, 1.0]),
                                    length_normalize=False)
        # rebuild alpha=1 (undo s_1 scaling)
        s1 = np.median(np.abs(np.diff(X, axis=1)))
        d_sts = np.sqrt(((np.diff(X[:, None, :], axis=2) -
                          np.diff(X[None, :, :], axis=2)) ** 2).sum(axis=2))
        assert np.allclose(D * s1, d_sts, rtol=1e-10)


class TestGate:
    def test_q0_is_raw_sign(self):
        X = rand_X(20, 5)
        pats = trend_patterns(X, k=1, q=0.0)
        assert np.array_equal(pats, np.sign(np.diff(X, axis=1)).astype(int))

    def test_pattern_dim(self):
        X = rand_X(20, 5)
        n, k = 5, 2
        pats = trend_patterns(X, k=k, q=30.0)
        assert pats.shape[1] == k * n - k * (k + 1) // 2

    def test_gate_monotone(self):
        X = rand_X(50, 5)
        z30 = (trend_patterns(X, k=2, q=30.0) == 0).mean()
        z70 = (trend_patterns(X, k=2, q=70.0) == 0).mean()
        assert z70 > z30  # higher percentile gates more symbols to 0


class TestPipeline:
    def test_smoke_and_recovery(self):
        X, y = planted_classes(n_series=250, n_points=8, noise=0.04, seed=1)
        model = STSClustering(k=2, q=30.0, n_min=8, B=24, seed=1).fit(X)
        assert model.n_groups_ >= 2
        lab = model.labels_
        ok = lab >= 0
        from sklearn.metrics import adjusted_rand_score
        ari = adjusted_rand_score(y[ok], lab[ok])
        assert ari > 0.3, f"ARI too low: {ari:.3f}"
        assert 0 <= model.outlier_frequency_.min() and model.outlier_frequency_.max() <= 1

    def test_uneven_grid_runs(self):
        X, _ = planted_classes(n_series=60, n_points=6, noise=0.03, seed=2)
        t = np.array([0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
        D = sobolev_distance_matrix(X, k=2, t=t)
        assert np.all(np.isfinite(D)) and np.allclose(D, D.T)
