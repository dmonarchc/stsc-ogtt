"""Conditional analysis: does the SPECIFIC combination of glucose-type and
insulin-type predict clinical health beyond what each type predicts on its
own (marginally)? I.e., is there a glucose-type x insulin-type interaction
on the clinically-normal label, not explainable by the two marginal "health
index" effects already reported in Table II / Figure 3 -- "is a G_i-I_j
combination more likely to be unhealthy?"

Method: cell-grouped logistic regression. Restrict to subjects with both a
glucose-type and an insulin-type label at the reference setting (k=1,
eps=0.1, seed=0): 1261 of 1283, 22 excluded for being unassigned (residual)
[was 1306 of 1328 under the pre-2026-08-25 1332-row export; updated after the
data refresh -- see analysis/00_build_cohort.py]
on at least one axis. Aggregate to the 7x8=56 (G_i, I_j) cells: n_ij
subjects, k_ij of them clinically normal.

Fit an ADDITIVE model  logit(p_ij) = alpha + beta_G[i] + beta_I[j]  (no
interaction: each type's effect on health combines on the logit scale,
independent of the other axis -- this is the "no interaction" null). Its
deviance against the cell-level SATURATED model (each cell's own empirical
proportion k_ij/n_ij) is the omnibus test for "any G x I interaction on
health at all" -- the standard grouped-binomial GLM goodness-of-fit test,
equivalent to testing the glucose-type x insulin-type x health three-way
term in a saturated log-linear model for the 7x8x2 table.

All 56 cells are populated in the real data, but sparsely (10/56 have n<5,
29/56 have n<15), so the asymptotic chi-square reference for that deviance
is reported but explicitly flagged unreliable; the PRIMARY inference is a
parametric bootstrap (simulate new outcomes from the fitted additive model
with n_ij held fixed, refit, recompute the deviance, compare to that null
distribution).

Fitting is by direct numerical maximization of a lightly ridge-penalized
log-likelihood via scipy.optimize (not hand-rolled IRLS) -- validated by a
synthetic-data self-test (run automatically before the real analysis; see
self_test()) rather than a from-scratch closed-form check, since logistic
regression has no closed form even in trivial cases.

This plan was adversarially reviewed before any code was written (see
notes/CONDITIONAL_FAMILY_HEALTH.md for the review and how each point below
was addressed); known limitations are stated in the output JSON, not
glossed over:
  - single-hyperparameter-setting result (k=1, eps=0.1, seed=0); not
    checked for robustness across seeds/eps -- explicitly deferred.
  - exploratory / hypothesis-generating; per-cell flags use BH-FDR (on
    cells with n>=15 only) but are not confirmatory findings.
  - glucose-type, insulin-type and the health label are different
    functions of correlated raw glucose/insulin curves, not independent
    measurements; a positive interaction finding could partly reflect that
    shared provenance rather than a novel physiological interaction.
  - the 22 excluded (axis-unassigned) subjects are not a random subset of
    health status if being an outlier shape correlates with being
    clinically abnormal; their health rate is reported alongside the
    included subjects' so a reader can judge this.

2026-08-25 update: per author decision, the additive no-interaction model's
fitted-residual heatmap that used to be plotted here (the former Figure_4)
has been dropped -- both the panel and the logit(p_ij) = alpha + beta_G[i] +
beta_I[j] assumption it visualized were judged to cost more in unstated
assumptions than they returned in insight. Figure_4 is now produced solely
by 06_figure4_heatmap_v2.py (observed-share heatmap only, no model fit).
This script no longer touches Figures_Final/ at all -- it only writes the
statistical results below (the omnibus interaction test, bootstrap, and
per-cell diagnostics are still live findings, independent of that plotting
decision).

Writes:
    results/conditional_family_health_GxI.json

    python 05_conditional_family_health.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_cohort, clinically_normal, wilson, save

RIDGE = 1e-4        # small L2 penalty on non-intercept coefficients: stabilizes quasi-separated cells
BETA_BOUND = 12.0   # a fitted |beta| beyond this (logit scale) is flagged (quasi-)separated, not trusted
EPS = 1e-12


def load_types(var):
    d = json.load(open(os.path.join(OUT, f"waveform_types_{var}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    return np.array(r["labels"]), r["types"]


# ---------------------------------------------------------------- cell-level model

def design_matrix(cell_g, cell_i, n_g, n_i):
    """Additive-model design, one row per cell. Drops label 0 of each factor
    as the reference level. Columns: [intercept, G_1..G_{n_g-1}, I_1..I_{n_i-1}]."""
    n = len(cell_g)
    X = np.zeros((n, 1 + (n_g - 1) + (n_i - 1)))
    X[:, 0] = 1.0
    for r in range(1, n_g):
        X[:, r] = (cell_g == r)
    for r in range(1, n_i):
        X[:, n_g - 1 + r] = (cell_i == r)
    return X


def fit_additive(X, n, k, ridge=RIDGE):
    """Ridge-penalized MLE of the additive grouped-binomial model.
    Returns (beta, converged, hit_bound)."""
    p_dim = X.shape[1]

    def nll(beta):
        eta = np.clip(X @ beta, -35, 35)
        p = 1.0 / (1.0 + np.exp(-eta))
        ll = k * np.log(np.clip(p, EPS, 1)) + (n - k) * np.log(np.clip(1 - p, EPS, 1))
        return -ll.sum() + ridge * np.sum(beta[1:] ** 2)

    def grad(beta):
        eta = np.clip(X @ beta, -35, 35)
        p = 1.0 / (1.0 + np.exp(-eta))
        resid = k - n * p
        g = -(X.T @ resid)
        g[1:] += 2 * ridge * beta[1:]
        return g

    res = optimize.minimize(nll, np.zeros(p_dim), jac=grad, method="BFGS",
                             options=dict(gtol=1e-8, maxiter=1000))
    beta = res.x
    # BFGS sometimes reports status 2 ("precision loss") right at a point whose
    # gradient is already near machine-zero -- treat that as converged rather
    # than trusting the scalar success flag alone; genuine divergence/
    # separation instead shows up as a large gradient AND/OR a beta that hits
    # BETA_BOUND, both checked explicitly.
    converged = bool(res.success) or float(np.max(np.abs(grad(beta)))) < 1e-4
    hit_bound = bool(np.any(np.abs(beta) > BETA_BOUND))
    return beta, converged, hit_bound


def fitted_p(X, beta):
    eta = np.clip(X @ beta, -35, 35)
    return 1.0 / (1.0 + np.exp(-eta))


def cellwise_saturated_ll(n, k):
    p_hat = np.divide(k, n, out=np.zeros_like(n, dtype=float), where=n > 0)
    p_hat = np.clip(p_hat, EPS, 1 - EPS)
    return float(np.sum(k * np.log(p_hat) + (n - k) * np.log(1 - p_hat)))


def additive_ll(X, beta, n, k):
    p = np.clip(fitted_p(X, beta), EPS, 1 - EPS)
    return float(np.sum(k * np.log(p) + (n - k) * np.log(1 - p)))


def deviance(X, beta, n, k):
    return 2.0 * (cellwise_saturated_ll(n, k) - additive_ll(X, beta, n, k))


# ---------------------------------------------------------------- self-test (run before trusting real data)

def self_test():
    """Synthetic-data sanity check for fit_additive/deviance: (1) when the
    generating process IS additive, the fit recovers the true coefficients
    and the deviance is small/consistent with its own reference chi2; (2)
    when a strong true interaction is injected in one cell, the deviance
    grows sharply. Raises AssertionError on failure -- this must pass before
    the real analysis below is trusted."""
    rng = np.random.default_rng(12345)
    n_g, n_i = 3, 4
    cg, ci = np.meshgrid(np.arange(n_g), np.arange(n_i), indexing="ij")
    cg, ci = cg.ravel(), ci.ravel()
    X = design_matrix(cg, ci, n_g, n_i)
    true_beta = np.array([0.2, 0.9, -0.7, 0.3, -0.4, 0.6])
    n_cells = np.full(len(cg), 400)                      # large n: fit should be tight
    p_true = fitted_p(X, true_beta)
    k_cells = rng.binomial(n_cells, p_true)
    beta_hat, converged, hit_bound = fit_additive(X, n_cells.astype(float), k_cells.astype(float))
    assert converged and not hit_bound, "self-test: optimizer failed to converge cleanly"
    err = np.max(np.abs(beta_hat - true_beta))
    assert err < 0.15, f"self-test: recovered beta off by {err:.3f} (n=400/cell should be tight)"
    dev_null_true = deviance(X, beta_hat, n_cells.astype(float), k_cells.astype(float))
    df = len(cg) - np.linalg.matrix_rank(X)
    assert dev_null_true < stats.chi2.ppf(0.995, df), (
        f"self-test: deviance {dev_null_true:.2f} implausibly large for a truly-additive process (df={df})")

    # inject a strong interaction into one cell only, with large n, and confirm it's caught
    k_bad = k_cells.copy().astype(float)
    bad_cell = 0
    k_bad[bad_cell] = 20.0                                # far below what p_true predicts at n=400
    dev_with_interaction = deviance(X, beta_hat, n_cells.astype(float), k_bad)
    assert dev_with_interaction > dev_null_true + 20, "self-test: deviance did not react to an injected interaction"
    print(f"self-test OK: recovered beta max-error {err:.4f}; "
          f"null deviance {dev_null_true:.2f} (df={df}); with injected interaction {dev_with_interaction:.2f}")

    # (3) separation path: one G-level structurally pure (always normal) across
    # every cell it appears in -- fit_additive must flag hit_bound=True rather
    # than silently reporting a huge, meaningless coefficient as if it were a
    # real effect; parametric_bootstrap must discard such replicates (and,
    # separately, raise a clear RuntimeError rather than crashing on
    # np.percentile of an empty array if literally every replicate is flagged).
    n_g2, n_i2 = 2, 2
    cg2, ci2 = np.meshgrid(np.arange(n_g2), np.arange(n_i2), indexing="ij")
    cg2, ci2 = cg2.ravel(), ci2.ravel()
    Xsep = design_matrix(cg2, ci2, n_g2, n_i2)
    n_sep = np.array([600.0, 600.0, 600.0, 600.0])
    k_sep = np.array([300.0, 330.0, 600.0, 600.0])       # G-level 1 (rows 2,3) always fully passes: separated
    beta_sep, conv_sep, hit_sep = fit_additive(Xsep, n_sep, k_sep)
    assert hit_sep, "self-test: a structurally separated G-level did not trip hit_bound as expected"
    obs_dev_sep = deviance(Xsep, beta_sep, n_sep, k_sep)
    boot_sep = parametric_bootstrap(Xsep, n_sep, beta_sep, obs_dev_sep, B=200, seed=1)
    assert boot_sep["n_flagged_diverged"] >= 1, (
        "self-test: expected parametric_bootstrap to flag/discard at least some replicates near separation")
    assert boot_sep["n_used"] + boot_sep["n_flagged_diverged"] == 200
    try:
        parametric_bootstrap(Xsep, n_sep, beta_sep, obs_dev_sep, B=0, seed=1)
        raise AssertionError("self-test: parametric_bootstrap(B=0) should have raised RuntimeError, did not")
    except RuntimeError:
        pass
    print(f"self-test OK (separation path): hit_bound={hit_sep}, bootstrap flagged "
          f"{boot_sep['n_flagged_diverged']}/200 near-separated replicates; B=0 correctly raised RuntimeError")


# ---------------------------------------------------------------- aggregation + inference

def build_cells(labG, labI, normal, n_g, n_i):
    idx = labG * n_i + labI
    n_flat = np.bincount(idx, minlength=n_g * n_i).astype(float)
    k_flat = np.bincount(idx, weights=normal.astype(float), minlength=n_g * n_i)
    nz = np.flatnonzero(n_flat > 0)
    return nz // n_i, nz % n_i, n_flat[nz], k_flat[nz]


MIN_BOOTSTRAP_REPLICATES = 500  # below this, the bootstrap p-value's resolution is degraded -- warn, don't hide it


def parametric_bootstrap(X, n, beta_hat, obs_dev, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    p_hat = fitted_p(X, beta_hat)
    n_int = n.astype(int)
    boot_dev, n_flagged = [], 0
    for _ in range(B):
        k_sim = rng.binomial(n_int, p_hat).astype(float)
        beta_b, converged, hit_bound = fit_additive(X, n, k_sim)
        if not converged or hit_bound:
            n_flagged += 1
            continue
        boot_dev.append(deviance(X, beta_b, n, k_sim))
    boot_dev = np.array(boot_dev)
    n_used = len(boot_dev)
    if n_used == 0:
        raise RuntimeError(
            f"parametric_bootstrap: all {B} replicates were flagged as diverged/non-converged "
            "(quasi-separation in every simulated dataset) -- the additive model is too fragile at this "
            "cell-sparsity level for a bootstrap p-value to mean anything here. Do not silently fall back "
            "to the asymptotic chi-square; investigate the cell-size distribution instead.")
    low_res_warning = n_used < MIN_BOOTSTRAP_REPLICATES
    if low_res_warning:
        print(f"WARNING: only {n_used}/{B} bootstrap replicates converged cleanly -- p-value resolution "
              f"is degraded (finest possible p-value is 1/{n_used + 1})", file=sys.stderr)
    p_value = (1 + np.sum(boot_dev >= obs_dev)) / (1 + n_used)
    return dict(B=B, seed=seed, n_flagged_diverged=n_flagged, n_used=n_used,
                p_value=float(p_value), boot_deviance_mean=float(boot_dev.mean()),
                boot_deviance_p95=float(np.percentile(boot_dev, 95)),
                low_resolution_warning=low_res_warning,
                min_replicates_threshold=MIN_BOOTSTRAP_REPLICATES)


def bergsma_cramers_v(table):
    chi2, _, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    r, c = table.shape
    phi2 = chi2 / n
    phi2_t = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_t = r - (r - 1) ** 2 / (n - 1)
    c_t = c - (c - 1) ** 2 / (n - 1)
    v = float(np.sqrt(phi2_t / max(min(r_t - 1, c_t - 1), EPS)))
    return v, float(chi2)


def permutation_independence_test(labG, labI, n_g, n_i, B=5000, seed=0):
    """Permutation test for independence between G-type and I-type labels
    (ignoring health entirely): shuffle I-type across subjects, recompute
    the Pearson chi-square statistic, compare to the observed one. Used
    instead of the asymptotic chi-square p-value for the same sparsity
    reason as the main test."""
    rng = np.random.default_rng(seed)
    obs_table = np.bincount(labG * n_i + labI, minlength=n_g * n_i).reshape(n_g, n_i)
    v, chi2_obs = bergsma_cramers_v(obs_table)
    null = np.empty(B)
    for b in range(B):
        perm = rng.permutation(labI)
        t = np.bincount(labG * n_i + perm, minlength=n_g * n_i).reshape(n_g, n_i)
        null[b], _, _, _ = stats.chi2_contingency(t, correction=False)
    p_perm = (1 + np.sum(null >= chi2_obs)) / (1 + B)
    return dict(chi2_observed=float(chi2_obs), cramers_v_bergsma=v, p_permutation=float(p_perm), B=B, seed=seed)


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


# ---------------------------------------------------------------- main analysis

def main():
    self_test()

    G, I, _ = load_cohort()
    normal = clinically_normal(G, I)
    labG_all, ttG = load_types("G")
    labI_all, ttI = load_types("I")
    n_g, n_i = len(ttG), len(ttI)
    # size-rank numbering (1 = largest), matching Figure_1/Figure_3's convention,
    # so this analysis's type numbers mean the same thing the reader already knows
    rank_G = {l: r + 1 for r, l in enumerate(sorted(range(n_g), key=lambda l: -ttG[l]["n"]))}
    rank_I = {l: r + 1 for r, l in enumerate(sorted(range(n_i), key=lambda l: -ttI[l]["n"]))}

    both = (labG_all >= 0) & (labI_all >= 0)
    excluded = ~both
    health_included = float(normal[both].mean())
    health_excluded = float(normal[excluded].mean()) if excluded.sum() else None
    excl_ci = wilson(int(normal[excluded].sum()), int(excluded.sum())) if excluded.sum() else None

    labG, labI, norm = labG_all[both], labI_all[both], normal[both]

    # marginal sanity check: does the raw within-subset G-type health share
    # roughly reproduce the already-published Table II h (computed on the
    # full G-assigned set, a slightly different N)?
    marginal_check = []
    for i, t in enumerate(ttG):
        idx = labG == i
        if idx.sum():
            marginal_check.append(dict(type_label=i, type_rank=rank_G[i], n_here=int(idx.sum()),
                                        h_here=round(float(norm[idx].mean()), 4), h_published=t["h"]))

    cell_g, cell_i, n_cell, k_cell = build_cells(labG, labI, norm, n_g, n_i)
    X = design_matrix(cell_g, cell_i, n_g, n_i)
    beta_hat, converged, hit_bound = fit_additive(X, n_cell, k_cell)
    if not converged or hit_bound:
        print("WARNING: real-data additive fit did not converge cleanly / hit the beta bound "
              "-- treat results with caution", file=sys.stderr)

    obs_dev = deviance(X, beta_hat, n_cell, k_cell)
    df = len(cell_g) - np.linalg.matrix_rank(X)
    chi2_p_unreliable = float(stats.chi2.sf(obs_dev, df))

    boot = parametric_bootstrap(X, n_cell, beta_hat, obs_dev, B=2000, seed=0)

    # standard errors / odds ratios for the fitted main effects, from the
    # analytic (ridge-augmented) observed Fisher information at the MLE
    p_hat_cell = fitted_p(X, beta_hat)
    W = n_cell * p_hat_cell * (1 - p_hat_cell)
    hess = X.T @ (X * W[:, None])
    hess[1:, 1:] += 2 * RIDGE * np.eye(hess.shape[0] - 1)
    try:
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(beta_hat), np.nan)
    coef_names = (["intercept"] + [f"G_type_{r}_vs_0" for r in range(1, n_g)]
                  + [f"I_type_{r}_vs_0" for r in range(1, n_i)])
    coefficients = [dict(name=nm, beta=round(float(b), 4), se=round(float(s), 4) if np.isfinite(s) else None,
                          odds_ratio=round(float(np.exp(b)), 4),
                          or_ci95=[round(float(np.exp(b - 1.96 * s)), 4), round(float(np.exp(b + 1.96 * s)), 4)]
                          if np.isfinite(s) else None)
                    for nm, b, s in zip(coef_names, beta_hat, se)]

    # per-cell residual diagnostics (descriptive; BH-FDR only among n>=15 cells)
    r_ij = (k_cell - n_cell * p_hat_cell) / np.sqrt(np.clip(n_cell * p_hat_cell * (1 - p_hat_cell), EPS, None))
    reportable = n_cell >= 15
    pvals = 2 * stats.norm.sf(np.abs(r_ij[reportable]))
    qvals = bh_fdr(pvals) if reportable.sum() else np.array([])
    cells = []
    qi = 0
    for c in range(len(cell_g)):
        entry = dict(G_type_label=int(cell_g[c]), I_type_label=int(cell_i[c]),
                     G_type_rank=rank_G[int(cell_g[c])], I_type_rank=rank_I[int(cell_i[c])],
                     n=int(n_cell[c]), k_normal=int(k_cell[c]),
                     h_observed=round(float(k_cell[c] / n_cell[c]), 4),
                     h_wilson_ci=list(wilson(int(k_cell[c]), int(n_cell[c]))),
                     p_additive_predicted=round(float(p_hat_cell[c]), 4),
                     standardized_residual=round(float(r_ij[c]), 3),
                     reportable_n15=bool(reportable[c]))
        if reportable[c]:
            entry["p_value_normal_approx"] = round(float(pvals[qi]), 4)
            entry["q_value_bh_fdr"] = round(float(qvals[qi]), 4)
            qi += 1
        cells.append(entry)
    cells.sort(key=lambda e: -abs(e["standardized_residual"]))

    gi_independence = permutation_independence_test(labG, labI, n_g, n_i, B=5000, seed=0)

    result = dict(
        note="Exploratory conditional analysis: does the specific (G_type, I_type) combination predict "
             "clinical health beyond the two marginal type effects? Adversarially reviewed before "
             "implementation; see notes/CONDITIONAL_FAMILY_HEALTH.md.",
        reference_setting="k=1, eps=0.1, seed=0",
        limitations=[
            "single-hyperparameter-setting result (k=1, eps=0.1, seed=0); not checked for robustness "
            "across seeds/eps -- explicitly deferred, not silently absent",
            "exploratory / hypothesis-generating; per-cell flags use BH-FDR (n>=15 cells only) but are "
            "not confirmatory findings",
            "glucose-type, insulin-type and the health label are different functions of correlated raw "
            "glucose/insulin curves, not independent measurements -- a positive interaction finding could "
            "partly reflect that shared provenance rather than a novel physiological interaction",
            "the chi-square deviance reference below is a known-unreliable asymptotic approximation given "
            "10/56 cells have n<5 -- the parametric bootstrap p-value is the primary inference",
        ],
        n_total=int(len(labG_all)), n_excluded_axis_unassigned=int(excluded.sum()),
        n_included=int(both.sum()),
        health_rate_included=round(health_included, 4),
        health_rate_excluded=round(health_excluded, 4) if health_excluded is not None else None,
        health_rate_excluded_wilson_ci=list(excl_ci) if excl_ci else None,
        marginal_check_G_type_h_vs_published=marginal_check,
        n_glucose_types=n_g, n_insulin_types=n_i, n_cells_populated=int(len(cell_g)),
        cell_size_distribution=dict(min=int(n_cell.min()), median=float(np.median(n_cell)), max=int(n_cell.max()),
                                     n_cells_lt5=int((n_cell < 5).sum()), n_cells_lt15=int((n_cell < 15).sum())),
        additive_model=dict(converged=converged, hit_beta_bound=hit_bound, ridge=RIDGE,
                             reference_level="G_type=0, I_type=0 (first label of each axis)",
                             coefficients=coefficients),
        omnibus_interaction_test=dict(
            deviance=round(float(obs_dev), 3), df_chi2_reference=int(df),
            chi2_p_value_asymptotic_UNRELIABLE=round(chi2_p_unreliable, 4),
            parametric_bootstrap=boot,
        ),
        gi_type_independence_ignoring_health=gi_independence,
        cells_sorted_by_abs_residual=cells,
    )
    save("conditional_family_health_GxI", result)

    print(f"n_included={both.sum()} n_excluded={excluded.sum()} "
          f"health_included={health_included:.3f} health_excluded={health_excluded}")
    print(f"omnibus deviance={obs_dev:.2f} df={df} chi2_p(UNRELIABLE)={chi2_p_unreliable:.4f} "
          f"bootstrap_p={boot['p_value']:.4f} (used {boot['n_used']}/{boot['B']}, "
          f"{boot['n_flagged_diverged']} flagged/diverged)")
    print(f"G-I independence (ignoring health): chi2={gi_independence['chi2_observed']:.2f} "
          f"Cramers_V={gi_independence['cramers_v_bergsma']:.3f} "
          f"p_permutation={gi_independence['p_permutation']:.4f}")
    print("top 5 cells by |standardized residual|:")
    for e in cells[:5]:
        print(f"  G-rank{e['G_type_rank']} x I-rank{e['I_type_rank']}: n={e['n']} h_obs={e['h_observed']:.3f} "
              f"p_predicted={e['p_additive_predicted']:.3f} resid={e['standardized_residual']:+.2f}"
              + (f" q={e.get('q_value_bh_fdr')}" if e["reportable_n15"] else "  (n<15, not FDR-reportable)"))


if __name__ == "__main__":
    main()

