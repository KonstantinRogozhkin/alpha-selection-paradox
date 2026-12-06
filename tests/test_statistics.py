"""Unit tests for Simpson's paradox decomposition and time-series statistical inference."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alpha_selection.statistics import (
    adaptive_cohort_shrinkage_scores,
    cscv_pbo,
    deflated_sharpe_ratio,
    effective_independent_trials,
    hierarchical_empirical_bayes_scores,
    ledoit_wolf_sharpe_test,
    lo_autocorr_adjusted_sharpe,
    lo_autocorr_sharpe,
    meucci_pca_enb,
    optimal_cohort_shrinkage_lambda,
    purged_cscv_pbo,
    simpson_covariance_decomposition,
    time_block_bootstrap_ci,
)


def test_simpson_covariance_identity_and_reversal() -> None:
    rng = np.random.default_rng(7)
    n_g = 60
    # Cohort A: low DEV scores (hard benchmark), high OOS outcomes, positive within slope
    s_a = rng.normal(-0.003, 0.001, size=n_g)
    y_a = 0.008 + 0.5 * (s_a + 0.003) + rng.normal(0.0, 0.0004, size=n_g)
    # Cohort B: high DEV scores (easy benchmark), low OOS outcomes, positive within slope
    s_b = rng.normal(+0.003, 0.001, size=n_g)
    y_b = 0.002 + 0.5 * (s_b - 0.003) + rng.normal(0.0, 0.0004, size=n_g)

    s = np.concatenate([s_a, s_b])
    y = np.concatenate([y_a, y_b])
    g = np.array(["S3"] * n_g + ["S4"] * n_g)

    dec = simpson_covariance_decomposition(s, y, g)
    assert dec["identity_error"] < 1e-14
    assert dec["score_var_identity_error"] < 1e-14
    assert dec["within_cov"] > 0.0
    assert dec["between_cov"] < 0.0
    assert dec["total_cov"] < 0.0
    assert dec["sign_reversal"] is True
    assert dec["variance_attenuation"] is True
    assert dec["pooled_spearman_rho"] < 0.0
    assert dec["weighted_within_spearman_rho"] > 0.4


def test_simpson_variance_attenuation_when_cb_is_zero() -> None:
    """Verify Proposition 1 attenuation hurdle C_B* even when C_B == 0 and V_{S,B} > 0."""
    rng = np.random.default_rng(17)
    n_g = 80
    # Inflated Cohort A (mean S = 2.0) vs Cohort B (mean S = 0.5), identical mean OOS Y = 1.0
    s_a = rng.normal(0.0, 0.3, size=n_g)
    s_a = s_a - np.mean(s_a) + 2.0
    s_b = rng.normal(0.0, 0.3, size=n_g)
    s_b = s_b - np.mean(s_b) + 0.5
    y_a = 1.0 + 0.6 * (s_a - 2.0) + rng.normal(0.0, 0.1, size=n_g)
    y_a = y_a - np.mean(y_a) + 1.0
    y_b = 1.0 + 0.6 * (s_b - 0.5) + rng.normal(0.0, 0.1, size=n_g)
    y_b = y_b - np.mean(y_b) + 1.0

    dec = simpson_covariance_decomposition(
        np.concatenate([s_a, s_b]),
        np.concatenate([y_a, y_b]),
        np.array(["A"] * n_g + ["B"] * n_g),
    )
    assert dec["identity_error"] < 1e-14
    assert dec["score_var_identity_error"] < 1e-14
    assert abs(float(dec["between_cov"])) < 1e-14  # C_B == 0
    assert float(dec["cb_attenuation_threshold"]) > 0.0
    assert dec["variance_attenuation"] is True
    assert float(dec["cohort_centered_pearson_r"]) > float(dec["pooled_pearson_r"]) + 0.3


def test_simpson_cb_threshold_is_nan_when_cw_nonpositive() -> None:
    """Proposition 1 guard: C_B* MUST be NaN (never negative) whenever C_W <= 0."""
    # Case 1: Strictly negative C_W < 0
    s_neg = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    y_neg = np.array([3.0, 2.0, 1.0, 6.0, 5.0, 4.0])
    g = np.array(["A", "A", "A", "B", "B", "B"])
    dec_neg = simpson_covariance_decomposition(s_neg, y_neg, g)
    assert float(dec_neg["within_cov"]) < 0.0
    assert math.isnan(float(dec_neg["cb_attenuation_threshold"]))
    assert dec_neg["variance_attenuation"] is False

    # Case 2: Exactly zero C_W == 0
    s_zero = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    y_zero = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    dec_zero = simpson_covariance_decomposition(s_zero, y_zero, g)
    assert abs(float(dec_zero["within_cov"])) < 1e-14
    assert math.isnan(float(dec_zero["cb_attenuation_threshold"]))
    assert dec_zero["variance_attenuation"] is False


def test_exact_topk_counterexample_correlation_vs_top1_oos() -> None:
    """Exact heteroskedastic counterexample: C_B = 0, Pearson r jumps 0.249 -> 0.600,
    yet cohort-centered Top-1 OOS drops from 3 to 1!
    """
    s = np.array([10.0, 11.0, 12.0, 0.0, 3.0, 6.0])
    y = np.array([-3.0, 0.0, 3.0, -1.0, 0.0, 1.0])
    g = np.array(["A", "A", "A", "B", "B", "B"])

    dec = simpson_covariance_decomposition(s, y, g)
    assert dec["identity_error"] < 1e-14
    assert abs(float(dec["between_cov"])) < 1e-14
    assert abs(float(dec["within_cov"]) - 2.0) < 1e-14
    assert abs(float(dec["pooled_pearson_r"]) - (6.0 / math.sqrt(580.0))) < 1e-12
    assert abs(float(dec["pooled_pearson_r"]) - 0.24913643956) < 1e-6
    assert abs(float(dec["cohort_centered_pearson_r"]) - 0.600) < 1e-12

    # Top-1 under raw pooled score selects s=12 (cohort A) -> y = +3
    top1_pooled_y = float(y[int(np.argmax(s))])
    assert top1_pooled_y == 3.0

    # Top-1 under cohort-centered score selects s=6 (6 - 3 = +3 > 12 - 11 = +1) -> y = +1
    s_centered = np.array([s[i] - np.mean(s[g == g[i]]) for i in range(len(s))])
    top1_centered_y = float(y[int(np.argmax(s_centered))])
    assert top1_centered_y == 1.0
    assert top1_centered_y < top1_pooled_y


def test_proposition3_optimal_cohort_shrinkage_lambda_optimality() -> None:
    """Verify Proposition 3 exact closed-form lambda* beats or equals both endpoints."""
    rng = np.random.default_rng(123)
    n_g = 120

    # Regime 1: Interior optimum 0 < lambda* < 1 (moderate positive C_B, large V_{S,B})
    s_a = rng.normal(0.0, 0.5, size=n_g)
    s_b = rng.normal(3.0, 0.5, size=n_g)
    y_a = 0.0 + 0.8 * s_a + rng.normal(0.0, 0.3, size=n_g)
    y_b = 0.6 + 0.8 * (s_b - 3.0) + rng.normal(0.0, 0.3, size=n_g)
    s = np.concatenate([s_a, s_b])
    y = np.concatenate([y_a, y_b])
    g = np.array(["A"] * n_g + ["B"] * n_g)

    opt = optimal_cohort_shrinkage_lambda(s, y, g)
    assert 0.05 < opt["lambda_star"] < 0.95
    best_ep = max(opt["pooled_pearson_r"], opt["cohort_centered_pearson_r"])
    assert opt["shrunk_pearson_r"] >= best_ep - 1e-12
    assert opt["shrunk_pearson_r"] > opt["pooled_pearson_r"] + 0.01
    assert opt["shrunk_pearson_r"] > opt["cohort_centered_pearson_r"] + 0.005

    # Also verify simpson_covariance_decomposition exposes matching lambda_star & optimal r
    dec = simpson_covariance_decomposition(s, y, g)
    assert abs(float(dec["lambda_star"]) - opt["lambda_star"]) < 1e-14
    assert abs(float(dec["shrinkage_optimal_pearson_r"]) - opt["shrunk_pearson_r"]) < 1e-14

    # Numerical grid verification that lambda* maximizes Corr(S^(lambda), Y) over [0, 1]
    mu_s = float(np.mean(s))
    mu_sg = np.array([np.mean(s[g == gi]) for gi in g])
    for lam_grid in np.linspace(0.0, 1.0, 41):
        s_grid = (s - mu_sg) + lam_grid * (mu_sg - mu_s)
        r_grid = float(np.corrcoef(s_grid, y)[0, 1])
        assert opt["shrunk_pearson_r"] >= r_grid - 1e-12

    # Regime 2: Negative C_B < 0 -> lambda* == 0.0
    y_rev = np.concatenate([2.0 + 0.8 * s_a, -1.0 + 0.8 * (s_b - 3.0)])
    opt_neg = optimal_cohort_shrinkage_lambda(s, y_rev, g)
    assert opt_neg["lambda_star"] == 0.0
    assert abs(opt_neg["shrunk_pearson_r"] - opt_neg["cohort_centered_pearson_r"]) < 1e-12

    # Regime 3: Strong positive C_B -> lambda* == 1.0
    y_pos = np.concatenate([0.0 + 0.2 * s_a, 5.0 + 0.2 * (s_b - 3.0)])
    opt_pos = optimal_cohort_shrinkage_lambda(s, y_pos, g)
    assert opt_pos["lambda_star"] == 1.0
    assert abs(opt_pos["shrunk_pearson_r"] - opt_pos["pooled_pearson_r"]) < 1e-12

    # Regime 4: C_W <= 0, C_B > 0 -> lambda* == 1.0
    s_cw_neg = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    y_cw_neg = np.array([1.0, 0.0, -1.0, 11.0, 10.0, 9.0])
    g_small = np.array(["A", "A", "A", "B", "B", "B"])
    opt_cw_neg = optimal_cohort_shrinkage_lambda(s_cw_neg, y_cw_neg, g_small)
    assert opt_cw_neg["within_cov"] < 0.0
    assert opt_cw_neg["between_cov"] > 0.0
    assert opt_cw_neg["lambda_star"] == 1.0


def test_effective_independent_trials_spectral_identities() -> None:
    # Identity matrix -> N_eff == N
    res_id = effective_independent_trials(np.eye(10), is_corr_matrix=True)
    assert abs(res_id["n_eff_trials"] - 10.0) < 1e-12

    # All-ones matrix -> N_eff == 1
    res_one = effective_independent_trials(np.ones((10, 10)), is_corr_matrix=True)
    assert abs(res_one["n_eff_trials"] - 1.0) < 1e-12

    # 4 orthogonal clusters of 5 identical trials -> exact N_eff == 4.0
    block = np.ones((5, 5), dtype=np.float64)
    r_block = np.zeros((20, 20), dtype=np.float64)
    for c in range(4):
        r_block[c * 5 : (c + 1) * 5, c * 5 : (c + 1) * 5] = block
    res_blk = effective_independent_trials(r_block, is_corr_matrix=True)
    assert abs(res_blk["n_eff_trials"] - 4.0) < 1e-12

    # Return matrix with NaNs
    rng = np.random.default_rng(77)
    base = rng.normal(0.0, 0.02, size=(120, 4))
    mat = np.column_stack([base[:, i % 4] + rng.normal(0.0, 0.002, size=120) for i in range(16)])
    mat[:10, 0] = np.nan
    res_mat = effective_independent_trials(mat, is_corr_matrix=False)
    assert 3.5 < res_mat["n_eff_trials"] < 5.0


def test_lo_autocorr_adjusted_sharpe() -> None:
    rng = np.random.default_rng(42)
    t_len = 400
    eps = rng.normal(0.005, 0.02, size=t_len)

    # lags=0 must match i.i.d. Sharpe identically
    res_0 = lo_autocorr_adjusted_sharpe(eps, periods_per_year=12, lags=0)
    assert abs(res_0["lo_sharpe"] - res_0["iid_sharpe"]) < 1e-12
    assert abs(res_0["lrv_variance_ratio"] - 1.0) < 1e-12

    # Strong positive AR(1) (phi=0.6): LRV > short-run variance -> lo_sharpe < iid_sharpe
    r_ar = np.empty(t_len, dtype=np.float64)
    r_ar[0] = eps[0]
    for t in range(1, t_len):
        r_ar[t] = 0.004 + 0.6 * (r_ar[t - 1] - 0.004) + rng.normal(0.0, 0.015)
    res_ar = lo_autocorr_adjusted_sharpe(r_ar, periods_per_year=12, lags=11)
    assert res_ar["rho_1"] > 0.4
    assert res_ar["lrv_variance_ratio"] > 2.0
    assert res_ar["lo_sharpe"] < res_ar["iid_sharpe"] * 0.75


def test_time_block_bootstrap_and_ledoit_wolf() -> None:
    rng = np.random.default_rng(11)
    t_len = 200
    r_strong = rng.normal(0.012, 0.02, size=t_len)
    r_weak = rng.normal(0.000, 0.02, size=t_len)

    ci = time_block_bootstrap_ci(
        r_strong,
        lambda x: float(np.mean(x)),
        mean_block_len=6.0,
        n_boot=1000,
        seed=11,
    )
    assert ci["ci_low"] > 0.0
    assert ci["ci_low"] < ci["point"] < ci["ci_high"]

    lw = ledoit_wolf_sharpe_test(r_strong, r_weak, periods_per_year=52)
    assert lw["delta_sr"] > 0.0
    assert lw["p_value"] < 0.01

    dsr = deflated_sharpe_ratio(r_strong, n_trials=50, periods_per_year=52)
    assert 0.0 <= dsr["dsr"] <= 1.0
    assert dsr["dsr"] > 0.95


def test_cscv_pbo_detects_noise_vs_signal() -> None:
    rng = np.random.default_rng(99)
    # Pure noise models -> PBO near 0.5
    noise_mat = rng.normal(0.0, 0.01, size=(96, 16))
    res_noise = cscv_pbo(noise_mat, n_splits=8, max_combinations=200, seed=99)
    assert 0.2 <= res_noise["pbo"] <= 0.8

    # One dominant true signal model -> PBO near 0
    sig_mat = rng.normal(0.0, 0.01, size=(96, 16))
    sig_mat[:, 0] += 0.015
    res_sig = cscv_pbo(sig_mat, n_splits=8, max_combinations=200, seed=99)
    assert res_sig["pbo"] < 0.05
    assert res_sig["mean_oos_relative_rank"] > 0.85


def test_simpson_raises_on_tiny_sample() -> None:
    with pytest.raises(ValueError):
        simpson_covariance_decomposition(
            np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array(["a", "a"])
        )


def test_adaptive_shrinkage_and_hierarchical_empirical_bayes() -> None:
    s = np.array([1.0, 2.0, 3.0, 10.0, 14.0, 18.0, np.nan])
    g = np.array(["A", "A", "A", "B", "B", "B", "B"])

    s0 = adaptive_cohort_shrinkage_scores(s, g, 0.0)
    assert math.isnan(s0[-1])
    assert np.allclose(s0[:3], [-1.0, 0.0, 1.0])
    assert np.allclose(s0[3:6], [-4.0, 0.0, 4.0])

    s1 = adaptive_cohort_shrinkage_scores(s, g, 1.0)
    mu_all = float(np.nanmean(s))
    assert np.allclose(s1[:6], s[:6] - mu_all)

    # Hierarchical Empirical-Bayes shrinks cohort means by B_g and excess dispersion by W_g
    eb = hierarchical_empirical_bayes_scores(s, g)
    assert math.isnan(eb[-1])
    # Cohort A mean=2, var=2/3; Cohort B mean=14, var=32/3 -> V_SW=17/3, V_SB=36
    # B_g = 36 / (36 + (17/3)/3) = 324 / 341
    b_g = 36.0 / (36.0 + (17.0 / 3.0) / 3.0)
    mu_a_eb = 8.0 + b_g * (2.0 - 8.0)
    mu_b_eb = 8.0 + b_g * (14.0 - 8.0)
    assert abs(float(np.mean(eb[:3])) - mu_a_eb) < 1e-12
    assert abs(float(np.mean(eb[3:6])) - mu_b_eb) < 1e-12
    # High-dispersion Cohort B (var=32/3 > V_SW=17/3) has deviations shrunk by (17/3)/(32/3)
    expected_w_b = 17.0 / 32.0
    assert abs((eb[5] - mu_b_eb) - expected_w_b * 4.0) < 1e-12
    # Low-dispersion Cohort A (var=2/3 < V_SW) keeps W_A = 1.0
    assert abs((eb[2] - mu_a_eb) - 1.0) < 1e-12

    # JKP-style obs_counts reliability: shorter DEV history T_i=36 shrinks harder than T_i=180
    s_t = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    g_t = np.array(["A", "A", "A", "B", "B", "B"])
    obs_t = np.array([36.0, 36.0, 36.0, 180.0, 180.0, 180.0])
    eb_t = hierarchical_empirical_bayes_scores(s_t, g_t, obs_counts=obs_t, period_scale=12.0)
    assert np.all(np.isfinite(eb_t))
    assert (eb_t[2] - eb_t[0]) < (eb_t[5] - eb_t[3])


def test_meucci_pca_enb_purged_pbo_and_lo_alias() -> None:
    # Uncorrelated equal-vol -> ENB == K
    assert abs(meucci_pca_enb(np.eye(5)) - 5.0) < 1e-12
    # Perfectly collinear -> ENB == 1
    assert abs(meucci_pca_enb(np.ones((5, 5))) - 1.0) < 1e-12
    # Unequal-vol diagonal: dominant high-vol sleeve reduces ENB strictly below K
    cov_uneq = np.diag([16.0, 1.0, 1.0, 1.0])
    p = np.array([16.0, 1.0, 1.0, 1.0]) / 19.0
    expected_enb = math.exp(-float(np.sum(p * np.log(p))))
    assert abs(meucci_pca_enb(cov_uneq) - expected_enb) < 1e-12
    assert 1.0 < expected_enb < 2.0

    # Auto-detection of correlation matrix without explicit is_corr_matrix flag
    res_auto = effective_independent_trials(np.eye(6))
    assert abs(res_auto["n_eff_trials"] - 6.0) < 1e-12

    # Purged CSCV-PBO: purge_gap=0 matches cscv_pbo, purge_gap=2 detects signal vs noise
    rng = np.random.default_rng(71)
    sig_mat = rng.normal(0.0, 0.01, size=(120, 10))
    sig_mat[:, 0] += 0.015
    p0 = purged_cscv_pbo(sig_mat, n_splits=8, purge_gap=0, max_combinations=200, seed=71)
    c0 = cscv_pbo(sig_mat, n_splits=8, purge_gap=0, max_combinations=200, seed=71)
    assert p0["pbo"] == c0["pbo"]
    p2 = purged_cscv_pbo(sig_mat, n_splits=8, purge_gap=2, max_combinations=200, seed=71)
    assert p2["purge_gap"] == 2.0
    assert p2["pbo"] < 0.05

    # Lo alias parity
    r = rng.normal(0.005, 0.02, size=120)
    assert lo_autocorr_sharpe(r, periods_per_year=12, max_lag=6) == lo_autocorr_adjusted_sharpe(
        r, periods_per_year=12, lags=6
    )
