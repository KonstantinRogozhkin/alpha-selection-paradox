"""Unit tests for Simpson's paradox decomposition and time-series statistical inference."""

from __future__ import annotations

import numpy as np
import pytest

from alpha_selection.statistics import (
    cscv_pbo,
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_test,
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
