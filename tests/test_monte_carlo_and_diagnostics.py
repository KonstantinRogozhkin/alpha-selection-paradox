"""Unit and contract tests for Monte Carlo validation (MC1-MC4), Block 1 v3 diagnostics
(Lo 2002 autocorrelation adjustment, 12-era Purged CSCV PBO, strict C_B* guard, Design 1B),
PROTOCOL.md immutability, PROTOCOL_ADDENDUM.md completeness, and IP hygiene.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alpha_selection.statistics import cscv_pbo

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PROTOCOL_SHA256 = "336d21117925609cb76f7b663d6c19d1865d8096a0ba86bd7152b19cc7f7d13a"


def _load_script_module(rel_path: str, module_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mc_mod = _load_script_module("scripts/run_monte_carlo.py", "run_monte_carlo_mod")
b1_mod = _load_script_module("scripts/run_block1_diagnostics.py", "run_block1_diagnostics_mod")


# ---------------------------------------------------------------------------
# 1. Protocol immutability, PROTOCOL_ADDENDUM.md, and IP hygiene
# ---------------------------------------------------------------------------


def test_protocol_sha256_is_frozen_and_addendum_complete() -> None:
    proto_path = REPO_ROOT / "PROTOCOL.md"
    assert proto_path.exists()
    actual_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    assert actual_sha == FROZEN_PROTOCOL_SHA256

    addendum_path = REPO_ROOT / "PROTOCOL_ADDENDUM.md"
    assert addendum_path.exists()
    text = addendum_path.read_text(encoding="utf-8")
    assert FROZEN_PROTOCOL_SHA256 in text
    for required_token in (
        "Open Source Asset Pricing",
        "0.92",
        "0.85",
        "0.65",
        "1,000",
        "520",
        "era_stride = 8",
        "H3",
        "Point-in-Time",
        "Confirmatory vs. Exploratory Ledger",
        "D11",
        "D12",
        "D13",
        "D14",
        "D15",
        "D16",
        "D17",
        "naive_pooled_res_cluster",
        "causal_shrinkage_cs_snr_res",
        "causal_cohort_zols_res",
        "NMV10",
    ):
        assert required_token in text, f"Missing {required_token!r} in PROTOCOL_ADDENDUM.md"


def test_strict_ip_hygiene_on_v3_owned_files() -> None:
    forbidden: list[str] = [
        r"/Users/[A-Za-z0-9._-]+",
        r"/home/[A-Za-z0-9._-]+",
        r"C:\\Users\\[A-Za-z0-9._-]+",
        r"sk-[A-Za-z0-9]{20,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
    ]
    extra = os.environ.get("AUDIT_FORBIDDEN_REGEX", "").strip()
    if extra:
        forbidden.append(extra)
    owned_paths = [
        REPO_ROOT / "scripts/run_monte_carlo.py",
        REPO_ROOT / "scripts/run_block1_diagnostics.py",
        REPO_ROOT / "PROTOCOL_ADDENDUM.md",
        REPO_ROOT / "results/monte_carlo_validation.json",
        REPO_ROOT / "results/block1/full/block1_v3_diagnostics.json",
    ]
    for fp in owned_paths:
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert re.search(pat, txt, flags=re.IGNORECASE) is None, (
                f"Forbidden pattern {pat!r} matched in {fp.name}"
            )


# ---------------------------------------------------------------------------
# 2. Monte Carlo helpers & full 10,000-trial receipt validation
# ---------------------------------------------------------------------------


def test_six_point_counterexample_exact_values() -> None:
    res = mc_mod.verify_six_point_counterexample()
    assert res["between_cov_cb"] == pytest.approx(0.0, abs=1e-12)
    assert res["within_cov_cw"] == pytest.approx(2.0, abs=1e-12)
    assert res["pearson_r_pooled"] == pytest.approx(12.0 / math.sqrt(2320.0), abs=1e-12)
    assert res["pearson_r_centered"] == pytest.approx(0.6, abs=1e-12)
    assert res["pearson_r_zscore"] == pytest.approx(2.0 / math.sqrt(5.0), abs=1e-12)
    assert res["top1_outcome_pooled"] == pytest.approx(3.0, abs=1e-12)
    assert res["top1_outcome_centered"] == pytest.approx(1.0, abs=1e-12)
    assert res["top1_outcome_zscore_tie_avg"] == pytest.approx(2.0, abs=1e-12)
    assert res["higher_global_r_picks_worse_top1"] is True
    assert res["zscore_dominates_centered_on_both_r_and_top1"] is True


def test_wishart_sufficient_stats_match_explicit_cross_section() -> None:
    rng_w = np.random.default_rng(12345)
    rng_e = np.random.default_rng(54321)
    rho = 0.85
    alpha_perp = 0.05
    beta_b = 0.05
    n_cs = 80
    n_rep = 4000

    a_w, b_w, p_w, _ = mc_mod._wishart3_cross_sectional_estimators(
        rng_w, rho, alpha_perp, beta_b=beta_b, sigma_eps=1.0, n_cs=n_cs, shape=(n_rep,)
    )

    # Explicit N_cs-row simulation
    a_e = np.empty(n_rep)
    b_e = np.empty(n_rep)
    p_e = np.empty(n_rep)
    s_scale = math.sqrt(1.0 - rho**2)
    for i in range(n_rep):
        b = rng_e.standard_normal(n_cs)
        u = rng_e.standard_normal(n_cs)
        eps = rng_e.standard_normal(n_cs)
        b -= np.mean(b)
        u -= np.mean(u)
        eps -= np.mean(eps)
        s = rho * b + s_scale * u
        y = beta_b * b + alpha_perp * s_scale * u + eps
        b_dot = float(np.dot(b, b))
        s_perp = s - (float(np.dot(b, s)) / b_dot) * b
        y_perp = y - (float(np.dot(b, y)) / b_dot) * b
        a_e[i] = float(np.dot(y_perp, s_perp) / np.dot(s_perp, s_perp))
        b_e[i] = float(np.dot(y_perp, s_perp) / n_cs)
        p_e[i] = float(np.corrcoef(y_perp, s_perp)[0, 1])

    assert np.std(a_w, ddof=1) == pytest.approx(np.std(a_e, ddof=1), rel=0.05)
    assert np.std(b_w, ddof=1) == pytest.approx(np.std(b_e, ddof=1), rel=0.05)
    assert np.std(p_w, ddof=1) == pytest.approx(np.std(p_e, ddof=1), rel=0.05)
    assert np.mean(a_w) == pytest.approx(alpha_perp, abs=0.015)


def test_monte_carlo_helpers_smoke_invariants() -> None:
    mc1 = mc_mod.run_mc1_proposition1(n_trials=300, seed=101)
    reg_by_r = {r["cb_over_cw"]: r for r in mc1["hurdle_regimes"]}
    assert reg_by_r[-2.0]["centering_beats_pooling_pearson_rate"] > 0.95
    assert reg_by_r[0.0]["centering_beats_pooling_pearson_rate"] > 0.75
    assert reg_by_r[0.25]["centering_beats_pooling_pearson_rate"] > 0.55
    assert reg_by_r[1.0]["centering_beats_pooling_pearson_rate"] < 0.15

    mc2 = mc_mod.run_mc2_proposition2_cross_sectional(n_trials=300, seed=102)
    by_rho = {r["rho"]: r for r in mc2["single_candidate_snr_by_rho"]}
    assert by_rho[0.90]["alpha_perp"]["rel_snr_vs_rho0"] == pytest.approx(
        math.sqrt(1.0 - 0.90**2), abs=0.06
    )
    assert by_rho[0.90]["max_estimator_rel_snr_spread"] < 0.03

    mc3 = mc_mod.run_mc3_proposition2_timeseries(n_trials=500, seed=103)
    assert mc3["part_a_fixed_ir_invariance"]["max_relative_sd_spread_across_r2"] < 0.05
    alpha_means = [r["empirical_mean_ir_ann"] for r in mc3["part_b_fixed_alpha_growth"]["by_r2"]]
    assert alpha_means == sorted(alpha_means)

    mc4 = mc_mod.run_mc4_proposition3_shrinkage(n_trials=300, seed=104)
    for row in mc4["regimes"]:
        if row["is_interior_lambda_star"]:
            assert row["oracle_mean_r_gain_over_best_endpoint"] > 0.0


def test_monte_carlo_validation_json_receipt() -> None:
    mc_path = REPO_ROOT / "results/monte_carlo_validation.json"
    assert mc_path.exists()
    data = json.loads(mc_path.read_text(encoding="utf-8"))
    assert data["provenance"]["n_trials"] == 10_000
    assert data["provenance"]["seed"] == 20261205
    assert data["provenance"]["protocol_sha256"] == FROZEN_PROTOCOL_SHA256

    # MC1 hurdle + dispersion checks
    reg = {r["cb_over_cw"]: r for r in data["mc1_proposition1"]["hurdle_regimes"]}
    assert reg[-2.0]["centering_beats_pooling_pearson_rate"] > 0.99
    assert reg[0.0]["centering_beats_pooling_pearson_rate"] > 0.85
    assert reg[0.25]["centering_beats_pooling_pearson_rate"] > 0.60
    assert reg[1.0]["centering_beats_pooling_pearson_rate"] < 0.05
    disp = data["mc1_proposition1"]["heterogeneous_dispersion_centering_vs_zscore"][
        "heteroskedastic_inverted_outcome"
    ]
    assert disp["top_k_divergence_centered_vs_pooled_k5_joint"] > 0.50
    assert disp["mean_top5_y_zscore"] > disp["mean_top5_y_centered"]

    # MC2 sqrt(1-rho^2) scaling (43.6% at rho=0.90) + noise ratio stabilization
    by_rho = {
        r["rho"]: r for r in data["mc2_proposition2_cross_sectional"]["single_candidate_snr_by_rho"]
    }
    for key in ("alpha_perp", "bmc", "partial_corr"):
        assert by_rho[0.90][key]["rel_snr_vs_rho0"] == pytest.approx(0.4359, abs=0.015)
    hr = data["mc2_proposition2_cross_sectional"]["heterogeneous_rho_ranking"][
        "equal_true_alpha_perp"
    ]
    assert hr["noise_sd_ratio_high_090_098_vs_low_010_040"]["alpha_perp_hat"] > 2.8
    assert hr["noise_sd_ratio_high_090_098_vs_low_010_040"]["partial_corr_hat"] == pytest.approx(
        1.0, abs=0.05
    )

    # MC3 fixed-IR invariance + T3 5-dof vs 0-dof hedged separation
    assert (
        data["mc3_proposition2_timeseries"]["part_a_fixed_ir_invariance"][
            "max_relative_sd_spread_across_r2"
        ]
        < 0.02
    )
    sc3c = data["mc3_proposition2_timeseries"]["part_c_target_mismatch_and_5dof_oos_ols"][
        "stationary_ir_5dof_and_target_mismatch"
    ]
    assert sc3c["t3_hedged_minus_ols12_5df"] > 0.03
    assert sc3c["t3_ols36_minus_ols12_5df"] > 0.05

    # MC4: SNR-damped & outcome JS-EB beat binary gate; DEV-only EB fails at C_B < 0
    agg = data["mc4_proposition3_shrinkage"]["aggregate_across_regimes"][
        "mean_pearson_regret_vs_oracle"
    ]
    assert agg["causal_damped_lambda"] < agg["binary_gate"]
    assert agg["outcome_js_eb"] < agg["binary_gate"]
    assert agg["causal_prior_shrinkage"] < 0.25 * agg["dev_only_hier_eb"]
    reg_by_cb = {r["cb_over_cw"]: r for r in data["mc4_proposition3_shrinkage"]["regimes"]}
    assert reg_by_cb[-1.5]["methods"]["dev_only_hier_eb"]["regret_r_vs_oracle"] > 0.30
    assert reg_by_cb[-1.5]["methods"]["causal_prior_shrinkage"]["regret_r_vs_oracle"] < 0.10


# ---------------------------------------------------------------------------
# 3. Lo (2002) autocorrelation inflation, non-overlapping subsampling, Purged PBO
# ---------------------------------------------------------------------------


def test_lo2002_autocorrelation_inflation_white_noise_vs_ma12() -> None:
    rng = np.random.default_rng(77)
    # 1. I.i.d. white noise: inflation factor should be ~1.0
    wn = rng.normal(0.002, 0.01, size=2000)
    d_wn = b1_mod.lo2002_sharpe_diagnostics(wn, periods_per_year=52, nw_lags=12)
    assert d_wn["lo2002_nw12_inflation_factor"] == pytest.approx(1.0, abs=0.15)
    assert abs(d_wn["lag1_autocorr"]) < 0.08

    # 2. Overlapping 12-week moving average (exact analog of 60-day Numerai target):
    # strong positive autocorrelation across lags 1..11, decaying at lag 12,
    # inflating naive sqrt(52) Sharpe by > 2x!
    raw_eps = rng.normal(0.002, 0.02, size=1200)
    kernel = np.ones(12, dtype=np.float64) / 12.0
    ma12 = np.convolve(raw_eps, kernel, mode="valid")
    d_ma = b1_mod.lo2002_sharpe_diagnostics(ma12, periods_per_year=52, nw_lags=12)
    assert d_ma["lag1_autocorr"] > 0.85
    assert d_ma["lag12_autocorr"] < 0.15
    assert d_ma["lo2002_nw12_inflation_factor"] > 2.2
    assert abs(d_ma["lo2002_nw12_sharpe"]) < abs(d_ma["naive_sharpe"]) / 2.2
    assert d_ma["ljung_box_p_value"] < 1e-10


def test_non_overlapping_subsampling_phase_offsets() -> None:
    series = np.linspace(0.001, 0.005, 260)
    res = b1_mod.non_overlapping_subsampled_bmc(series, stride=12, periods_per_year=52)
    assert res["stride_weeks"] == 12
    assert len(res["all_offsets"]) == 12
    assert res["offset_0"]["n_obs"] == 22.0
    assert res["all_offsets"][11]["n_obs"] == 21.0
    assert res["phase_summary"]["fraction_offsets_positive_mean"] == 1.0


def test_purged_cscv_pbo_matches_unpurged_and_purges_boundaries() -> None:
    rng = np.random.default_rng(99)
    t_len, n_models = 260, 12
    # Create a panel with one clear positive-skill model and 11 zero-skill peers
    mat = rng.normal(0.0, 0.01, size=(t_len, n_models))
    mat[:, 0] += 0.008

    unpurged_new = b1_mod.purged_cscv_pbo(
        mat, n_splits=10, purge_eras=0, max_combinations=252, seed=42
    )
    unpurged_ref = cscv_pbo(mat, n_splits=10, max_combinations=252, seed=42)
    assert unpurged_new["pbo"] == pytest.approx(unpurged_ref["pbo"], abs=1e-12)
    assert unpurged_new["median_logit"] == pytest.approx(unpurged_ref["median_logit"], abs=1e-12)
    assert unpurged_new["pbo"] < 0.10

    purged12 = b1_mod.purged_cscv_pbo(
        mat, n_splits=10, purge_eras=12, max_combinations=252, seed=42
    )
    assert purged12["mean_oos_eras_after_purge"] < unpurged_new["mean_oos_eras_after_purge"]
    assert purged12["min_oos_eras_after_purge"] >= 10
    assert purged12["pbo"] < 0.15

    # On an overlapping MA(12) pure-noise panel, boundary leakage artificially depresses
    # unpurged PBO below 0.50, whereas 12-era purging removes leakage and raises PBO!
    raw_noise = rng.normal(0.0, 0.02, size=(t_len + 11, 20))
    kernel = np.ones(12) / 12.0
    ma_noise = np.column_stack(
        [np.convolve(raw_noise[:, j], kernel, mode="valid") for j in range(20)]
    )
    p_unp = b1_mod.purged_cscv_pbo(ma_noise, n_splits=8, purge_eras=0, max_combinations=70, seed=7)
    p_prg = b1_mod.purged_cscv_pbo(ma_noise, n_splits=8, purge_eras=12, max_combinations=70, seed=7)
    assert p_prg["pbo"] >= p_unp["pbo"] - 0.05
    assert p_prg["mean_oos_eras_after_purge"] < p_unp["mean_oos_eras_after_purge"]


def test_strict_cb_star_is_none_when_within_cov_non_positive() -> None:
    s = np.array([1.0, 2.0, 3.0, 11.0, 12.0, 13.0])
    y_neg_w = np.array([3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    g = np.array(["A", "A", "A", "B", "B", "B"])
    dec = b1_mod._simpson_with_strict_cb_star(s, y_neg_w, g)
    assert dec["within_cov"] < 0.0
    assert dec["cb_star"] is None
    assert dec["regime_classification"] == "non_positive_within_signal"

    y_pos_w = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    dec_pos = b1_mod._simpson_with_strict_cb_star(s, y_pos_w, g)
    assert dec_pos["within_cov"] > 0.0
    assert dec_pos["cb_star"] is not None and dec_pos["cb_star"] > 0.0


def test_block1_v3_diagnostics_json_receipt() -> None:
    diag_path = REPO_ROOT / "results/block1/full/block1_v3_diagnostics.json"
    assert diag_path.exists(), "Run scripts/run_block1_diagnostics.py first."
    d = json.loads(diag_path.read_text(encoding="utf-8"))
    assert d["provenance"]["protocol_sha256"] == FROZEN_PROTOCOL_SHA256
    assert d["provenance"]["dataset"] == "numerai-public-v6.0"

    # Design 1B verification
    chk = d["design_1b_and_universe_shift"]["verification_checks"]
    assert chk["design_1b_k5_naive_pooled_corr_sharpe"] == pytest.approx(0.98, abs=0.02)
    assert chk["design_1b_k5_cohort_delta_bmc_sharpe"] == pytest.approx(-2.06, abs=0.02)
    assert chk["design_1b_k5_cohort_delta_bmc_mean_bmc"] == pytest.approx(-0.00271, abs=0.00005)
    assert chk["design_1b_k10_all_12_rules_negative"] is True
    assert chk["universe_shift_equal_all_1a_mean_bmc"] == pytest.approx(-0.00195, abs=0.00005)
    assert chk["universe_shift_equal_all_1b_mean_bmc"] == pytest.approx(-0.00327, abs=0.00005)

    # Exact per-window Simpson C_B* guard: W4 1A has C_W < 0 so cb_star MUST be None
    w4_1a = d["per_window_simpson_exact"]["1A_staggered"]["W4"]["dev_bmc_vs_oos_bmc"]
    assert w4_1a["within_cov"] < 0.0
    assert w4_1a["cb_star"] is None

    # Fixed-Model Counterfactual, High-Rho W5, Lo (2002), Politis-Romano, and Purged PBO
    cf = d["fixed_model_counterfactual"]
    assert cf["n_frozen_non_control_models"] == 35
    # Exact 3-copy replication has zero true C_B across identical models
    assert abs(
        cf["per_window"]["W5"]["staggered_full_replication_105"]["dev_bmc_vs_oos_bmc"][
            "between_cov"
        ]
    ) < 1e-12

    hr = d["real_data_high_rho_prop2_w5"]
    assert hr["pure_real_benchmark_blends"]["dev_rho_max"] > 0.95
    assert hr["calibrated_rho_grid_with_estimation_jitter"]["dev_rho_max"] > 0.96

    ac = d["autocorrelation_and_purged_pbo_260w"]
    assert ac["n_oos_weeks"] == 260
    assert ac["pool_equal_weight_bmc_lo2002"]["lo2002_nw12_inflation_factor"] > 1.0
    assert set(ac["politis_romano_block_length_sensitivity"]["pool_equal_weight_260w"].keys()) == {
        "L=6",
        "L=12",
        "L=18",
        "L=26",
    }
    pbo = ac["cscv_pbo_unpurged_vs_purged12"]
    assert "S10_purged_12eras" in pbo["model_level_260w_x_35models"]
    assert "K=5" in pbo["selector_level_260w_x_12rules"]
    assert "K=10" in pbo["selector_level_260w_x_12rules"]


def test_block2_v4_receipt_contracts() -> None:
    """Verify v4 Block 2 JSON receipt contracts: 23 rules, exploratory joint correlation-cap
    control p-value, zero full-grid DSR*>0.95 under Full Publication-PIT or NMV10@200,
    N=1 for 1/N, and active-only PBO exceeding all-rule PBO in Design 2C.
    """
    b2_path = REPO_ROOT / "results/block2/block2_results.json"
    assert b2_path.exists()
    b2 = json.loads(b2_path.read_text(encoding="utf-8"))
    assert b2["provenance"]["protocol_sha256"] == FROZEN_PROTOCOL_SHA256

    # 1. Exploratory VW-Force 2A joint benchmark (0.85) + pairwise (0.65) cap vs unfiltered residual
    vw2a_k10 = b2["universes"]["vw_force"]["2A_natural_vintage"]["selector_results"]["K=10"]
    rule_names = [k for k in vw2a_k10 if k != "_tests"]
    assert len(rule_names) == 23
    for req in (
        "naive_pooled_res_cluster",
        "centered_res_cluster",
        "causal_shrinkage_cs_snr_res",
        "causal_cohort_zols_res",
    ):
        assert req in vw2a_k10
    lw_cluster = vw2a_k10["_tests"]["ledoit_wolf_naive_res_cluster_vs_naive_pooled_bmc"]
    assert lw_cluster["p_value"] < 0.02

    # 2. Zero active rules clear full-grid DSR* > 0.95 under NMV10@200 in ANY Exec-PIT panel
    for u in ("liq_nyse20", "vw_force"):
        for d in ("2A_natural_vintage", "2B_multi_lookback"):
            k10 = b2["universes"][u][d]["selector_results"]["K=10"]
            assert k10["equal_all"]["nmv10_netting_stress"]["200bps_mo"]["dsr_n1"]["dsr"] > 0.99
            active_nmv = [
                k10[r]["nmv10_netting_stress"]["200bps_mo"]["dsr_strict"]["dsr"]
                for r in k10
                if r not in ("_tests", "equal_all")
            ]
            assert max(active_nmv) < 0.95

    # 3. Zero active rules clear full-grid DSR* > 0.95 in ANY Full Pub-PIT (pub_y < t) panel
    for u in ("liq_nyse20", "vw_force"):
        for d in ("2A_natural_vintage", "2B_multi_lookback"):
            k10 = b2["pit_pub_filtered_sensitivity"][u][d]["selector_results"]["K=10"]
            active_td = [
                k10[r]["turnover_differentiated_stress"]["200bps_yr"]["dsr_strict"]["dsr"]
                for r in k10
                if r not in ("_tests", "equal_all")
            ]
            assert max(active_td) < 0.95

    # 4. Active-only PBO strictly exceeds all-rule PBO in Design 2C VW-Force (removing 1/N anchor)
    d2c = b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"]
    pbo_all = d2c["selector_cscv_pbo"]["purged_1m"]["pbo"]
    pbo_act = d2c["selector_cscv_pbo_active_only"]["purged_1m"]["pbo"]
    assert pbo_act > pbo_all + 0.15


def test_block1_v4_all_windows_colab_receipt_contracts() -> None:
    """Verify v4 Block 1 all-window W1-W5 (260w) Colab JSON receipt contracts."""
    p = REPO_ROOT / "results/block1/full/block1_v4_all_windows_high_rho.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["provenance"]["protocol_sha256"] == FROZEN_PROTOCOL_SHA256
    assert d["provenance"]["dataset"] == "numerai-public-v6.0"
    hr = d["high_rho_prop2_all_windows_W1_W5"]
    assert hr["n_oos_weeks_total"] == 260
    assert set(hr["families"].keys()) == {
        "pure_real_benchmark_blends",
        "calibrated_rho_grid_with_estimation_jitter",
        "unified_fwl_unit_alpha_grid",
    }
    for fam in hr["families"].values():
        assert len(fam["per_window"]) == 5
        t5 = fam["stitched_260w_W1_W5"]["top5"]
        assert t5["alpha_perp_hat"]["mean_dev_rho_across_windows"] > 0.92
        assert t5["bmc_hat"]["mean_oos_bmc"] > t5["alpha_perp_hat"]["mean_oos_bmc"]
        assert (
            t5["partial_corr_hat"]["mean_spearman_vs_oos_bmc"]
            > t5["raw_corr"]["mean_spearman_vs_oos_bmc"]
        )
    fmc = d["fixed_model_counterfactual_bootstrap_cis"]["W1_to_W5_260w"]["top5"]
    assert fmc["n_weeks"] == 260
    assert "bootstrap_12w_aligned_minus_pooled_bmc" in fmc
    assert "lw_nw12_aligned_vs_pooled" in fmc


def test_h1_reversal_and_positive_interval_are_distinct_events() -> None:
    receipt = REPO_ROOT / "results/block1/full/block1_full_results.json"
    windows = json.loads(receipt.read_text())["windows"]
    reversals, positive = [], []
    for window, data in windows.items():
        design = data["designs"]["1A_staggered"]
        interval = design["bootstrap_ci_simpson_bmc_within_minus_pooled"]
        assert interval["n_boot_valid"] == 2000
        if interval["ci_low"] > 0:
            positive.append(window)
        if design["simpson_dev_bmc_vs_oos_bmc"]["sign_reversal"]:
            reversals.append(window)
    assert positive == ["W4"]
    assert reversals == ["W5"]


def test_dsr_sensitivity_matches_both_manuscripts() -> None:
    assets = _load_script_module("scripts/generate_paper_assets.py", "paper_assets")
    receipt = REPO_ROOT / "results/block2/block2_results.json"
    b2 = json.loads(receipt.read_text())
    panels = b2["universes"]["liq_nyse20"]
    pairs = []
    for design, rule in (
        ("2A_natural_vintage", "hier_bayes_res"),
        ("2B_multi_lookback", "hier_bayes_res"),
        ("2B_multi_lookback", "causal_cohort_zols_res"),
    ):
        rows = panels[design]["selector_results"]["K=10"]
        td = rows[rule]["turnover_differentiated_stress"]["200bps_yr"]
        pairs.append(assets._stress_dsr(td, passive=False))
        with pytest.raises(ValueError):
            assets._stress_dsr(dict(td, dsr_strict_all=td["dsr_strict"]), passive=False)
    assert pairs == ["0.962 / 0.936", "0.952 / 0.916", "0.972 / 0.948"]
    numeric_rows = []
    for folder in ("tables", "tables_ru"):
        table = REPO_ROOT / "paper" / folder / "tab6_implementation_stress.tex"
        lines = table.read_text().splitlines()
        numeric_rows.append([row.split(" & ")[1:] for row in lines if row.startswith("\\quad ")])
        for pair in pairs:
            assert any(row[6] == pair for row in numeric_rows[-1] if len(row) == 9)
    assert numeric_rows[0] == numeric_rows[1]


def test_publication_pit_stress_covers_22_active_rules_and_one_reference() -> None:
    receipt = REPO_ROOT / "results/block2/block2_results.json"
    b2 = json.loads(receipt.read_text())
    panels = list(b2["design_2c_pitch_vs_live"].values())
    for universe in b2["pit_pub_filtered_sensitivity"].values():
        panels.extend(universe[key] for key in ("2A_natural_vintage", "2B_multi_lookback"))
    assert len(panels) == 8
    for panel in panels:
        rows = panel["selector_results"]["K=10"]
        active = [v for k, v in rows.items() if k not in ("equal_all", "_tests")]
        assert "equal_all" in rows and len(active) == 22
        for row in active:
            for stress in (
                row["turnover_differentiated_stress"]["200bps_yr"],
                row["nmv10_netting_stress"]["200bps_mo"],
            ):
                for key in ("dsr_strict", "dsr_strict_all"):
                    assert stress[key]["dsr"] < 0.95
