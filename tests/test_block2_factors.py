"""Unit tests for Block 2 real-market factor backtest, PIT zero-look-ahead invariants,
and v3 econometric upgrades.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alpha_selection.block2_factors import (
    EXPLORATORY_EXTENSION_RULES,
    ols_factor_alpha,
    run_block2_backtest,
    run_block2_pitch_vs_live,
)


def _make_synthetic_panel(
    seed: int = 19,
    start: str = "1975-01-31",
    end: str = "2006-12-31",
    n_factors: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="ME")
    t_len = len(months)
    bm_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    ff6 = pd.DataFrame(rng.normal(0.003, 0.03, size=(t_len, 6)), index=months, columns=bm_cols)

    fac_data: dict[str, np.ndarray] = {}
    doc_rows: list[dict[str, object]] = []
    for i in range(n_factors):
        base = rng.normal(0.002 + 0.0002 * (i % 6), 0.02, size=t_len)
        base += 0.25 * ff6["Mkt-RF"].to_numpy()
        if i >= n_factors // 2:
            base[: 11 * 12] = np.nan
        fac_data[f"fac_{i:02d}"] = base
        doc_rows.append(
            {
                "Acronym": f"fac_{i:02d}",
                "SampleEndYear": 1990 if i < n_factors // 2 else 1996,
                "Year": 1992 if i < n_factors // 2 else 1997,
                "Portfolio Period": 1.0 if i % 2 == 0 else 12.0,
            }
        )
    return pd.DataFrame(fac_data, index=months), ff6, pd.DataFrame(doc_rows)


def test_ols_factor_alpha_recovers_true_alpha() -> None:
    rng = np.random.default_rng(7)
    t_len = 240
    x = rng.normal(0.005, 0.03, size=(t_len, 6))
    true_alpha_m = 0.005  # 6% annualized
    y = true_alpha_m + 0.4 * x[:, 0] - 0.2 * x[:, 2] + rng.normal(0.0, 0.01, size=t_len)
    ann_a, ir, r2, bc = ols_factor_alpha(y, x)
    assert abs(ann_a - 0.06) < 0.02
    assert ir > 1.0
    assert 0.3 < r2 < 0.9
    assert abs(bc - np.sqrt(r2)) < 1e-12


def test_block2_synthetic_end_to_end() -> None:
    factors_df, ff6, sdoc = _make_synthetic_panel(seed=19)

    for design in ("2A_natural_vintage", "2B_multi_lookback"):
        res = run_block2_backtest(
            factors_df,
            ff6,
            signal_doc=sdoc,
            design=design,
            start_oos_year=1998,
            end_oos_year=2006,
            k_values=(5,),
            n_boot=200,
            seed=19,
        )
        assert res["n_oos_years"] == 9
        assert res["n_oos_months"] == 108
        assert res["simpson_dev_ff6_ir_vs_oos_alpha"]["identity_error"] < 1e-13
        assert (
            res["simpson_within_year_demeaned"]["dev_ff6_ir_vs_oos_alpha"]["identity_error"]
            < 1e-13
        )
        lam_prop3 = res["proposition3_oracle_shrinkage"]["dev_ff6_ir_vs_oos_alpha"]["lambda_star"]
        assert 0.0 <= lam_prop3 <= 1.0
        assert 1.0 <= res["effective_factor_trials"]["n_eff_trials"] <= 24.0
        assert res["selector_cscv_pbo"] is not None
        assert 0.0 <= res["selector_cscv_pbo"]["pbo"] <= 1.0
        assert 0.0 <= res["selector_cscv_pbo"]["purged_1m"]["pbo"] <= 1.0

        k5 = res["selector_results"]["K=5"]
        pf = k5["proposed_full"]
        assert "15bps" in pf["cost_sweep"]
        assert "200bps_yr" in pf["implementation_stress"]
        assert "200bps_yr" in pf["vol_matched_stress"]
        assert "200bps_yr" in pf["causal_vol_matched_stress"]
        assert "200bps_yr" in pf["turnover_weighted_stress"]
        assert 0.5 <= pf["mean_causal_leverage"] <= 4.0
        assert 0.5 <= pf["mean_drag_multiplier"] <= 1.5
        assert pf["ann_turnover_monthly_const_weight"] >= pf["ann_turnover_annual_rebal"] - 1e-12

        sr_0 = pf["implementation_stress"]["0bps_yr"]["sharpe"]
        sr_400 = pf["implementation_stress"]["400bps_yr"]["sharpe"]
        assert sr_400 < sr_0
        vm_0 = pf["vol_matched_stress"]["0bps_yr"]["sharpe"]
        vm_400 = pf["vol_matched_stress"]["400bps_yr"]["sharpe"]
        assert vm_400 < vm_0
        cvm_0 = pf["causal_vol_matched_stress"]["0bps_yr"]["sharpe"]
        cvm_400 = pf["causal_vol_matched_stress"]["400bps_yr"]["sharpe"]
        assert cvm_400 < cvm_0

        # Realized OOS diversification metrics bounded cleanly in [1, K]
        assert 1.0 <= pf["mean_n_eff_bets_oos"] <= 5.0 + 1e-9
        assert 1.0 <= pf["mean_meucci_enb_oos"] <= 5.0 + 1e-9

        # DSR variants & Lo autocorrelation-adjusted Sharpe
        assert pf["dsr_strict_meta"]["n_trials_strict"] == 24 * 12 * 1
        assert 0.0 <= pf["dsr_strict_net200"]["dsr"] <= 1.0
        assert 0.0 <= pf["dsr_eff_trials"]["dsr"] <= 1.0
        assert 0.0 <= pf["dsr_selector_grid"]["dsr"] <= 1.0
        assert math.isfinite(pf["lo_sharpe_net15"]["lo_sharpe"])

        # Exploratory v3/v4 extensions present and well-formed
        for ext_rule in EXPLORATORY_EXTENSION_RULES:
            assert ext_rule in k5
        cs_res = k5["causal_shrinkage_res"]
        assert 0.0 <= cs_res["mean_lambda"] <= 1.0
        assert len(cs_res["lambda_by_year"]) == 9
        cs_snr = k5["causal_shrinkage_cs_snr_res"]
        assert 0.0 <= cs_snr["mean_lambda"] <= 1.0
        assert len(cs_snr["lambda_by_year"]) == 9
        assert "200bps_mo" in pf["nmv10_netting_stress"]
        assert (
            pf["nmv10_netting_stress"]["300bps_mo"]["sharpe"]
            < pf["nmv10_netting_stress"]["100bps_mo"]["sharpe"]
        )
        assert k5["equal_all"]["nmv10_netting_stress"]["200bps_mo"]["netting_multiplier"] == 0.5
        assert pf["nmv10_netting_stress"]["200bps_mo"]["netting_multiplier"] == 1.0
        assert res["selector_cscv_pbo_active_only"] is not None
        assert 0.0 <= res["selector_cscv_pbo_active_only"]["purged_1m"]["pbo"] <= 1.0

        tests_k5 = k5["_tests"]
        assert "ledoit_wolf_proposed_vs_equal_all_volmatched_net200" in tests_k5
        assert "ledoit_wolf_proposed_vs_equal_all_netting_half_drag" in tests_k5
        assert "ledoit_wolf_proposed_vs_equal_all_causal_vm_net200" in tests_k5
        assert "ledoit_wolf_proposed_vs_equal_all_turnover_weighted_net200" in tests_k5
        assert "ledoit_wolf_causal_shrinkage_res_vs_equal_all" in tests_k5
        assert "ledoit_wolf_hier_bayes_res_vs_equal_all" in tests_k5
        assert "ledoit_wolf_naive_res_cluster_vs_naive_pooled_bmc" in tests_k5
        assert "ledoit_wolf_causal_shrinkage_res_vs_naive_res_cluster" in tests_k5
        assert "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_naive_res_cluster" in tests_k5
        assert "ledoit_wolf_hier_bayes_res_vs_naive_res_cluster" in tests_k5
        assert "ledoit_wolf_hier_bayes_res_vs_equal_all_nmv10_200" in tests_k5
        assert tests_k5["selector_cscv_pbo_active_only"] is not None

        assert len(res["proposition2_ff6_r2_tertiles"]) == 3
        t0 = res["proposition2_ff6_r2_tertiles"][0]
        assert "spearman_dev_ff6_ir_oos_hedged_alpha" in t0
        assert "spearman_dev_ff6_ir_oos_36m_alpha" in t0
        assert "spearman_dev_sharpe_oos_36m_alpha" in t0
        assert t0["n_36m"] > 0


def test_block2_pitch_vs_live_synthetic() -> None:
    rng = np.random.default_rng(31)
    months = pd.date_range("1980-01-31", "2008-12-31", freq="ME")
    t_len = len(months)
    bm_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    ff6 = pd.DataFrame(rng.normal(0.002, 0.03, size=(t_len, 6)), index=months, columns=bm_cols)

    fac_data: dict[str, np.ndarray] = {}
    doc_rows: list[dict[str, object]] = []
    for i in range(24):
        fac_data[f"fac_{i:02d}"] = rng.normal(0.002, 0.02, size=t_len)
        if i < 12:
            doc_rows.append(
                {
                    "Acronym": f"fac_{i:02d}",
                    "SampleEndYear": 1990,
                    "Year": 1992,
                    "Portfolio Period": 12.0,
                }
            )
        else:
            doc_rows.append(
                {
                    "Acronym": f"fac_{i:02d}",
                    "SampleEndYear": 2001,
                    "Year": 2003,
                    "Portfolio Period": 1.0,
                }
            )
    factors_df = pd.DataFrame(fac_data, index=months)
    signal_doc = pd.DataFrame(doc_rows)

    res = run_block2_pitch_vs_live(
        factors_df,
        ff6,
        signal_doc,
        start_oos_year=2002,
        end_oos_year=2008,
        k_values=(5,),
        n_boot=100,
        seed=31,
    )
    assert res["n_oos_years"] == 7
    assert res["simpson_dev_ff6_ir_vs_oos_alpha"]["identity_error"] < 1e-13
    # fac_12..23 (Year=2003) MUST NOT appear in 2002 or 2003 (pub_y < yr strictly enforced!)
    assert res["cohort_counts_by_year"]["2002"]["new_pitch_insample"] == 0
    assert res["cohort_counts_by_year"]["2003"]["new_pitch_insample"] == 0
    assert res["cohort_counts_by_year"]["2004"]["new_pitch_insample"] == 12
    assert res["n_unpublished_factor_years_removed"] == 24
    pf_weights = res["selector_results"]["K=5"]["proposed_full"]["mean_cohort_weights"]
    assert "new_pitch_insample" in pf_weights


def test_zero_lookahead_poisoning_future_oos_nans_preserves_jan1_eligibility() -> None:
    """Adversarial P0.1 test: poisoning future OOS year returns with NaNs MUST NOT alter
    January 1 eligibility, cohort counts, DEV diversification, causal leverage, or earlier
    returns — and missing selected OOS months must execute cleanly via pro-rata / 0.0 cash!
    """
    factors_df, ff6, sdoc = _make_synthetic_panel(seed=55)

    # Run clean baseline for OOS 2001..2005 (last year = 2005)
    base = run_block2_backtest(
        factors_df,
        ff6,
        signal_doc=sdoc,
        design="2A_natural_vintage",
        start_oos_year=2001,
        end_oos_year=2005,
        k_values=(5,),
        n_boot=50,
        seed=55,
        return_selection_audit=True,
    )

    # Poison the FINAL OOS year (2005): set half of the factors to NaN in months 6..11 of 2005,
    # and set ALL factors to NaN in Dec 2005 (testing 0.0 cash fallback too!)
    poisoned = factors_df.copy()
    mask_2005_h2 = (poisoned.index.year == 2005) & (poisoned.index.month >= 7)
    poisoned.loc[mask_2005_h2, poisoned.columns[:12]] = np.nan
    mask_2005_dec = (poisoned.index.year == 2005) & (poisoned.index.month == 12)
    poisoned.loc[mask_2005_dec, :] = np.nan

    res_p = run_block2_backtest(
        poisoned,
        ff6,
        signal_doc=sdoc,
        design="2A_natural_vintage",
        start_oos_year=2001,
        end_oos_year=2005,
        k_values=(5,),
        n_boot=50,
        seed=55,
        return_selection_audit=True,
    )

    # 1. Jan 1 eligibility, selected IDs, & causal vol scales in 2005 MUST be 100% identical!
    assert res_p["cohort_counts_by_year"] == base["cohort_counts_by_year"]
    assert res_p["selection_audit"][2005]["eligible_ids"] == (
        base["selection_audit"][2005]["eligible_ids"]
    )
    assert res_p["selection_audit"][2005]["selections"] == (
        base["selection_audit"][2005]["selections"]
    )
    assert res_p["causal_vol_scales"]["K=5"] == base["causal_vol_scales"]["K=5"]

    checked_rules = (
        "equal_all",
        "naive_pooled_bmc",
        "proposed_full",
        "causal_shrinkage_res",
        "hier_bayes_res",
    )
    for rule in checked_rules:
        b_m = base["selector_results"]["K=5"][rule]
        p_m = res_p["selector_results"]["K=5"][rule]
        # 2. Jan 1 DEV N_eff and causal ex-ante leverage MUST be identical (depends ONLY on < yr!)
        assert abs(p_m["mean_n_eff_bets_dev"] - b_m["mean_n_eff_bets_dev"]) < 1e-12
        assert abs(p_m["mean_causal_leverage"] - b_m["mean_causal_leverage"]) < 1e-12
        # 3. Missing selected factor-months are logged accurately
        assert p_m["n_missing_selected_factor_months"] > 0
        # 4. Returns in 2001..2004 (first 48m) + Jan-Jun 2005 (months 48..53) are IDENTICAL
        b_ret = base["monthly_returns"]["K=5"][rule]
        p_ret = res_p["monthly_returns"]["K=5"][rule]
        assert p_ret[:54] == b_ret[:54]
        # 5. Dec 2005 (all factors NaN) cleanly produces 0.0 cash return (never NaN!)
        assert p_ret[-1] == 0.0
        assert all(math.isfinite(x) for x in p_ret)


def test_zero_lookahead_unpublished_future_factors_never_enter_2c_or_pit_2a() -> None:
    """Adversarial P0.2 test: injecting ultra-high-Sharpe unpublished factors with
    SampleEndYear < yr and Year >= yr MUST leave Design 2C and pub_date_filter=True
    selections and OOS returns bit-for-bit identical!
    """
    rng = np.random.default_rng(88)
    months = pd.date_range("1980-01-31", "2007-12-31", freq="ME")
    t_len = len(months)
    bm_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    ff6 = pd.DataFrame(rng.normal(0.002, 0.03, size=(t_len, 6)), index=months, columns=bm_cols)

    fac_data: dict[str, np.ndarray] = {}
    doc_rows: list[dict[str, object]] = []
    for i in range(28):
        fac_data[f"pub_{i:02d}"] = rng.normal(0.002, 0.02, size=t_len)
        if i < 14:
            doc_rows.append(
                {
                    "Acronym": f"pub_{i:02d}",
                    "SampleEndYear": 1990,
                    "Year": 1992,
                    "Portfolio Period": 12.0,
                }
            )
        else:
            doc_rows.append(
                {
                    "Acronym": f"pub_{i:02d}",
                    "SampleEndYear": 1997,
                    "Year": 1999,
                    "Portfolio Period": 1.0,
                }
            )

    base_fac = pd.DataFrame(fac_data, index=months)
    base_doc = pd.DataFrame(doc_rows)

    # Inject 5 future unpublished "super-factors" (SampleEndYear=1998, Year=2010, huge DEV Sharpe)
    aug_data = dict(fac_data)
    aug_rows = list(doc_rows)
    for j in range(5):
        aug_data[f"future_unpub_{j}"] = rng.normal(0.04, 0.01, size=t_len)
        aug_rows.append(
            {
                "Acronym": f"future_unpub_{j}",
                "SampleEndYear": 1998,
                "Year": 2010,
                "Portfolio Period": 1.0,
            }
        )
    aug_fac = pd.DataFrame(aug_data, index=months)
    aug_doc = pd.DataFrame(aug_rows)

    # 1. Design 2C (OOS 2000..2004): all 5 future factors have pub_y=2010 >= yr -> MUST be excluded!
    res_base_2c = run_block2_pitch_vs_live(
        base_fac,
        ff6,
        base_doc,
        start_oos_year=2000,
        end_oos_year=2004,
        k_values=(5,),
        n_boot=50,
        seed=88,
        return_selection_audit=True,
    )
    res_aug_2c = run_block2_pitch_vs_live(
        aug_fac,
        ff6,
        aug_doc,
        start_oos_year=2000,
        end_oos_year=2004,
        k_values=(5,),
        n_boot=50,
        seed=88,
        return_selection_audit=True,
    )
    assert res_aug_2c["cohort_counts_by_year"] == res_base_2c["cohort_counts_by_year"]
    assert res_aug_2c["selection_audit"] == res_base_2c["selection_audit"]
    assert res_aug_2c["n_unpublished_factor_years_removed"] == (
        res_base_2c["n_unpublished_factor_years_removed"] + 5 * 5
    )
    for rule in res_base_2c["monthly_returns"]["K=5"]:
        assert res_aug_2c["monthly_returns"]["K=5"][rule] == (
            res_base_2c["monthly_returns"]["K=5"][rule]
        )

    # 2. Design 2A with pub_date_filter=True (OOS 2000..2004): future factors MUST be excluded!
    res_base_2a = run_block2_backtest(
        base_fac,
        ff6,
        signal_doc=base_doc,
        design="2A_natural_vintage",
        pub_date_filter=True,
        start_oos_year=2000,
        end_oos_year=2004,
        k_values=(5,),
        n_boot=50,
        seed=88,
        return_selection_audit=True,
    )
    res_aug_2a = run_block2_backtest(
        aug_fac,
        ff6,
        signal_doc=aug_doc,
        design="2A_natural_vintage",
        pub_date_filter=True,
        start_oos_year=2000,
        end_oos_year=2004,
        k_values=(5,),
        n_boot=50,
        seed=88,
        return_selection_audit=True,
    )
    assert res_aug_2a["pub_date_filter"] is True
    assert res_aug_2a["cohort_counts_by_year"] == res_base_2a["cohort_counts_by_year"]
    assert res_aug_2a["selection_audit"] == res_base_2a["selection_audit"]
    for rule in res_base_2a["monthly_returns"]["K=5"]:
        assert res_aug_2a["monthly_returns"]["K=5"][rule] == (
            res_base_2a["monthly_returns"]["K=5"][rule]
        )
