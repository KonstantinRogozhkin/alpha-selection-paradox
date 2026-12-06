"""Unit tests for Block 2 real-market factor backtest and FF6 alpha regressions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_selection.block2_factors import (
    ols_factor_alpha,
    run_block2_backtest,
    run_block2_pitch_vs_live,
)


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
    rng = np.random.default_rng(19)
    months = pd.date_range("1975-01-31", "2006-12-31", freq="ME")
    t_len = len(months)
    bm_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    ff6 = pd.DataFrame(rng.normal(0.003, 0.03, size=(t_len, 6)), index=months, columns=bm_cols)

    # Build 24 synthetic equity factors across two inception vintages
    fac_data: dict[str, np.ndarray] = {}
    for i in range(24):
        base = rng.normal(0.002 + 0.0002 * (i % 6), 0.02, size=t_len)
        base += 0.25 * ff6["Mkt-RF"].to_numpy()
        if i >= 12:
            # Younger vintage starts in 1986
            base[: 11 * 12] = np.nan
        fac_data[f"fac_{i:02d}"] = base
    factors_df = pd.DataFrame(fac_data, index=months)

    for design in ("2A_natural_vintage", "2B_multi_lookback"):
        res = run_block2_backtest(
            factors_df,
            ff6,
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
        pf = res["selector_results"]["K=5"]["proposed_full"]
        assert "15bps" in pf["cost_sweep"]
        assert "200bps_yr" in pf["implementation_stress"]
        assert "200bps_yr" in pf["vol_matched_stress"]
        sr_0 = pf["implementation_stress"]["0bps_yr"]["sharpe"]
        sr_400 = pf["implementation_stress"]["400bps_yr"]["sharpe"]
        assert sr_400 < sr_0
        vm_0 = pf["vol_matched_stress"]["0bps_yr"]["sharpe"]
        vm_400 = pf["vol_matched_stress"]["400bps_yr"]["sharpe"]
        assert vm_400 < vm_0
        assert pf["dsr_strict_meta"]["n_trials_strict"] == 24 * 12 * 1
        assert 0.0 <= pf["dsr_strict_net200"]["dsr"] <= 1.0
        # Verify post-audit causal extension rules and vol-matched tests are computed
        assert "causal_adaptive_raw" in res["selector_results"]["K=5"]
        assert "causal_adaptive_res" in res["selector_results"]["K=5"]
        tests_k5 = res["selector_results"]["K=5"]["_tests"]
        assert "ledoit_wolf_proposed_vs_equal_all_volmatched_net200" in tests_k5
        assert "ledoit_wolf_proposed_vs_equal_all_netting_half_drag" in tests_k5
        assert len(res["proposition2_ff6_r2_tertiles"]) == 3
        assert "spearman_dev_ff6_ir_oos_hedged_alpha" in res["proposition2_ff6_r2_tertiles"][0]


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
            doc_rows.append({"Acronym": f"fac_{i:02d}", "SampleEndYear": 1990, "Year": 1992})
        else:
            doc_rows.append({"Acronym": f"fac_{i:02d}", "SampleEndYear": 2001, "Year": 2003})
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
    assert res["n_oos_years"] >= 5
    assert res["simpson_dev_ff6_ir_vs_oos_alpha"]["identity_error"] < 1e-13
    pf_weights = res["selector_results"]["K=5"]["proposed_full"]["mean_cohort_weights"]
    assert "new_pitch_insample" in pf_weights
