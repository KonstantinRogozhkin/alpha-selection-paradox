"""Temporal leakage, embargo contract, and synthetic end-to-end tests for Block 1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_selection.block1_numerai import (
    CohortSplit,
    build_walkforward_splits,
    run_block1_in_memory,
    validate_cohort_split,
)


def _synthetic_dates(n_train: int = 300, n_bm: int = 200) -> tuple[list[str], list[str]]:
    dates = (
        pd.date_range("2010-01-01", periods=n_train + n_bm, freq="7D").strftime("%Y-%m-%d").tolist()
    )
    return dates, dates[n_train:]


def test_embargo_contract_blocks_leakage() -> None:
    all_d, _ = _synthetic_dates(100, 100)
    bad = CohortSplit(
        window_id="W1",
        cohort_id="bad",
        design="1A_staggered",
        train_dates=tuple(all_d[:50]),
        dev_dates=tuple(all_d[55:80]),  # gap = 6 < 13!
        oos_dates=tuple(all_d[100:120]),
    )
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_cohort_split(bad, all_d, embargo=13)


def test_walkforward_splits_non_overlapping_and_leak_free() -> None:
    all_d, bm_d = _synthetic_dates(835, 394)
    splits = build_walkforward_splits(all_d, bm_d, embargo=13, oos_len=52, n_windows=5)
    assert list(splits.keys()) == ["W1", "W2", "W3", "W4", "W5"]

    seen_oos: set[str] = set()
    for wid, wlist in splits.items():
        oos = set(wlist[0].oos_dates)
        assert len(oos) == 52
        assert seen_oos.isdisjoint(oos), f"Overlapping OOS dates in {wid}"
        seen_oos |= oos
        for sp in wlist:
            validate_cohort_split(sp, all_d, embargo=13)


def test_block1_synthetic_end_to_end() -> None:
    rng = np.random.default_rng(7)
    n_pre, n_bm = 90, 90
    all_d, bm_d = _synthetic_dates(n_pre, n_bm)
    rows_per_era = 40
    n_feat = 12
    f_cols = [f"f_{i}" for i in range(n_feat)]

    records = []
    bm_set = set(bm_d)
    for d in all_d:
        x = rng.integers(0, 5, size=(rows_per_era, n_feat)).astype(np.float32)
        signal = 0.08 * (x[:, 0] - 2.0) + 0.06 * (x[:, 1] - 2.0)
        y = np.clip(0.5 + signal + rng.normal(0.0, 0.25, size=rows_per_era), 0.0, 1.0)
        y_fn = np.clip(
            0.5 + 0.06 * (x[:, 1] - 2.0) + rng.normal(0.0, 0.25, size=rows_per_era), 0.0, 1.0
        )
        bm = (
            0.5 + 0.05 * (x[:, 0] - 2.0) + rng.normal(0.0, 0.15, size=rows_per_era)
            if d in bm_set
            else np.nan
        )
        df_e = pd.DataFrame(x, columns=f_cols)
        # Include a string categorical feature matching Numerai v6.0 feature_country
        df_e["feature_country"] = rng.choice(["US", "JP", "KR", "DE"], size=rows_per_era)
        df_e["date"] = d
        df_e["target"] = y.astype(np.float32)
        df_e["target_factor_neutral_60"] = y_fn.astype(np.float32)
        df_e["target_raw_return_60"] = y.astype(np.float32)
        df_e["lgbm_jupiter_60"] = bm
        records.append(df_e)

    panel = pd.concat(records, ignore_index=True)
    fsets = {
        "small": f_cols[:6] + ["feature_country"],
        "medium": f_cols[:10] + ["feature_country"],
        "all": f_cols + ["feature_country"],
    }

    res = run_block1_in_memory(
        panel,
        fsets,
        mode="smoke",
        windows_to_run=("W2",),
        n_jobs=2,
        n_boot=100,
        embargo=4,
        oos_len=16,
        n_windows=2,
    )
    assert "W2" in res["windows"]
    for dname in ("1A_staggered", "1B_aligned_dev"):
        ddata = res["windows"]["W2"]["designs"][dname]
        assert ddata["simpson_dev_bmc_vs_oos_bmc"]["identity_error"] < 1e-13
        assert "proposed_full" in ddata["selector_results"]["K=3"]
