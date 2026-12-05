"""Unit and parity tests for public scoring and portfolio metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numerai_tools import scoring as nts

from alpha_selection.metrics import (
    correlation_contribution,
    effective_number_of_bets,
    numerai_corr,
    per_era_scores,
    portfolio_metrics,
    rank_blend,
)


def test_exact_parity_with_numerai_tools() -> None:
    rng = np.random.default_rng(123)
    n = 1500
    idx = pd.RangeIndex(n)
    preds = pd.DataFrame(
        {
            "m1": rng.normal(size=n),
            "m2": rng.choice([0.1, 0.2, 0.5, 0.8], size=n),  # includes ties
        },
        index=idx,
    )
    bench = pd.Series(rng.normal(size=n), index=idx, name="bench")
    targets = pd.Series(
        rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n, p=[0.05, 0.2, 0.5, 0.2, 0.05]),
        index=idx,
        name="target",
    )

    ref_corr = nts.numerai_corr(preds, targets)
    ref_bmc = nts.correlation_contribution(preds, bench, targets)

    for col in ("m1", "m2"):
        got_corr = numerai_corr(preds[col].to_numpy(), targets.to_numpy())
        got_bmc = correlation_contribution(
            preds[col].to_numpy(), bench.to_numpy(), targets.to_numpy()
        )
        assert abs(got_corr - float(ref_corr[col])) < 1e-12
        assert abs(got_bmc - float(ref_bmc[col])) < 1e-12

    dates = pd.Series(["2025-01-03"] * n, index=idx)
    sc = per_era_scores(preds, targets, bench, dates)
    for col in ("m1", "m2"):
        assert abs(float(sc["corr"].loc["2025-01-03", col]) - float(ref_corr[col])) < 1e-12
        assert abs(float(sc["bmc"].loc["2025-01-03", col]) - float(ref_bmc[col])) < 1e-12


def test_effective_number_of_bets_bounds() -> None:
    # Identical models -> Neff == 1.0
    r_id = np.ones((4, 4))
    res_id = effective_number_of_bets(r_id)
    assert res_id["n_eff_bets"] == pytest.approx(1.0, abs=1e-9)
    assert res_id["n_eig_participation"] == pytest.approx(1.0, abs=1e-9)

    # Perfectly orthogonal models -> Neff == K
    r_orth = np.eye(5)
    res_orth = effective_number_of_bets(r_orth)
    assert res_orth["n_eff_bets"] == pytest.approx(5.0, abs=1e-9)
    assert res_orth["n_eig_participation"] == pytest.approx(5.0, abs=1e-9)


def test_rank_blend_and_portfolio_metrics() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})
    dates = pd.Series(["d1"] * 4)
    blended = rank_blend(df, dates)
    assert np.allclose(blended.to_numpy(), 0.5)

    r = np.array([0.02, 0.01, -0.005, 0.015, 0.01, 0.02] * 6)
    to = np.full_like(r, 0.25)
    gross = portfolio_metrics(r, turnover=to, cost_bps=0.0, periods_per_year=12)
    net = portfolio_metrics(r, turnover=to, cost_bps=25.0, periods_per_year=12)
    assert gross["sharpe"] > net["sharpe"] > 0.0
    assert gross["cagr"] > net["cagr"]
    assert gross["max_drawdown"] <= 0.0
