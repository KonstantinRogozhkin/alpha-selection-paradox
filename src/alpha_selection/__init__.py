"""Reproducible research package for robust cross-sectional alpha selection."""

from alpha_selection.metrics import (
    correlation_contribution,
    effective_number_of_bets,
    numerai_corr,
    per_era_scores,
    portfolio_metrics,
    rank_blend,
)
from alpha_selection.selection import CandidateSummary, SelectionResult, select_candidates
from alpha_selection.statistics import (
    cscv_pbo,
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_test,
    simpson_covariance_decomposition,
    stationary_block_bootstrap_indices,
    time_block_bootstrap_ci,
)

__all__ = [
    "CandidateSummary",
    "SelectionResult",
    "correlation_contribution",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "effective_number_of_bets",
    "ledoit_wolf_sharpe_test",
    "numerai_corr",
    "per_era_scores",
    "portfolio_metrics",
    "rank_blend",
    "select_candidates",
    "simpson_covariance_decomposition",
    "stationary_block_bootstrap_indices",
    "time_block_bootstrap_ci",
]
