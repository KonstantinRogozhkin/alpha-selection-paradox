"""Pre-registered candidate selection rules and ablation matrix (PROTOCOL.md Section 5.5).

Every selection rule consumes exclusively pre-embargo development summaries and
development prediction correlations — never out-of-sample outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

ALL_SELECTION_RULES: tuple[str, ...] = (
    "equal_all",
    "naive_pooled_bmc",
    "naive_pooled_corr",
    "cohort_delta_bmc",
    "cohort_delta_corr",
    "cohort_zscore_corr",
    "cohort_pct_corr",
    "proposed_full",
    "ablation_no_norm",
    "ablation_use_bmc",
    "ablation_no_stability",
    "ablation_no_cluster",
)


@dataclass(frozen=True)
class CandidateSummary:
    """Development-only summary record for a single candidate model."""

    candidate_id: str
    cohort: str
    family: str
    is_control: bool
    dev_corr: float
    dev_bmc: float
    dev_corr_h1: float
    dev_corr_h2: float
    dev_bench_corr: float


@dataclass(frozen=True)
class SelectionResult:
    """Output of a selection rule on a fixed candidate pool."""

    rule: str
    k_requested: int
    selected_ids: tuple[str, ...]
    weights: tuple[float, ...]
    scores_used: dict[str, float]


def _cohort_control_map(candidates: list[CandidateSummary], attr: str) -> dict[str, float]:
    controls: dict[str, float] = {}
    by_cohort: dict[str, list[float]] = {}
    for c in candidates:
        val = float(getattr(c, attr))
        by_cohort.setdefault(c.cohort, []).append(val)
        if c.is_control:
            controls[c.cohort] = val
    # Fallback to cohort mean only if a synthetic pool has no explicit control flag
    for coh, vals in by_cohort.items():
        if coh not in controls:
            controls[coh] = float(np.nanmean(vals))
    return controls


def _within_cohort_zscore(candidates: list[CandidateSummary], attr: str) -> dict[str, float]:
    by_cohort: dict[str, list[CandidateSummary]] = {}
    for c in candidates:
        by_cohort.setdefault(c.cohort, []).append(c)

    out: dict[str, float] = {}
    for group in by_cohort.values():
        vals = np.asarray([float(getattr(c, attr)) for c in group], dtype=np.float64)
        mu = float(np.nanmean(vals))
        sd = float(np.nanstd(vals, ddof=0))
        for c, v in zip(group, vals, strict=True):
            out[c.candidate_id] = (v - mu) / sd if sd > 1e-12 else 0.0
    return out


def _within_cohort_percentile(candidates: list[CandidateSummary], attr: str) -> dict[str, float]:
    by_cohort: dict[str, list[CandidateSummary]] = {}
    for c in candidates:
        by_cohort.setdefault(c.cohort, []).append(c)

    out: dict[str, float] = {}
    for group in by_cohort.values():
        vals = np.asarray([float(getattr(c, attr)) for c in group], dtype=np.float64)
        ranks = stats.rankdata(vals, method="average")
        pct = (ranks - 0.5) / float(len(group))
        for c, p in zip(group, pct, strict=True):
            out[c.candidate_id] = float(p)
    return out


def _greedy_cluster_select(
    ordered_ids: list[str],
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    rho_max: float = 0.85,
) -> list[str]:
    """Select up to ``k`` candidates capping max pairwise Spearman correlation at ``rho_max``.

    If fewer than ``k`` models satisfy the strict cap, fill remaining slots greedily by
    lowest maximum correlation with already-selected peers (tie-broken by rank order).
    """
    selected: list[str] = []
    remaining: list[str] = []

    for cid in ordered_ids:
        if len(selected) >= k:
            break
        max_c = max((corr_lookup.get((cid, s), 0.0) for s in selected), default=-1.0)
        if max_c <= rho_max:
            selected.append(cid)
        else:
            remaining.append(cid)

    while len(selected) < k and remaining:
        best_cid = min(
            remaining,
            key=lambda cid: (
                max((corr_lookup.get((cid, s), 0.0) for s in selected), default=0.0),
                ordered_ids.index(cid),
            ),
        )
        selected.append(best_cid)
        remaining.remove(best_cid)

    return selected


def select_candidates(
    candidates: list[CandidateSummary],
    *,
    rule: str,
    k: int,
    dev_corr_matrix: dict[tuple[str, str], float] | None = None,
    rho_max: float = 0.85,
    bench_corr_cap: float = 0.92,
) -> SelectionResult:
    """Apply a pre-registered selection rule using strictly development-only inputs."""
    if rule not in ALL_SELECTION_RULES:
        raise ValueError(f"Unknown selection rule: {rule!r}")
    if not candidates:
        raise ValueError("Candidate list is empty.")

    pool = [c for c in candidates if not c.is_control]
    if not pool:
        pool = list(candidates)
    k_eff = min(k, len(pool))
    corr_lookup = dev_corr_matrix or {}

    if rule == "equal_all":
        ids = tuple(c.candidate_id for c in pool)
        w = tuple(1.0 / len(ids) for _ in ids)
        return SelectionResult(
            rule=rule,
            k_requested=k,
            selected_ids=ids,
            weights=w,
            scores_used={c.candidate_id: 1.0 for c in pool},
        )

    # 1. Compute base ranking score per candidate
    if rule == "naive_pooled_bmc":
        scores = {c.candidate_id: c.dev_bmc for c in pool}
    elif rule in ("naive_pooled_corr", "ablation_no_norm"):
        scores = {c.candidate_id: c.dev_corr for c in pool}
    elif rule == "cohort_delta_bmc":
        ctrl = _cohort_control_map(candidates, "dev_bmc")
        scores = {c.candidate_id: c.dev_bmc - ctrl[c.cohort] for c in pool}
    elif rule == "cohort_delta_corr":
        ctrl = _cohort_control_map(candidates, "dev_corr")
        scores = {c.candidate_id: c.dev_corr - ctrl[c.cohort] for c in pool}
    elif rule in (
        "cohort_zscore_corr",
        "proposed_full",
        "ablation_no_stability",
        "ablation_no_cluster",
    ):
        all_z = _within_cohort_zscore(candidates, "dev_corr")
        scores = {c.candidate_id: all_z[c.candidate_id] for c in pool}
    elif rule == "ablation_use_bmc":
        all_z = _within_cohort_zscore(candidates, "dev_bmc")
        scores = {c.candidate_id: all_z[c.candidate_id] for c in pool}
    elif rule == "cohort_pct_corr":
        all_p = _within_cohort_percentile(candidates, "dev_corr")
        scores = {c.candidate_id: all_p[c.candidate_id] for c in pool}
    else:
        raise AssertionError(f"Unhandled rule: {rule}")

    # 2. Apply sequential gates for proposed method and its ablations
    use_stability = rule in (
        "proposed_full",
        "ablation_no_norm",
        "ablation_use_bmc",
        "ablation_no_cluster",
    )
    use_bench_cap = rule in (
        "proposed_full",
        "ablation_no_norm",
        "ablation_use_bmc",
        "ablation_no_stability",
        "ablation_no_cluster",
    )
    use_cluster = rule in (
        "proposed_full",
        "ablation_no_norm",
        "ablation_use_bmc",
        "ablation_no_stability",
    )

    eligible = list(pool)
    if use_stability:
        stable = [c for c in eligible if c.dev_corr_h1 > 0.0 and c.dev_corr_h2 > 0.0]
        if len(stable) >= k_eff:
            eligible = stable
    if use_bench_cap:
        capped = [c for c in eligible if abs(c.dev_bench_corr) <= bench_corr_cap]
        if len(capped) >= k_eff:
            eligible = capped

    ordered = sorted(
        eligible,
        key=lambda c: (-scores[c.candidate_id], c.candidate_id),
    )
    ordered_ids = [c.candidate_id for c in ordered]

    if use_cluster:
        selected = _greedy_cluster_select(ordered_ids, corr_lookup, k=k_eff, rho_max=rho_max)
    else:
        selected = ordered_ids[:k_eff]

    w = tuple(1.0 / len(selected) for _ in selected)
    return SelectionResult(
        rule=rule,
        k_requested=k,
        selected_ids=tuple(selected),
        weights=w,
        scores_used=scores,
    )
