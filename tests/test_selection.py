"""Unit tests for pre-registered selection rules and correlation-aware clustering."""

from __future__ import annotations

from alpha_selection.selection import ALL_SELECTION_RULES, CandidateSummary, select_candidates


def _synthetic_pool() -> tuple[list[CandidateSummary], dict[tuple[str, str], float]]:
    cands = [
        # Cohort S3: lower raw BMC (-0.0020 control), high CORR
        CandidateSummary("s3_ctrl", "S3", "lightgbm", True, 0.018, -0.0020, 0.017, 0.019, 0.80),
        CandidateSummary("s3_a", "S3", "lightgbm", False, 0.025, -0.0005, 0.024, 0.026, 0.78),
        CandidateSummary(
            "s3_a_clone", "S3", "lightgbm", False, 0.0245, -0.0006, 0.024, 0.025, 0.78
        ),
        CandidateSummary("s3_b_mlp", "S3", "mlp", False, 0.022, -0.0010, 0.021, 0.023, 0.45),
        CandidateSummary("s3_unstable", "S3", "ridge", False, 0.026, -0.0004, -0.005, 0.057, 0.50),
        # Cohort S4: higher raw BMC (+0.0020 control), weaker CORR
        CandidateSummary("s4_ctrl", "S4", "lightgbm", True, 0.015, +0.0020, 0.015, 0.015, 0.82),
        CandidateSummary("s4_a", "S4", "lightgbm", False, 0.019, +0.0025, 0.019, 0.019, 0.80),
        CandidateSummary("s4_b", "S4", "catboost", False, 0.017, +0.0023, 0.017, 0.017, 0.70),
        CandidateSummary(
            "s4_collinear", "S4", "lightgbm", False, 0.021, +0.0028, 0.021, 0.021, 0.96
        ),
    ]
    corr: dict[tuple[str, str], float] = {}
    for x in cands:
        for y in cands:
            corr[(x.candidate_id, y.candidate_id)] = (
                1.0 if x.candidate_id == y.candidate_id else 0.3
            )
    # Mark s3_a and s3_a_clone as near-clones (0.95 > rho_max=0.85)
    corr[("s3_a", "s3_a_clone")] = 0.95
    corr[("s3_a_clone", "s3_a")] = 0.95
    return cands, corr


def test_all_rules_run_and_proposed_filters_correctly() -> None:
    cands, corr = _synthetic_pool()

    for rule in ALL_SELECTION_RULES:
        res = select_candidates(cands, rule=rule, k=3, dev_corr_matrix=corr)
        assert len(res.selected_ids) == (len(cands) - 2 if rule == "equal_all" else 3)
        assert abs(sum(res.weights) - 1.0) < 1e-12

    # Naive pooled BMC picks strictly S4 cohort due to level shift
    res_nb = select_candidates(cands, rule="naive_pooled_bmc", k=3, dev_corr_matrix=corr)
    assert all(cid.startswith("s4_") for cid in res_nb.selected_ids)

    # Proposed full excludes unstable (s3_unstable), benchmark-collinear (s4_collinear),
    # and deduplicates the clone pair (s3_a, s3_a_clone)
    res_pf = select_candidates(cands, rule="proposed_full", k=3, dev_corr_matrix=corr)
    assert "s3_unstable" not in res_pf.selected_ids
    assert "s4_collinear" not in res_pf.selected_ids
    assert not ("s3_a" in res_pf.selected_ids and "s3_a_clone" in res_pf.selected_ids)

    # Ablation without cluster allows the clone pair in top picks
    res_nc = select_candidates(cands, rule="ablation_no_cluster", k=3, dev_corr_matrix=corr)
    assert "s3_a" in res_nc.selected_ids and "s3_a_clone" in res_nc.selected_ids
