"""Block 1: Controlled multi-cohort purged walk-forward experiment (Numerai Public v6.0).

Implements Design 1A (Cross-Cohort Registry Pooling) and Design 1B (Aligned-DEV
Horizon & Target Ablation) per PROTOCOL.md Section 5, with strict 13-era embargo
enforcement and full time-block bootstrap / Ledoit-Wolf / DSR / PBO inference.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import OrdinalEncoder

from alpha_selection.metrics import (
    effective_number_of_bets,
    per_era_scores,
    rank_blend,
)
from alpha_selection.models import (
    ModelSpec,
    build_candidate_grid,
    fit_and_predict_splits,
    fit_model,
    predict_model,
)
from alpha_selection.selection import ALL_SELECTION_RULES, CandidateSummary, select_candidates
from alpha_selection.statistics import (
    cscv_pbo,
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_test,
    simpson_covariance_decomposition,
    time_block_bootstrap_ci,
)

EMBARGO_ERAS = 13


@dataclass(frozen=True)
class CohortSplit:
    """Strictly ordered temporal boundaries for a single cohort inside an OOS window."""

    window_id: str
    cohort_id: str
    design: str  # "1A_staggered" | "1B_aligned_dev"
    train_dates: tuple[str, ...]
    dev_dates: tuple[str, ...]
    oos_dates: tuple[str, ...]


def validate_cohort_split(
    split: CohortSplit, all_sorted_dates: list[str], embargo: int = EMBARGO_ERAS
) -> None:
    """Hard contract guard: enforce strict temporal ordering and >= embargo eras gap."""
    date_to_pos = {d: i for i, d in enumerate(all_sorted_dates)}
    if not split.train_dates or not split.dev_dates or not split.oos_dates:
        raise ValueError(f"Empty date partition in split {split.window_id}/{split.cohort_id}")

    train_max = max(date_to_pos[d] for d in split.train_dates)
    dev_min = min(date_to_pos[d] for d in split.dev_dates)
    dev_max = max(date_to_pos[d] for d in split.dev_dates)
    oos_min = min(date_to_pos[d] for d in split.oos_dates)

    if dev_min - train_max < embargo:
        raise ValueError(
            f"Leakage detected in {split.window_id}/{split.cohort_id}: "
            f"train->dev gap is {dev_min - train_max} eras (< {embargo})."
        )
    if oos_min - dev_max < embargo:
        raise ValueError(
            f"Leakage detected in {split.window_id}/{split.cohort_id}: "
            f"dev->oos gap is {oos_min - dev_max} eras (< {embargo})."
        )
    if set(split.train_dates) & set(split.dev_dates):
        raise ValueError("Train and DEV dates overlap.")
    if set(split.dev_dates) & set(split.oos_dates):
        raise ValueError("DEV and OOS dates overlap.")
    if set(split.train_dates) & set(split.oos_dates):
        raise ValueError("Train and OOS dates overlap.")


def build_walkforward_splits(
    all_dates: list[str],
    benchmark_dates: list[str],
    *,
    embargo: int = EMBARGO_ERAS,
    oos_len: int = 52,
    n_windows: int = 5,
) -> dict[str, list[CohortSplit]]:
    """Build the pre-registered W1..W5 walk-forward splits for Design 1A and 1B.

    Windows are anchored backwards from the final valid benchmark date so ``W5`` aligns
    with the final 52-era official validation window, and every prior window ``W1..W4``
    is strictly non-overlapping.
    """
    sorted_all = sorted(all_dates)
    sorted_bm = sorted(benchmark_dates)
    if len(sorted_bm) < n_windows * oos_len + embargo + 26:
        raise ValueError(
            f"Insufficient benchmark eras ({len(sorted_bm)}) for {n_windows} windows of {oos_len}."
        )

    pos_all = {d: i for i, d in enumerate(sorted_all)}
    pos_bm = {d: i for i, d in enumerate(sorted_bm)}

    splits_by_window: dict[str, list[CohortSplit]] = {}
    total_bm = len(sorted_bm)

    for w_idx in range(n_windows):
        # W1 = earliest, W5 = latest (last-52)
        window_id = f"W{w_idx + 1}"
        end_bm = total_bm - (n_windows - 1 - w_idx) * oos_len
        start_bm = end_bm - oos_len
        oos_dates = tuple(sorted_bm[start_bm:end_bm])

        oos_start_all = pos_all[oos_dates[0]]
        dev_cut_all = oos_start_all - embargo
        if dev_cut_all < 0:
            raise ValueError(f"Embargo cutoff precedes dataset start for {window_id}.")
        dev_cut_date = sorted_all[dev_cut_all]
        dev_cut_bm = pos_bm[dev_cut_date]

        # ---- Design 1A: 3 heterogeneous cohorts evaluated on official benchmark ----
        # 1. Recent S3-like cohort: train 4y (208 eras) before DEV; DEV = last 52 eras pre-embargo
        dev_recent_start_bm = max(0, dev_cut_bm - 51)
        dev_recent = tuple(sorted_bm[dev_recent_start_bm : dev_cut_bm + 1])
        train_recent_end_all = pos_all[dev_recent[0]] - embargo
        train_recent_start_all = max(0, train_recent_end_all - 207)
        train_recent = tuple(sorted_all[train_recent_start_all : train_recent_end_all + 1])

        # 2. Deep expanding S4-like cohort: train 2003+ pre-2019; DEV = expanding [bm_start..cut]
        # Uses benchmark start + embargo gap after pre-benchmark training history
        dev_exp_start_bm = min(embargo, dev_cut_bm)
        dev_expanding = tuple(sorted_bm[dev_exp_start_bm : dev_cut_bm + 1])
        train_exp_end_all = pos_all[dev_expanding[0]] - embargo
        train_expanding = tuple(sorted_all[0 : train_exp_end_all + 1])

        # 3. Legacy archived vintage cohort: trained pre-2019, early 52-104 benchmark DEV eras
        legacy_dev_len = min(104, max(26, dev_cut_bm - embargo + 1))
        dev_legacy_start_bm = min(embargo, dev_cut_bm)
        dev_legacy_end_bm = min(dev_cut_bm, dev_legacy_start_bm + legacy_dev_len - 1)
        dev_legacy = tuple(sorted_bm[dev_legacy_start_bm : dev_legacy_end_bm + 1])
        train_legacy_end_all = pos_all[dev_legacy[0]] - embargo
        # Train on early/medium subset ending pre-2019 (strictly non-overlapping with DEV)
        train_legacy_start_all = max(0, train_legacy_end_all - 519)  # 10y deep vintage
        train_legacy = tuple(sorted_all[train_legacy_start_all : train_legacy_end_all + 1])

        window_splits = [
            CohortSplit(
                window_id=window_id,
                cohort_id="cohort_recent_s3",
                design="1A_staggered",
                train_dates=train_recent,
                dev_dates=dev_recent,
                oos_dates=oos_dates,
            ),
            CohortSplit(
                window_id=window_id,
                cohort_id="cohort_deep_expanding_s4",
                design="1A_staggered",
                train_dates=train_expanding,
                dev_dates=dev_expanding,
                oos_dates=oos_dates,
            ),
            CohortSplit(
                window_id=window_id,
                cohort_id="cohort_legacy_vintage",
                design="1A_staggered",
                train_dates=train_legacy,
                dev_dates=dev_legacy,
                oos_dates=oos_dates,
            ),
        ]

        # ---- Design 1B: Aligned DEV window (same 52 DEV dates, 3 training horizons) ----
        for horizon_name, horizon_eras in (
            ("aligned_h3y", 156),
            ("aligned_h7y", 364),
            ("aligned_hfull", train_recent_end_all + 1),
        ):
            t_start = max(0, train_recent_end_all - horizon_eras + 1)
            t_dates = tuple(sorted_all[t_start : train_recent_end_all + 1])
            window_splits.append(
                CohortSplit(
                    window_id=window_id,
                    cohort_id=horizon_name,
                    design="1B_aligned_dev",
                    train_dates=t_dates,
                    dev_dates=dev_recent,
                    oos_dates=oos_dates,
                )
            )

        for sp in window_splits:
            validate_cohort_split(sp, sorted_all, embargo=embargo)
        splits_by_window[window_id] = window_splits

    return splits_by_window


def _pairwise_spearman_dict(
    preds_df: pd.DataFrame, dates: pd.Series
) -> dict[tuple[str, str], float]:
    """Mean per-era pairwise Spearman rank correlation across candidate predictions."""
    cols = list(preds_df.columns)
    m = len(cols)
    if m < 2:
        return {}
    acc = np.zeros((m, m), dtype=np.float64)
    cnt = 0
    date_arr = dates.to_numpy()
    mat = preds_df.to_numpy(dtype=np.float64)
    grouped: dict[object, list[int]] = {}
    for i, d in enumerate(date_arr):
        grouped.setdefault(d, []).append(i)

    # Subsample up to 26 evenly spaced eras for speed when DEV is long
    keys = sorted(grouped.keys())
    if len(keys) > 26:
        step = max(1, len(keys) // 26)
        keys = keys[::step]

    for k in keys:
        ix = np.asarray(grouped[k], dtype=np.int64)
        if len(ix) < 10:
            continue
        block = mat[ix]
        ranked = np.apply_along_axis(stats.rankdata, 0, block)
        corr = np.corrcoef(ranked, rowvar=False)
        if np.all(np.isfinite(corr)):
            acc += corr
            cnt += 1

    mean_corr = acc / float(cnt) if cnt > 0 else np.eye(m, dtype=np.float64)
    lookup: dict[tuple[str, str], float] = {}
    for i in range(m):
        for j in range(m):
            lookup[(cols[i], cols[j])] = float(mean_corr[i, j])
    return lookup


def _evaluate_pool_design(
    *,
    design_name: str,
    window_id: str,
    summaries: list[CandidateSummary],
    oos_preds_df: pd.DataFrame,
    oos_scores: dict[str, pd.DataFrame],
    oos_targets: pd.Series,
    oos_benchmark: pd.Series,
    oos_dates: pd.Series,
    dev_corr_lookup: dict[tuple[str, str], float],
    k_values: tuple[int, ...] = (5, 10),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Simpson decomposition, Theorem 2 diagnostics, and all selector evaluations."""
    non_ctrl = [c for c in summaries if not c.is_control]
    cids = [c.candidate_id for c in non_ctrl]
    cohorts = np.asarray([c.cohort for c in non_ctrl])
    dev_bmc = np.asarray([c.dev_bmc for c in non_ctrl], dtype=np.float64)
    dev_corr = np.asarray([c.dev_corr for c in non_ctrl], dtype=np.float64)
    dev_bcorr = np.asarray([c.dev_bench_corr for c in non_ctrl], dtype=np.float64)

    oos_bmc_era = oos_scores["bmc"][cids].to_numpy(dtype=np.float64)  # (T_oos, M)
    oos_corr_era = oos_scores["corr"][cids].to_numpy(dtype=np.float64)
    oos_bmc_mean = np.nanmean(oos_bmc_era, axis=0)
    oos_corr_mean = np.nanmean(oos_corr_era, axis=0)

    # 1. Exact Simpson decomposition for DEV BMC->OOS BMC, DEV CORR->OOS BMC, and DEV CORR->OOS CORR
    simpson_bmc = simpson_covariance_decomposition(dev_bmc, oos_bmc_mean, cohorts)
    simpson_corr = simpson_covariance_decomposition(dev_corr, oos_bmc_mean, cohorts)
    simpson_corr_to_corr = simpson_covariance_decomposition(dev_corr, oos_corr_mean, cohorts)

    # Time-block bootstrap CI for (weighted_within_spearman - pooled_spearman) resampling OOS eras
    def _within_minus_pooled_stat(score_vec: np.ndarray) -> Any:
        def _fn(era_mat: np.ndarray) -> float:
            y_bar = np.nanmean(era_mat, axis=0)
            dec = simpson_covariance_decomposition(score_vec, y_bar, cohorts)
            return float(dec["within_minus_pooled_spearman"])  # type: ignore[arg-type]

        return _fn

    def _corr_vs_bmc_within_diff(era_mat: np.ndarray) -> float:
        y_bar = np.nanmean(era_mat, axis=0)
        d_c = simpson_covariance_decomposition(dev_corr, y_bar, cohorts)
        d_b = simpson_covariance_decomposition(dev_bmc, y_bar, cohorts)
        return float(d_c["weighted_within_spearman_rho"]) - float(
            d_b["weighted_within_spearman_rho"]
        )  # type: ignore[arg-type]

    ci_simpson_bmc = time_block_bootstrap_ci(
        oos_bmc_era,
        _within_minus_pooled_stat(dev_bmc),
        mean_block_len=6.0,
        n_boot=n_boot,
        seed=seed,
    )
    ci_simpson_corr = time_block_bootstrap_ci(
        oos_bmc_era,
        _within_minus_pooled_stat(dev_corr),
        mean_block_len=6.0,
        n_boot=n_boot,
        seed=seed + 1,
    )
    ci_h3_corr_minus_bmc = time_block_bootstrap_ci(
        oos_bmc_era, _corr_vs_bmc_within_diff, mean_block_len=6.0, n_boot=n_boot, seed=seed + 2
    )

    # 2. Proposition 2 diagnostic: stratify by candidate-benchmark correlation tertiles
    prop2_tertiles: list[dict[str, float]] = []
    if len(cids) >= 9:
        edges = np.quantile(dev_bcorr, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        for q_idx in range(3):
            lo, hi = float(edges[q_idx]), float(edges[q_idx + 1])
            mask = (dev_bcorr >= lo) & (dev_bcorr <= hi if q_idx == 2 else dev_bcorr < hi)
            if int(mask.sum()) >= 3:
                r_bmc = float(stats.spearmanr(dev_bmc[mask], oos_bmc_mean[mask]).statistic)
                r_corr = float(stats.spearmanr(dev_corr[mask], oos_bmc_mean[mask]).statistic)
                prop2_tertiles.append(
                    {
                        "tertile": float(q_idx + 1),
                        "n": float(mask.sum()),
                        "mean_bench_corr": float(np.mean(dev_bcorr[mask])),
                        "mean_vif": float(
                            np.mean(1.0 / np.clip(1.0 - dev_bcorr[mask] ** 2, 1e-4, 1.0))
                        ),
                        "spearman_dev_bmc_oos_bmc": r_bmc,
                        "spearman_dev_corr_oos_bmc": r_corr,
                    }
                )

    # 3. Evaluate all selection rules & ablations across k_values
    selector_results: dict[str, dict[str, Any]] = {}
    oos_peer_corr = _pairwise_spearman_dict(oos_preds_df[cids], oos_dates)
    rng_rand = np.random.default_rng(seed + 99)

    for k in k_values:
        k_eff = min(k, len(cids))
        per_rule: dict[str, Any] = {}
        era_series_by_rule: dict[str, np.ndarray] = {}

        # Random-K baseline (mean of 1000 random K-subsets on OOS)
        rand_means = []
        rand_fps = []
        for _ in range(1000):
            draw = rng_rand.choice(len(cids), size=k_eff, replace=False)
            sub_means = oos_bmc_mean[draw]
            rand_means.append(float(np.mean(sub_means)))
            rand_fps.append(float(np.mean(sub_means <= 0.0)))
        per_rule["random_k"] = {
            "k": k_eff,
            "mean_member_oos_bmc": float(np.mean(rand_means)),
            "false_positive_rate": float(np.mean(rand_fps)),
        }

        for rule in ALL_SELECTION_RULES:
            sel = select_candidates(
                summaries,
                rule=rule,
                k=k_eff,
                dev_corr_matrix=dev_corr_lookup,
            )
            sel_ids = list(sel.selected_ids)
            sel_w = np.asarray(sel.weights, dtype=np.float64)

            # Member-level OOS metrics
            member_bmc = np.asarray(
                [float(np.nanmean(oos_scores["bmc"][cid].to_numpy())) for cid in sel_ids]
            )
            member_corr = np.asarray(
                [float(np.nanmean(oos_scores["corr"][cid].to_numpy())) for cid in sel_ids]
            )
            fp_rate = float(np.mean(member_bmc <= 0.0))

            # Per-era rank-blended ensemble prediction evaluated cleanly on OOS
            blend_pred = rank_blend(oos_preds_df[sel_ids], oos_dates, weights=sel_w)
            blend_sc = per_era_scores(
                pd.DataFrame({"blend": blend_pred}),
                oos_targets,
                oos_benchmark,
                oos_dates,
            )
            blend_bmc_ts = blend_sc["bmc"]["blend"].to_numpy(dtype=np.float64)
            blend_corr_ts = blend_sc["corr"]["blend"].to_numpy(dtype=np.float64)
            era_series_by_rule[rule] = blend_bmc_ts

            bmc_std = float(np.nanstd(blend_bmc_ts, ddof=1))
            bmc_sharpe = (
                (float(np.nanmean(blend_bmc_ts)) / bmc_std) * math.sqrt(52.0)
                if bmc_std > 1e-12
                else 0.0
            )
            corr_std = float(np.nanstd(blend_corr_ts, ddof=1))
            corr_sharpe = (
                (float(np.nanmean(blend_corr_ts)) / corr_std) * math.sqrt(52.0)
                if corr_std > 1e-12
                else 0.0
            )

            # Effective number of bets on OOS pairwise correlation matrix
            r_mat = np.eye(len(sel_ids), dtype=np.float64)
            for i in range(len(sel_ids)):
                for j in range(len(sel_ids)):
                    r_mat[i, j] = oos_peer_corr.get(
                        (sel_ids[i], sel_ids[j]), 1.0 if i == j else 0.0
                    )
            div = effective_number_of_bets(r_mat, weights=sel_w)
            dsr = deflated_sharpe_ratio(blend_bmc_ts, n_trials=len(cids), periods_per_year=52)

            per_rule[rule] = {
                "k": len(sel_ids),
                "selected_ids": sel_ids,
                "mean_member_oos_bmc": float(np.mean(member_bmc)),
                "mean_member_oos_corr": float(np.mean(member_corr)),
                "false_positive_rate": fp_rate,
                "ensemble_oos_bmc_mean": float(np.nanmean(blend_bmc_ts)),
                "ensemble_oos_bmc_sharpe": bmc_sharpe,
                "ensemble_oos_corr_mean": float(np.nanmean(blend_corr_ts)),
                "ensemble_oos_corr_sharpe": corr_sharpe,
                "diversification": div,
                "dsr": dsr,
            }

        # Ledoit-Wolf Sharpe test: proposed_full vs naive_pooled_bmc and naive_pooled_corr
        lw_vs_bmc = ledoit_wolf_sharpe_test(
            era_series_by_rule["proposed_full"],
            era_series_by_rule["naive_pooled_bmc"],
            periods_per_year=52,
        )
        lw_vs_corr = ledoit_wolf_sharpe_test(
            era_series_by_rule["proposed_full"],
            era_series_by_rule["naive_pooled_corr"],
            periods_per_year=52,
        )
        per_rule["_tests"] = {
            "ledoit_wolf_proposed_vs_naive_pooled_bmc": lw_vs_bmc,
            "ledoit_wolf_proposed_vs_naive_pooled_corr": lw_vs_corr,
        }
        selector_results[f"K={k_eff}"] = per_rule

    # 4. Pool-level CSCV PBO on OOS era-by-model BMC matrix
    pbo_res = None
    if oos_bmc_era.shape[0] >= 24 and oos_bmc_era.shape[1] >= 4:
        pbo_res = cscv_pbo(oos_bmc_era, n_splits=8, max_combinations=500, seed=seed)

    return {
        "design": design_name,
        "window_id": window_id,
        "n_candidates_non_control": len(cids),
        "n_oos_eras": int(oos_bmc_era.shape[0]),
        "simpson_dev_bmc_vs_oos_bmc": simpson_bmc,
        "simpson_dev_corr_vs_oos_bmc": simpson_corr,
        "simpson_dev_corr_vs_oos_corr": simpson_corr_to_corr,
        "bootstrap_ci_simpson_bmc_within_minus_pooled": ci_simpson_bmc,
        "bootstrap_ci_simpson_corr_within_minus_pooled": ci_simpson_corr,
        "bootstrap_ci_h3_within_corr_minus_bmc": ci_h3_corr_minus_bmc,
        "proposition2_bench_corr_tertiles": prop2_tertiles,
        "selector_results": selector_results,
        "cscv_pbo": pbo_res,
        "candidates": [
            {
                **asdict(c),
                "oos_bmc": float(np.nanmean(oos_scores["bmc"][c.candidate_id].to_numpy())),
                "oos_corr": float(np.nanmean(oos_scores["corr"][c.candidate_id].to_numpy())),
            }
            for c in summaries
        ],
    }


def _encode_feature_matrices(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert feature DataFrames to float32 matrices with train-only categorical encoding."""
    cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(train_df[c].dtype)]
    if not cat_cols:
        return (
            train_df[cols].to_numpy(dtype=np.float32, copy=False),
            dev_df[cols].to_numpy(dtype=np.float32, copy=False),
            oos_df[cols].to_numpy(dtype=np.float32, copy=False),
        )

    num_cols = [c for c in cols if c not in cat_cols]
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        dtype=np.float32,
    )
    tr_cat = enc.fit_transform(train_df[cat_cols].astype("string").fillna("__NA__"))
    dv_cat = enc.transform(dev_df[cat_cols].astype("string").fillna("__NA__"))
    oo_cat = enc.transform(oos_df[cat_cols].astype("string").fillna("__NA__"))

    if not num_cols:
        return tr_cat, dv_cat, oo_cat

    return (
        np.hstack([train_df[num_cols].to_numpy(dtype=np.float32, copy=False), tr_cat]),
        np.hstack([dev_df[num_cols].to_numpy(dtype=np.float32, copy=False), dv_cat]),
        np.hstack([oos_df[num_cols].to_numpy(dtype=np.float32, copy=False), oo_cat]),
    )


def run_block1_in_memory(
    df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    *,
    mode: str = "smoke",
    windows_to_run: tuple[str, ...] | None = None,
    n_jobs: int = 4,
    n_boot: int = 2000,
    seed: int = 42,
    embargo: int = EMBARGO_ERAS,
    oos_len: int = 52,
    n_windows: int = 5,
    train_era_stride: int = 1,
    max_train_rows: int | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute Block 1 on a prepared DataFrame (supports both real Numerai data and tests).

    Expected columns in ``df``: ``date``, ``target``, auxiliary training targets referenced
    by specs, ``lgbm_jupiter_60`` (non-null on benchmark dates), and feature columns.
    """
    t0 = time.time()
    all_dates = sorted(df["date"].astype(str).unique().tolist())
    bm_mask = df["lgbm_jupiter_60"].notna() & df["target"].notna()
    benchmark_dates = sorted(df.loc[bm_mask, "date"].astype(str).unique().tolist())

    splits_by_window = build_walkforward_splits(
        all_dates=all_dates,
        benchmark_dates=benchmark_dates,
        embargo=embargo,
        oos_len=oos_len,
        n_windows=n_windows,
    )

    if windows_to_run is None:
        selected_windows = (f"W{n_windows}",) if mode == "smoke" else tuple(splits_by_window.keys())
    else:
        selected_windows = windows_to_run

    specs: list[ModelSpec] = build_candidate_grid(mode=mode)
    date_str = df["date"].astype(str)

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    window_outputs: dict[str, Any] = {}
    rng_sub = np.random.default_rng(seed)

    for wid in selected_windows:
        ckpt_path = checkpoint_dir / f"window_{wid}.json" if checkpoint_dir is not None else None
        if resume and ckpt_path is not None and ckpt_path.exists():
            window_outputs[wid] = json.loads(ckpt_path.read_text())
            print(f"[block1] resumed {wid} from {ckpt_path}", flush=True)
            continue

        tw0 = time.time()
        w_splits = splits_by_window[wid]
        oos_dates_set = set(w_splits[0].oos_dates)
        oos_mask = (
            date_str.isin(oos_dates_set) & df["target"].notna() & df["lgbm_jupiter_60"].notna()
        )
        oos_df = df.loc[oos_mask].reset_index(drop=True)

        designs_out: dict[str, Any] = {}
        for design in ("1A_staggered", "1B_aligned_dev"):
            d_splits = [sp for sp in w_splits if sp.design == design]
            summaries: list[CandidateSummary] = []
            oos_pred_cols: dict[str, np.ndarray] = {}
            dev_pred_store: dict[str, tuple[pd.Series, np.ndarray]] = {}

            for sp in d_splits:
                tc0 = time.time()
                train_dates_eff = (
                    sp.train_dates[::train_era_stride] if train_era_stride > 1 else sp.train_dates
                )
                train_mask = date_str.isin(set(train_dates_eff))
                dev_mask = (
                    date_str.isin(set(sp.dev_dates))
                    & df["target"].notna()
                    & df["lgbm_jupiter_60"].notna()
                )
                train_df = df.loc[train_mask]
                if max_train_rows is not None and len(train_df) > max_train_rows:
                    keep_ix = np.sort(
                        rng_sub.choice(len(train_df), size=max_train_rows, replace=False)
                    )
                    train_df = train_df.iloc[keep_ix]
                dev_df = df.loc[dev_mask].reset_index(drop=True)
                dev_dates_s = dev_df["date"].astype(str)
                dev_unique = sorted(dev_dates_s.unique().tolist())
                mid_idx = max(1, len(dev_unique) // 2)
                h1_dates = set(dev_unique[:mid_idx])
                h2_dates = set(dev_unique[mid_idx:])

                # Iterate by feature_set one at a time so only one matrix is in RAM
                specs_by_fset: dict[str, list[ModelSpec]] = {}
                for spec in specs:
                    specs_by_fset.setdefault(spec.feature_set, []).append(spec)

                for fset, group_specs in specs_by_fset.items():
                    cols = feature_sets[fset]
                    x_tr, x_dev, x_oos = _encode_feature_matrices(train_df, dev_df, oos_df, cols)
                    for spec in group_specs:
                        y_tr = train_df[spec.target_col].to_numpy(dtype=np.float32, copy=False)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", ConvergenceWarning)
                            p_dev, p_oos = fit_and_predict_splits(
                                spec, x_tr, y_tr, x_dev, x_oos, n_jobs=n_jobs
                            )

                        cid = f"{sp.cohort_id}__{spec.spec_id}"
                        dev_sc = per_era_scores(
                            pd.DataFrame({cid: p_dev}),
                            dev_df["target"],
                            dev_df["lgbm_jupiter_60"],
                            dev_dates_s,
                        )
                        c_series = dev_sc["corr"][cid]
                        b_series = dev_sc["bmc"][cid]
                        bc_series = dev_sc["bench_corr"][cid]

                        h1_vals = c_series.loc[c_series.index.isin(h1_dates)].to_numpy()
                        h2_vals = c_series.loc[c_series.index.isin(h2_dates)].to_numpy()

                        summaries.append(
                            CandidateSummary(
                                candidate_id=cid,
                                cohort=sp.cohort_id,
                                family=spec.family,
                                is_control=spec.is_control,
                                dev_corr=float(np.nanmean(c_series.to_numpy())),
                                dev_bmc=float(np.nanmean(b_series.to_numpy())),
                                dev_corr_h1=float(np.nanmean(h1_vals)) if len(h1_vals) else 0.0,
                                dev_corr_h2=float(np.nanmean(h2_vals)) if len(h2_vals) else 0.0,
                                dev_bench_corr=float(np.nanmean(bc_series.to_numpy())),
                            )
                        )
                        oos_pred_cols[cid] = p_oos
                        dev_pred_store[cid] = (dev_dates_s, p_dev)
                    del x_tr, x_dev, x_oos
                    gc.collect()

                if checkpoint_dir is not None:
                    print(
                        f"[block1] {wid}/{design}/{sp.cohort_id}: "
                        f"{len(specs)} models fit on {len(train_df):,} rows "
                        f"in {time.time() - tc0:.1f}s",
                        flush=True,
                    )

            # Build DEV pairwise correlation lookup on overlapping DEV dates across cohorts
            # (strictly pre-embargo; zero OOS usage!)
            common_dev_dates = set.intersection(*(set(sp.dev_dates) for sp in d_splits))
            dev_corr_lookup: dict[tuple[str, str], float] = {}
            if common_dev_dates:
                ref_dates_list = sorted(common_dev_dates)
                aligned_cols: dict[str, np.ndarray] = {}
                ref_dates_series: pd.Series | None = None
                for cid, (ds, pv) in dev_pred_store.items():
                    m_common = ds.isin(common_dev_dates).to_numpy()
                    aligned_cols[cid] = pv[m_common]
                    if ref_dates_series is None:
                        ref_dates_series = ds.loc[m_common].reset_index(drop=True)
                if ref_dates_series is not None and len(ref_dates_list) >= 3:
                    # Verify uniform lengths across cohorts on identical filtered rows
                    lens = {len(v) for v in aligned_cols.values()}
                    if len(lens) == 1:
                        dev_corr_lookup = _pairwise_spearman_dict(
                            pd.DataFrame(aligned_cols), ref_dates_series
                        )

            oos_preds_df = pd.DataFrame(oos_pred_cols)
            oos_dates_s = oos_df["date"].astype(str)
            oos_scores = per_era_scores(
                oos_preds_df,
                oos_df["target"],
                oos_df["lgbm_jupiter_60"],
                oos_dates_s,
            )

            designs_out[design] = _evaluate_pool_design(
                design_name=design,
                window_id=wid,
                summaries=summaries,
                oos_preds_df=oos_preds_df,
                oos_scores=oos_scores,
                oos_targets=oos_df["target"],
                oos_benchmark=oos_df["lgbm_jupiter_60"],
                oos_dates=oos_dates_s,
                dev_corr_lookup=dev_corr_lookup,
                k_values=(3, 5) if mode == "smoke" else (5, 10),
                n_boot=n_boot,
                seed=seed,
            )

        w_out = {
            "oos_start": w_splits[0].oos_dates[0],
            "oos_end": w_splits[0].oos_dates[-1],
            "n_oos_eras": len(w_splits[0].oos_dates),
            "elapsed_seconds": round(time.time() - tw0, 2),
            "designs": designs_out,
        }
        window_outputs[wid] = w_out
        if ckpt_path is not None:
            ckpt_path.write_text(json.dumps(w_out, indent=2, ensure_ascii=False))
            print(
                f"[block1] saved {wid} ({w_out['oos_start']}..{w_out['oos_end']}) "
                f"in {w_out['elapsed_seconds']}s -> {ckpt_path}",
                flush=True,
            )

    return {
        "mode": mode,
        "embargo_eras": embargo,
        "n_specs_per_cohort": len(specs),
        "elapsed_seconds": round(time.time() - t0, 2),
        "windows": window_outputs,
    }


def _stat_as_str(val: Any) -> str:
    return val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)


def _stream_read_dates(
    parquet_path: Path,
    target_dates: set[str],
    columns: list[str],
) -> pd.DataFrame:
    """Read strictly matching dates one parquet row group at a time with minimal RAM."""
    if not target_dates:
        return pd.DataFrame(columns=columns)
    min_d = min(target_dates)
    max_d = max(target_dates)
    pf = pq.ParquetFile(parquet_path)
    date_idx = pf.schema_arrow.get_field_index("date")
    read_cols = columns if "date" in columns else ["date", *columns]
    chunks: list[pd.DataFrame] = []

    for rg_i in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(rg_i)
        st = rg.column(date_idx).statistics
        if st is not None and st.has_min_max:
            if _stat_as_str(st.max) < min_d or _stat_as_str(st.min) > max_d:
                continue
        tbl = pf.read_row_group(rg_i, columns=read_cols)
        df_rg = tbl.to_pandas()
        del tbl
        mask = df_rg["date"].astype(str).isin(target_dates).to_numpy()
        if bool(mask.any()):
            chunks.append(df_rg.loc[mask, columns].copy())
        del df_rg
        pa.default_memory_pool().release_unused()

    if not chunks:
        return pd.DataFrame(columns=columns)
    if len(chunks) == 1:
        return chunks[0].reset_index(drop=True)
    out = pd.concat(chunks, ignore_index=True, copy=False)
    del chunks
    return out


def _fit_encoder_and_matrix(
    train_df: pd.DataFrame,
    cols: list[str],
) -> tuple[np.ndarray, OrdinalEncoder | None, list[str], list[str]]:
    """Build contiguous float32 training matrix and fit train-only categorical encoder."""
    cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(train_df[c].dtype)]
    num_cols = [c for c in cols if c not in cat_cols]
    n = len(train_df)
    x = np.empty((n, len(num_cols) + len(cat_cols)), dtype=np.float32)
    if num_cols:
        x[:, : len(num_cols)] = train_df[num_cols].to_numpy(dtype=np.float32, copy=False)
    enc: OrdinalEncoder | None = None
    if cat_cols:
        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
            dtype=np.float32,
        )
        x[:, len(num_cols) :] = enc.fit_transform(
            train_df[cat_cols].astype("string").fillna("__NA__")
        )
    return x, enc, num_cols, cat_cols


def _transform_matrix(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    enc: OrdinalEncoder | None,
) -> np.ndarray:
    """Transform a feature slice into a contiguous float32 matrix without extra copies."""
    n = len(df)
    x = np.empty((n, len(num_cols) + len(cat_cols)), dtype=np.float32)
    if num_cols:
        x[:, : len(num_cols)] = df[num_cols].to_numpy(dtype=np.float32, copy=False)
    if cat_cols and enc is not None:
        x[:, len(num_cols) :] = enc.transform(df[cat_cols].astype("string").fillna("__NA__"))
    return x


def _stream_predict_validation(
    data_dir: Path,
    bm_dates: np.ndarray,
    bm_vals: np.ndarray,
    dev_dates_set: set[str],
    oos_dates_set: set[str],
    fcols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    enc: OrdinalEncoder | None,
    fitted_models: list[tuple[ModelSpec, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stream validation.parquet one row group at a time to predict DEV and OOS."""
    needed_dates = dev_dates_set | oos_dates_set
    min_d = min(needed_dates)
    max_d = max(needed_dates)

    pf = pq.ParquetFile(data_dir / "validation.parquet")
    date_idx = pf.schema_arrow.get_field_index("date")
    read_cols = ["date", "target", *fcols]

    dev_chunks: dict[str, list[np.ndarray]] = {sp.spec_id: [] for sp, _ in fitted_models}
    oos_chunks: dict[str, list[np.ndarray]] = {sp.spec_id: [] for sp, _ in fitted_models}

    row_offset = 0
    for rg_i in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(rg_i)
        rg_n = rg.num_rows
        st = rg.column(date_idx).statistics
        if st is not None and st.has_min_max:
            if _stat_as_str(st.max) < min_d or _stat_as_str(st.min) > max_d:
                row_offset += rg_n
                continue

        tbl = pf.read_row_group(rg_i, columns=read_cols)
        df_rg = tbl.to_pandas()
        del tbl

        rg_dates_s = df_rg["date"].astype(str)
        bm_d_slice = bm_dates[row_offset : row_offset + rg_n]
        bm_v_slice = bm_vals[row_offset : row_offset + rg_n]
        if len(bm_d_slice) != rg_n or not bool((rg_dates_s.to_numpy() == bm_d_slice).all()):
            raise ValueError(
                f"Row/date alignment mismatch in validation row group {rg_i}."
            )

        valid = df_rg["target"].notna().to_numpy() & np.isfinite(bm_v_slice)
        dev_mask = valid & rg_dates_s.isin(dev_dates_set).to_numpy()
        oos_mask = valid & rg_dates_s.isin(oos_dates_set).to_numpy()

        if bool(dev_mask.any()):
            x_dev = _transform_matrix(df_rg.loc[dev_mask], num_cols, cat_cols, enc)
            for sp, mdl in fitted_models:
                dev_chunks[sp.spec_id].append(predict_model(sp, mdl, x_dev))
            del x_dev

        if bool(oos_mask.any()):
            x_oos = _transform_matrix(df_rg.loc[oos_mask], num_cols, cat_cols, enc)
            for sp, mdl in fitted_models:
                oos_chunks[sp.spec_id].append(predict_model(sp, mdl, x_oos))
            del x_oos

        del df_rg
        pa.default_memory_pool().release_unused()
        row_offset += rg_n

    dev_out = {
        sid: np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
        for sid, parts in dev_chunks.items()
    }
    oos_out = {
        sid: np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
        for sid, parts in oos_chunks.items()
    }
    return dev_out, oos_out


def _stream_predict_all_valid(
    data_dir: Path,
    bm_dates: np.ndarray,
    bm_vals: np.ndarray,
    fcols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    enc: OrdinalEncoder | None,
    fitted_models: list[tuple[ModelSpec, Any]],
) -> dict[str, np.ndarray]:
    """Stream all valid validation.parquet row groups once for reusable pre-2019 folds."""
    pf = pq.ParquetFile(data_dir / "validation.parquet")
    read_cols = ["date", "target", *fcols]
    chunks: dict[str, list[np.ndarray]] = {sp.spec_id: [] for sp, _ in fitted_models}

    row_offset = 0
    for rg_i in range(pf.metadata.num_row_groups):
        rg_n = pf.metadata.row_group(rg_i).num_rows
        tbl = pf.read_row_group(rg_i, columns=read_cols)
        df_rg = tbl.to_pandas()
        del tbl

        rg_dates_s = df_rg["date"].astype(str)
        bm_d_slice = bm_dates[row_offset : row_offset + rg_n]
        bm_v_slice = bm_vals[row_offset : row_offset + rg_n]
        if len(bm_d_slice) != rg_n or not bool((rg_dates_s.to_numpy() == bm_d_slice).all()):
            raise ValueError(f"Row/date alignment mismatch in validation row group {rg_i}.")

        valid = df_rg["target"].notna().to_numpy() & np.isfinite(bm_v_slice)
        if bool(valid.any()):
            x_v = _transform_matrix(df_rg.loc[valid], num_cols, cat_cols, enc)
            for sp, mdl in fitted_models:
                chunks[sp.spec_id].append(predict_model(sp, mdl, x_v))
            del x_v

        del df_rg
        pa.default_memory_pool().release_unused()
        row_offset += rg_n

    return {
        sid: np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
        for sid, parts in chunks.items()
    }


def _train_fold_key(
    mode: str, stride: int, max_train_rows: int | None, train_dates_eff: tuple[str, ...]
) -> str:
    payload = f"{mode}|stride={stride}|max={max_train_rows}|" + ",".join(train_dates_eff)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def run_block1_from_disk(
    data_dir: Path,
    *,
    mode: str = "smoke",
    windows_to_run: tuple[str, ...] | None = None,
    n_jobs: int = 4,
    n_boot: int = 2000,
    seed: int = 42,
    embargo: int = EMBARGO_ERAS,
    oos_len: int = 52,
    n_windows: int = 5,
    train_era_stride: int = 4,
    max_train_rows: int | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Low-RAM streaming execution of Block 1 directly from Numerai v6.0 parquet files.

    Fits one ``(cohort, feature_set)`` training slice at a time, immediately frees the
    training matrix, and streams ``validation.parquet`` one row group (~200k rows) at a
    time for DEV and OOS inference so peak RSS stays strictly bounded (< ~3.5 GB).
    """
    t0 = time.time()
    pa.set_cpu_count(min(2, max(1, n_jobs)))
    pa.set_io_thread_count(min(2, max(1, n_jobs)))
    features_meta = json.loads((data_dir / "features.json").read_text())
    fsets_raw = features_meta["feature_sets"]
    feature_sets: dict[str, list[str]] = {
        "small": list(fsets_raw["small"]),
        "medium": list(fsets_raw["medium"]),
        "all": list(fsets_raw["all"]),
    }

    # Lightweight metadata index (~60 MB RAM total)
    tr_dates_col = pd.read_parquet(data_dir / "train.parquet", columns=["date"])["date"].astype(str)
    va_meta = pd.read_parquet(data_dir / "validation.parquet", columns=["date", "target"])
    bm_meta = pd.read_parquet(
        data_dir / "validation_benchmark_models.parquet", columns=["date", "lgbm_jupiter_60"]
    )
    va_dates_arr = va_meta["date"].astype(str).to_numpy()
    bm_dates_arr = bm_meta["date"].astype(str).to_numpy()
    if len(va_dates_arr) != len(bm_dates_arr) or not bool((va_dates_arr == bm_dates_arr).all()):
        raise ValueError("Row/date mismatch between validation.parquet and benchmark models.")
    va_target_arr = va_meta["target"].to_numpy(dtype=np.float32)
    bm_vals_arr = bm_meta["lgbm_jupiter_60"].to_numpy(dtype=np.float32)

    train_date_set = set(tr_dates_col.unique().tolist())
    val_date_set = set(np.unique(va_dates_arr).tolist())
    all_dates = sorted(train_date_set | val_date_set)
    va_valid_global = np.isfinite(va_target_arr) & np.isfinite(bm_vals_arr)
    benchmark_dates = sorted(np.unique(va_dates_arr[va_valid_global]).tolist())
    del tr_dates_col, va_meta, bm_meta
    pa.default_memory_pool().release_unused()
    gc.collect()

    splits_by_window = build_walkforward_splits(
        all_dates=all_dates,
        benchmark_dates=benchmark_dates,
        embargo=embargo,
        oos_len=oos_len,
        n_windows=n_windows,
    )
    selected_windows = (
        (f"W{n_windows}",)
        if (windows_to_run is None and mode == "smoke")
        else (tuple(splits_by_window.keys()) if windows_to_run is None else windows_to_run)
    )

    specs: list[ModelSpec] = build_candidate_grid(mode=mode)
    specs_by_fset: dict[str, list[ModelSpec]] = {}
    for spec in specs:
        specs_by_fset.setdefault(spec.feature_set, []).append(spec)

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        fold_cache_dir = checkpoint_dir / "_fold_cache"
    else:
        fold_cache_dir = None

    # Count identical deterministic training folds across selected windows to cache reusable folds
    fold_counts: Counter[str] = Counter()
    for wid in selected_windows:
        for sp in splits_by_window[wid]:
            td_eff = sp.train_dates[::train_era_stride] if train_era_stride > 1 else sp.train_dates
            fold_counts[_train_fold_key(mode, train_era_stride, max_train_rows, td_eff)] += 1
    va_valid_dates = va_dates_arr[va_valid_global]

    window_outputs: dict[str, Any] = {}
    rng_sub = np.random.default_rng(seed)

    for wid in selected_windows:
        ckpt_path = checkpoint_dir / f"window_{wid}.json" if checkpoint_dir is not None else None
        if resume and ckpt_path is not None and ckpt_path.exists():
            window_outputs[wid] = json.loads(ckpt_path.read_text())
            print(f"[block1] resumed {wid} from {ckpt_path}", flush=True)
            continue

        tw0 = time.time()
        w_splits = splits_by_window[wid]
        oos_dates_set = set(w_splits[0].oos_dates)
        if not oos_dates_set.issubset(val_date_set):
            raise ValueError(f"OOS dates for {wid} not contained in validation.parquet.")
        oos_mask_global = va_valid_global & np.isin(va_dates_arr, list(oos_dates_set))
        oos_dates_s = pd.Series(va_dates_arr[oos_mask_global])
        oos_targets_s = pd.Series(va_target_arr[oos_mask_global])
        oos_bench_s = pd.Series(bm_vals_arr[oos_mask_global])

        designs_out: dict[str, Any] = {}
        for design in ("1A_staggered", "1B_aligned_dev"):
            d_splits = [sp for sp in w_splits if sp.design == design]
            summaries: list[CandidateSummary] = []
            oos_pred_cols: dict[str, np.ndarray] = {}
            dev_pred_store: dict[str, tuple[pd.Series, np.ndarray]] = {}

            for sp in d_splits:
                tc0 = time.time()
                train_dates_eff = (
                    sp.train_dates[::train_era_stride] if train_era_stride > 1 else sp.train_dates
                )
                train_dates_set = set(train_dates_eff)
                dev_dates_set = set(sp.dev_dates)
                if not dev_dates_set.issubset(val_date_set):
                    raise ValueError(
                        f"DEV dates for {wid}/{sp.cohort_id} not contained in validation.parquet."
                    )

                dev_mask_global = va_valid_global & np.isin(va_dates_arr, list(dev_dates_set))
                dev_dates_s = pd.Series(va_dates_arr[dev_mask_global])
                dev_targets_s = pd.Series(va_target_arr[dev_mask_global])
                dev_bench_s = pd.Series(bm_vals_arr[dev_mask_global])
                dev_unique = sorted(dev_dates_s.unique().tolist())
                mid_idx = max(1, len(dev_unique) // 2)
                h1_dates = set(dev_unique[:mid_idx])
                h2_dates = set(dev_unique[mid_idx:])

                n_train_rows_logged = 0
                fk = _train_fold_key(mode, train_era_stride, max_train_rows, train_dates_eff)
                cache_path = (
                    fold_cache_dir / f"{fk}.parquet"
                    if (fold_cache_dir is not None and fold_counts[fk] > 1)
                    else None
                )

                dev_preds_all_specs: dict[str, np.ndarray] = {}
                oos_preds_all_specs: dict[str, np.ndarray] = {}

                if cache_path is not None and cache_path.exists():
                    cached_df = pd.read_parquet(cache_path)
                    dev_loc = np.isin(va_valid_dates, list(dev_dates_set))
                    oos_loc = np.isin(va_valid_dates, list(oos_dates_set))
                    for spec in specs:
                        arr = cached_df[spec.spec_id].to_numpy(dtype=np.float64, copy=False)
                        dev_preds_all_specs[spec.spec_id] = arr[dev_loc].copy()
                        oos_preds_all_specs[spec.spec_id] = arr[oos_loc].copy()
                    del cached_df
                    gc.collect()
                    print(
                        f"[block1] {wid}/{design}/{sp.cohort_id}: cache hit ({fk}) "
                        f"in {time.time() - tc0:.1f}s",
                        flush=True,
                    )
                else:
                    all_valid_preds_for_cache: dict[str, np.ndarray] = {}
                    for fset, group_specs in specs_by_fset.items():
                        fcols = feature_sets[fset]
                        tcols = sorted({"target"} | {s.target_col for s in group_specs})
                        tr_cols = ["date", *tcols, *fcols]

                        tr_parts: list[pd.DataFrame] = []
                        tr_need = train_dates_set & train_date_set
                        va_need = train_dates_set & val_date_set
                        if tr_need:
                            tr_parts.append(
                                _stream_read_dates(data_dir / "train.parquet", tr_need, tr_cols)
                            )
                        if va_need:
                            tr_parts.append(
                                _stream_read_dates(
                                    data_dir / "validation.parquet", va_need, tr_cols
                                )
                            )
                        tr_df = (
                            tr_parts[0]
                            if len(tr_parts) == 1
                            else pd.concat(tr_parts, ignore_index=True, copy=False)
                        )
                        del tr_parts
                        if max_train_rows is not None and len(tr_df) > max_train_rows:
                            keep_ix = np.sort(
                                rng_sub.choice(len(tr_df), size=max_train_rows, replace=False)
                            )
                            tr_df = tr_df.iloc[keep_ix].reset_index(drop=True)
                        n_train_rows_logged = len(tr_df)

                        x_tr, enc, num_cols, cat_cols = _fit_encoder_and_matrix(tr_df, fcols)
                        y_cache = {
                            tc: tr_df[tc].to_numpy(dtype=np.float32, copy=True) for tc in tcols
                        }
                        del tr_df
                        pa.default_memory_pool().release_unused()
                        gc.collect()

                        # Fit all models for this feature set, then release x_tr BEFORE inference
                        fitted_models: list[tuple[ModelSpec, Any]] = []
                        for spec in group_specs:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", ConvergenceWarning)
                                mdl = fit_model(spec, x_tr, y_cache[spec.target_col], n_jobs=n_jobs)
                            fitted_models.append((spec, mdl))
                        del x_tr, y_cache
                        gc.collect()

                        if cache_path is not None:
                            valid_preds = _stream_predict_all_valid(
                                data_dir=data_dir,
                                bm_dates=bm_dates_arr,
                                bm_vals=bm_vals_arr,
                                fcols=fcols,
                                num_cols=num_cols,
                                cat_cols=cat_cols,
                                enc=enc,
                                fitted_models=fitted_models,
                            )
                            dev_loc = np.isin(va_valid_dates, list(dev_dates_set))
                            oos_loc = np.isin(va_valid_dates, list(oos_dates_set))
                            for sp_m, _ in fitted_models:
                                arr = valid_preds[sp_m.spec_id]
                                all_valid_preds_for_cache[sp_m.spec_id] = arr
                                dev_preds_all_specs[sp_m.spec_id] = arr[dev_loc].copy()
                                oos_preds_all_specs[sp_m.spec_id] = arr[oos_loc].copy()
                            del valid_preds
                        else:
                            dev_preds, oos_preds = _stream_predict_validation(
                                data_dir=data_dir,
                                bm_dates=bm_dates_arr,
                                bm_vals=bm_vals_arr,
                                dev_dates_set=dev_dates_set,
                                oos_dates_set=oos_dates_set,
                                fcols=fcols,
                                num_cols=num_cols,
                                cat_cols=cat_cols,
                                enc=enc,
                                fitted_models=fitted_models,
                            )
                            dev_preds_all_specs.update(dev_preds)
                            oos_preds_all_specs.update(oos_preds)
                            del dev_preds, oos_preds
                        del fitted_models, enc
                        gc.collect()

                    if cache_path is not None and all_valid_preds_for_cache:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp_cache = cache_path.with_suffix(".tmp.parquet")
                        pd.DataFrame(all_valid_preds_for_cache).to_parquet(tmp_cache, index=False)
                        tmp_cache.replace(cache_path)
                        del all_valid_preds_for_cache
                        gc.collect()

                    print(
                        f"[block1] {wid}/{design}/{sp.cohort_id}: {len(specs)} models fit on "
                        f"{n_train_rows_logged:,} rows in {time.time() - tc0:.1f}s",
                        flush=True,
                    )

                for spec in specs:
                    p_dev = dev_preds_all_specs[spec.spec_id]
                    p_oos = oos_preds_all_specs[spec.spec_id]
                    if len(p_dev) != len(dev_dates_s) or len(p_oos) != len(oos_dates_s):
                        raise ValueError(
                            f"Prediction length mismatch for {wid}/{sp.cohort_id}/{spec.spec_id}"
                        )
                    cid = f"{sp.cohort_id}__{spec.spec_id}"
                    dev_sc = per_era_scores(
                        pd.DataFrame({cid: p_dev}),
                        dev_targets_s,
                        dev_bench_s,
                        dev_dates_s,
                    )
                    c_series = dev_sc["corr"][cid]
                    b_series = dev_sc["bmc"][cid]
                    bc_series = dev_sc["bench_corr"][cid]
                    h1_vals = c_series.loc[c_series.index.isin(h1_dates)].to_numpy()
                    h2_vals = c_series.loc[c_series.index.isin(h2_dates)].to_numpy()

                    summaries.append(
                        CandidateSummary(
                            candidate_id=cid,
                            cohort=sp.cohort_id,
                            family=spec.family,
                            is_control=spec.is_control,
                            dev_corr=float(np.nanmean(c_series.to_numpy())),
                            dev_bmc=float(np.nanmean(b_series.to_numpy())),
                            dev_corr_h1=float(np.nanmean(h1_vals)) if len(h1_vals) else 0.0,
                            dev_corr_h2=float(np.nanmean(h2_vals)) if len(h2_vals) else 0.0,
                            dev_bench_corr=float(np.nanmean(bc_series.to_numpy())),
                        )
                    )
                    oos_pred_cols[cid] = p_oos
                    dev_pred_store[cid] = (dev_dates_s, p_dev)

                del dev_preds_all_specs, oos_preds_all_specs
                gc.collect()

            # Pairwise DEV peer correlations on common pre-embargo DEV dates
            common_dev_dates = set.intersection(*(set(sp.dev_dates) for sp in d_splits))
            dev_corr_lookup: dict[tuple[str, str], float] = {}
            if common_dev_dates:
                ref_dates_list = sorted(common_dev_dates)
                aligned_cols: dict[str, np.ndarray] = {}
                ref_dates_series: pd.Series | None = None
                for cid, (ds, pv) in dev_pred_store.items():
                    m_common = ds.isin(common_dev_dates).to_numpy()
                    aligned_cols[cid] = pv[m_common]
                    if ref_dates_series is None:
                        ref_dates_series = ds.loc[m_common].reset_index(drop=True)
                if ref_dates_series is not None and len(ref_dates_list) >= 3:
                    lens = {len(v) for v in aligned_cols.values()}
                    if len(lens) == 1:
                        dev_corr_lookup = _pairwise_spearman_dict(
                            pd.DataFrame(aligned_cols), ref_dates_series
                        )

            oos_preds_df = pd.DataFrame(oos_pred_cols)
            oos_scores = per_era_scores(
                oos_preds_df,
                oos_targets_s,
                oos_bench_s,
                oos_dates_s,
            )

            designs_out[design] = _evaluate_pool_design(
                design_name=design,
                window_id=wid,
                summaries=summaries,
                oos_preds_df=oos_preds_df,
                oos_scores=oos_scores,
                oos_targets=oos_targets_s,
                oos_benchmark=oos_bench_s,
                oos_dates=oos_dates_s,
                dev_corr_lookup=dev_corr_lookup,
                k_values=(3, 5) if mode == "smoke" else (5, 10),
                n_boot=n_boot,
                seed=seed,
            )
            del oos_preds_df, dev_pred_store, oos_pred_cols
            gc.collect()

        w_out = {
            "oos_start": w_splits[0].oos_dates[0],
            "oos_end": w_splits[0].oos_dates[-1],
            "n_oos_eras": len(w_splits[0].oos_dates),
            "elapsed_seconds": round(time.time() - tw0, 2),
            "designs": designs_out,
        }
        window_outputs[wid] = w_out
        if ckpt_path is not None:
            ckpt_path.write_text(json.dumps(w_out, indent=2, ensure_ascii=False))
            print(
                f"[block1] saved {wid} ({w_out['oos_start']}..{w_out['oos_end']}) "
                f"in {w_out['elapsed_seconds']}s -> {ckpt_path}",
                flush=True,
            )

    return {
        "mode": mode,
        "embargo_eras": embargo,
        "n_specs_per_cohort": len(specs),
        "elapsed_seconds": round(time.time() - t0, 2),
        "windows": window_outputs,
    }


def load_numerai_public_panel(
    data_dir: Path,
    *,
    mode: str = "smoke",
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load public Numerai v6.0 parquet files with column pruning and compact dtypes."""
    features_meta = json.loads((data_dir / "features.json").read_text())
    fsets_raw = features_meta["feature_sets"]
    feature_sets: dict[str, list[str]] = {
        "small": list(fsets_raw["small"]),
        "medium": list(fsets_raw["medium"]),
        "all": list(fsets_raw["all"]),
    }

    specs = build_candidate_grid(mode=mode)
    needed_features = sorted({col for sp in specs for col in feature_sets[sp.feature_set]})
    needed_targets = sorted({"target"} | {sp.target_col for sp in specs})
    read_cols = ["date"] + needed_targets + needed_features

    train_df = pd.read_parquet(data_dir / "train.parquet", columns=read_cols)
    train_df["lgbm_jupiter_60"] = np.full(len(train_df), np.nan, dtype=np.float32)

    val_df = pd.read_parquet(data_dir / "validation.parquet", columns=read_cols)
    bm_df = pd.read_parquet(
        data_dir / "validation_benchmark_models.parquet",
        columns=["lgbm_jupiter_60"],
    )
    if len(val_df) != len(bm_df):
        raise ValueError(
            f"Row mismatch between validation.parquet ({len(val_df)}) "
            f"and validation_benchmark_models.parquet ({len(bm_df)})."
        )
    val_df["lgbm_jupiter_60"] = bm_df["lgbm_jupiter_60"].to_numpy(dtype=np.float32)

    panel = pd.concat([train_df, val_df], ignore_index=True, copy=False)
    return panel, feature_sets


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
