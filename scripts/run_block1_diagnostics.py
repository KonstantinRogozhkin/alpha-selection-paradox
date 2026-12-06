#!/usr/bin/env python3
"""Block 1 v3 deep diagnostics: Design 1B audit, exact per-window Simpson CIs,
fixed-model DEV-window counterfactual, real-data high-rho Proposition 2 test,
Andrew Lo (2002) autocorrelation-adjusted Sharpe, non-overlapping 12-week subsampling,
Politis-Romano block-length sensitivity, and 12-era purged model & selector CSCV PBO.

Strictly public & IP-clean:
- Reads public Numerai v6.0 parquet files ONLY via CLI ``--data-dir`` (default
  ``data/numerai``) and records strictly sanitized provenance
  ``"dataset": "numerai-public-v6.0"`` (never writing any local path or hostname).
- Peak memory stays bounded (< ~2.5 GB) via row-group streaming and float32 prediction buffers.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

from alpha_selection.block1_numerai import (
    EMBARGO_ERAS,
    _fit_encoder_and_matrix,
    _pairwise_spearman_dict,
    _stream_predict_all_valid,
    _stream_read_dates,
    build_walkforward_splits,
)
from alpha_selection.metrics import (
    gaussianize,
    per_era_scores,
    rank_blend,
)
from alpha_selection.models import ModelSpec, build_candidate_grid, fit_model
from alpha_selection.selection import ALL_SELECTION_RULES, CandidateSummary, select_candidates
from alpha_selection.statistics import (
    simpson_covariance_decomposition,
    time_block_bootstrap_ci,
)

DEFAULT_SEED = 20261205


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats to strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 3 or float(np.std(xv)) == 0.0 or float(np.std(yv)) == 0.0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 3 or len(np.unique(xv)) < 2 or len(np.unique(yv)) < 2:
        return float("nan")
    return float(stats.spearmanr(xv, yv).statistic)


def _simpson_with_strict_cb_star(
    scores: np.ndarray,
    outcomes: np.ndarray,
    cohorts: np.ndarray,
) -> dict[str, Any]:
    """Run exact Simpson decomposition enforcing ``cb_star = None`` (NaN) whenever ``C_W <= 0``."""
    dec = simpson_covariance_decomposition(scores, outcomes, cohorts)
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    vsw = float(dec["within_score_var"])  # type: ignore[arg-type]
    vsb = float(dec["between_score_var"])  # type: ignore[arg-type]
    var_ratio = float(dec["score_var_ratio"])  # type: ignore[arg-type]
    r_pool = float(dec["pooled_pearson_r"])  # type: ignore[arg-type]
    r_cent = float(dec["cohort_centered_pearson_r"])  # type: ignore[arg-type]
    rho_pool = float(dec["pooled_spearman_rho"])  # type: ignore[arg-type]
    rho_with = float(dec["weighted_within_spearman_rho"])  # type: ignore[arg-type]

    # Proposition 1 hurdle C_B* is defined strictly for positive within-cohort signal C_W > 0
    if cw > 0.0 and math.isfinite(var_ratio):
        cb_star: float | None = cw * (math.sqrt(1.0 + var_ratio) - 1.0)
        if cb < -cw:
            regime = "sign_reversal"
        elif cb < cb_star:
            regime = "variance_attenuation_below_hurdle"
        else:
            regime = "above_hurdle"
    else:
        cb_star = None
        regime = "non_positive_within_signal"

    return {
        "n": int(dec["n"]),  # type: ignore[arg-type]
        "n_cohorts": int(dec["n_cohorts"]),  # type: ignore[arg-type]
        "total_cov": float(dec["total_cov"]),  # type: ignore[arg-type]
        "within_cov": cw,
        "between_cov": cb,
        "identity_error": float(dec["identity_error"]),  # type: ignore[arg-type]
        "within_score_var": vsw,
        "between_score_var": vsb,
        "score_var_ratio": var_ratio,
        "cb_star": cb_star,
        "pooled_pearson_r": r_pool,
        "cohort_centered_pearson_r": r_cent,
        "centered_minus_pooled_pearson": (
            r_cent - r_pool if math.isfinite(r_cent) and math.isfinite(r_pool) else float("nan")
        ),
        "pooled_spearman_rho": rho_pool,
        "weighted_within_spearman_rho": rho_with,
        "within_minus_pooled_spearman": float(dec["within_minus_pooled_spearman"]),  # type: ignore[arg-type]
        "sign_reversal": bool(dec["sign_reversal"]),
        "variance_attenuation": bool(cw > 0.0 and cb_star is not None and cb < cb_star),
        "regime_classification": regime,
    }


def extract_design_1b_and_universe_shift(block1_results: dict[str, Any]) -> dict[str, Any]:
    """Extract complete 12-rule Design 1B & 1A summary tables at K=5 and K=10 + universe shift."""
    windows = sorted(block1_results["windows"].keys())
    out: dict[str, Any] = {"windows": windows, "designs": {}}

    for design in ("1A_staggered", "1B_aligned_dev"):
        d_out: dict[str, Any] = {}
        for k_lbl in ("K=5", "K=10"):
            rules_summary: dict[str, Any] = {}
            # Random-K analytical baseline
            rk_means = [
                float(
                    block1_results["windows"][w]["designs"][design]["selector_results"][k_lbl][
                        "random_k"
                    ]["mean_member_oos_bmc"]
                )
                for w in windows
            ]
            rk_fps = [
                float(
                    block1_results["windows"][w]["designs"][design]["selector_results"][k_lbl][
                        "random_k"
                    ]["false_positive_rate"]
                )
                for w in windows
            ]
            rules_summary["random_k"] = {
                "mean_member_oos_bmc": float(np.mean(rk_means)),
                "mean_false_positive_rate": float(np.mean(rk_fps)),
                "per_window_member_oos_bmc": dict(zip(windows, rk_means, strict=True)),
            }

            n_neg_bmc = 0
            n_neg_sharpe = 0
            for rule in ALL_SELECTION_RULES:
                ens_bmc = []
                ens_sh = []
                mem_bmc = []
                ens_corr = []
                ens_corr_sh = []
                fp_rates = []
                neffs = []
                for w in windows:
                    r_rec = block1_results["windows"][w]["designs"][design]["selector_results"][
                        k_lbl
                    ][rule]
                    ens_bmc.append(float(r_rec["ensemble_oos_bmc_mean"]))
                    ens_sh.append(float(r_rec["ensemble_oos_bmc_sharpe"]))
                    mem_bmc.append(float(r_rec["mean_member_oos_bmc"]))
                    ens_corr.append(float(r_rec["ensemble_oos_corr_mean"]))
                    ens_corr_sh.append(float(r_rec["ensemble_oos_corr_sharpe"]))
                    fp_rates.append(float(r_rec["false_positive_rate"]))
                    neffs.append(float(r_rec["diversification"]["n_eff_bets"]))

                mean_b = float(np.mean(ens_bmc))
                mean_s = float(np.mean(ens_sh))
                if mean_b < 0.0:
                    n_neg_bmc += 1
                if mean_s < 0.0:
                    n_neg_sharpe += 1

                rules_summary[rule] = {
                    "mean_ensemble_oos_bmc": mean_b,
                    "mean_ensemble_oos_bmc_sharpe": mean_s,
                    "mean_member_oos_bmc": float(np.mean(mem_bmc)),
                    "mean_ensemble_oos_corr": float(np.mean(ens_corr)),
                    "mean_ensemble_oos_corr_sharpe": float(np.mean(ens_corr_sh)),
                    "mean_false_positive_rate": float(np.mean(fp_rates)),
                    "mean_n_eff_bets": float(np.mean(neffs)),
                    "n_windows_positive_bmc": int(sum(x > 0.0 for x in ens_bmc)),
                    "per_window_ensemble_oos_bmc": dict(zip(windows, ens_bmc, strict=True)),
                    "per_window_ensemble_oos_bmc_sharpe": dict(zip(windows, ens_sh, strict=True)),
                }

            d_out[k_lbl] = {
                "rules": rules_summary,
                "n_rules_total": len(ALL_SELECTION_RULES),
                "n_rules_negative_mean_bmc": n_neg_bmc,
                "n_rules_negative_mean_sharpe": n_neg_sharpe,
                "all_12_rules_negative": bool(n_neg_bmc == 12 and n_neg_sharpe == 12),
            }
        out["designs"][design] = d_out

    # Explicit verification block for Design 1B findings and 1A vs 1B universe shift
    b1_k5 = out["designs"]["1B_aligned_dev"]["K=5"]["rules"]
    b1_k10 = out["designs"]["1B_aligned_dev"]["K=10"]
    a1_k5 = out["designs"]["1A_staggered"]["K=5"]["rules"]

    out["verification_checks"] = {
        "design_1b_k5_naive_pooled_corr_sharpe": b1_k5["naive_pooled_corr"][
            "mean_ensemble_oos_bmc_sharpe"
        ],
        "design_1b_k5_naive_pooled_corr_mean_bmc": b1_k5["naive_pooled_corr"][
            "mean_ensemble_oos_bmc"
        ],
        "design_1b_k5_cohort_delta_bmc_sharpe": b1_k5["cohort_delta_bmc"][
            "mean_ensemble_oos_bmc_sharpe"
        ],
        "design_1b_k5_cohort_delta_bmc_mean_bmc": b1_k5["cohort_delta_bmc"][
            "mean_ensemble_oos_bmc"
        ],
        "design_1b_k10_all_12_rules_negative": b1_k10["all_12_rules_negative"],
        "universe_shift_equal_all_1a_mean_bmc": a1_k5["equal_all"]["mean_ensemble_oos_bmc"],
        "universe_shift_equal_all_1b_mean_bmc": b1_k5["equal_all"]["mean_ensemble_oos_bmc"],
        "universe_shift_equal_all_1a_sharpe": a1_k5["equal_all"]["mean_ensemble_oos_bmc_sharpe"],
        "universe_shift_equal_all_1b_sharpe": b1_k5["equal_all"]["mean_ensemble_oos_bmc_sharpe"],
        "universe_shift_delta_1b_minus_1a_bmc": (
            b1_k5["equal_all"]["mean_ensemble_oos_bmc"]
            - a1_k5["equal_all"]["mean_ensemble_oos_bmc"]
        ),
    }
    return out


def extract_exact_per_window_simpson(block1_results: dict[str, Any]) -> dict[str, Any]:
    """Compute exact per-window Pearson, Spearman, C_B* (None if C_W <= 0), and 95% CIs."""
    windows = sorted(block1_results["windows"].keys())
    out: dict[str, Any] = {}

    for design in ("1A_staggered", "1B_aligned_dev"):
        d_rows: dict[str, Any] = {}
        for wid in windows:
            w_rec = block1_results["windows"][wid]
            dd = w_rec["designs"][design]
            non_ctrl = [c for c in dd["candidates"] if not c["is_control"]]
            cohorts = np.asarray([c["cohort"] for c in non_ctrl])
            dev_bmc = np.asarray([float(c["dev_bmc"]) for c in non_ctrl], dtype=np.float64)
            dev_corr = np.asarray([float(c["dev_corr"]) for c in non_ctrl], dtype=np.float64)
            oos_bmc = np.asarray([float(c["oos_bmc"]) for c in non_ctrl], dtype=np.float64)

            bmc_dec = _simpson_with_strict_cb_star(dev_bmc, oos_bmc, cohorts)
            corr_dec = _simpson_with_strict_cb_star(dev_corr, oos_bmc, cohorts)

            d_rows[wid] = {
                "oos_start": w_rec["oos_start"],
                "oos_end": w_rec["oos_end"],
                "n_candidates_non_control": len(non_ctrl),
                "dev_bmc_vs_oos_bmc": {
                    **bmc_dec,
                    "bootstrap_ci_within_minus_pooled_spearman": dd[
                        "bootstrap_ci_simpson_bmc_within_minus_pooled"
                    ],
                },
                "dev_corr_vs_oos_bmc": {
                    **corr_dec,
                    "bootstrap_ci_within_minus_pooled_spearman": dd[
                        "bootstrap_ci_simpson_corr_within_minus_pooled"
                    ],
                },
                "stored_window_cscv_pbo": dd["cscv_pbo"],
            }
        out[design] = d_rows
    return out


def lo2002_sharpe_diagnostics(
    series: np.ndarray,
    *,
    periods_per_year: int = 52,
    nw_lags: int = 12,
    q_horizon: int = 12,
) -> dict[str, Any]:
    """Compute exact lag-1..L autocorrelations, Ljung-Box Q(L), and Andrew Lo (2002)
    autocorrelation-adjusted Sharpe ratio (Newey-West Bartlett kernel with ``lags=nw_lags``
    and exact q-period overlap factor).
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    t_len = len(x)
    if t_len < max(nw_lags + 4, 16):
        raise ValueError(f"Series length {t_len} too short for nw_lags={nw_lags}.")

    mean_x = float(np.mean(x))
    xc = x - mean_x
    sd_sample = float(np.std(x, ddof=1))
    gamma0 = float(np.dot(xc, xc) / float(t_len))
    if gamma0 <= 1e-18 or sd_sample <= 1e-18:
        return {
            "n_periods": t_len,
            "mean": mean_x,
            "sd": sd_sample,
            "naive_sharpe": 0.0,
            "lo2002_nw12_sharpe": 0.0,
            "lo2002_nw12_inflation_factor": 1.0,
            "lo2002_q12_sharpe": 0.0,
            "lo2002_q12_inflation_factor": 1.0,
            "autocorrelations": {f"lag_{k}": 0.0 for k in range(1, nw_lags + 1)},
            "ljung_box_q": 0.0,
            "ljung_box_p_value": 1.0,
        }

    acfs: dict[str, float] = {}
    acf_vals: list[float] = []
    omega_nw = gamma0
    for k in range(1, nw_lags + 1):
        gamma_k = float(np.dot(xc[k:], xc[:-k]) / float(t_len))
        rho_k = gamma_k / gamma0
        acfs[f"lag_{k}"] = rho_k
        acf_vals.append(rho_k)
        bartlett_w = 1.0 - float(k) / float(nw_lags + 1)
        omega_nw += 2.0 * bartlett_w * gamma_k

    # Guard against finite-sample negative variance (Bartlett kernel is PSD)
    omega_nw = max(omega_nw, 1e-18)
    nw_variance_ratio = omega_nw / gamma0
    nw_inflation_factor = math.sqrt(nw_variance_ratio)

    # Exact Lo (2002) q-period aggregation variance ratio: 1 + 2 * sum_{k=1}^{q-1} (1 - k/q) rho_k
    q_ratio = 1.0
    for k in range(1, min(q_horizon, len(acf_vals) + 1)):
        q_ratio += 2.0 * (1.0 - float(k) / float(q_horizon)) * acf_vals[k - 1]
    q_ratio = max(q_ratio, 1e-6)
    q_inflation_factor = math.sqrt(q_ratio)

    naive_sr = (mean_x / sd_sample) * math.sqrt(float(periods_per_year))
    lo_nw_sr = naive_sr / nw_inflation_factor
    lo_q_sr = naive_sr / q_inflation_factor

    # Ljung-Box Q(L) statistic
    lb_q = float(
        t_len
        * (t_len + 2)
        * sum((acf_vals[k - 1] ** 2) / float(t_len - k) for k in range(1, nw_lags + 1))
    )
    lb_p = float(stats.chi2.sf(lb_q, df=nw_lags))

    return {
        "n_periods": t_len,
        "mean": mean_x,
        "sd": sd_sample,
        "naive_sharpe": naive_sr,
        "lo2002_nw12_sharpe": lo_nw_sr,
        "lo2002_nw12_variance_ratio": nw_variance_ratio,
        "lo2002_nw12_inflation_factor": nw_inflation_factor,
        "lo2002_q12_sharpe": lo_q_sr,
        "lo2002_q12_variance_ratio": q_ratio,
        "lo2002_q12_inflation_factor": q_inflation_factor,
        "autocorrelations": acfs,
        "lag1_autocorr": acf_vals[0],
        "mean_lags_1_to_6_autocorr": float(np.mean(acf_vals[:6])),
        "mean_lags_1_to_11_autocorr": float(np.mean(acf_vals[: min(11, len(acf_vals))])),
        "lag12_autocorr": acf_vals[min(11, len(acf_vals) - 1)],
        "ljung_box_q12": lb_q,
        "ljung_box_p_value": lb_p,
    }


def non_overlapping_subsampled_bmc(
    series: np.ndarray,
    *,
    stride: int = 12,
    periods_per_year: int = 52,
) -> dict[str, Any]:
    """Strictly non-overlapping ``stride``-week subsampled OOS BMC across all phase offsets."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    ann_scale = math.sqrt(float(periods_per_year) / float(stride))

    offsets: list[dict[str, float]] = []
    for off in range(stride):
        sub = x[off::stride]
        n_sub = len(sub)
        m = float(np.mean(sub))
        sd = float(np.std(sub, ddof=1)) if n_sub >= 2 else float("nan")
        se = sd / math.sqrt(float(n_sub)) if n_sub >= 2 else float("nan")
        sr = (m / sd) * ann_scale if (math.isfinite(sd) and sd > 1e-12) else 0.0
        t_stat = m / se if (math.isfinite(se) and se > 1e-12) else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(n_sub - 1, 1)))
        offsets.append(
            {
                "offset": float(off),
                "n_obs": float(n_sub),
                "mean_bmc": m,
                "sd_bmc": sd,
                "se_bmc": se,
                "annualized_sharpe": sr,
                "t_stat": t_stat,
                "p_value_two_sided": p_val,
            }
        )

    sharpes = [o["annualized_sharpe"] for o in offsets]
    tstats = [o["t_stat"] for o in offsets]
    means = [o["mean_bmc"] for o in offsets]
    return {
        "stride_weeks": stride,
        "offset_0": offsets[0],
        "phase_summary": {
            "n_offsets": stride,
            "mean_n_obs": float(np.mean([o["n_obs"] for o in offsets])),
            "mean_bmc_across_offsets": float(np.mean(means)),
            "mean_sharpe_across_offsets": float(np.mean(sharpes)),
            "median_sharpe_across_offsets": float(np.median(sharpes)),
            "min_sharpe_across_offsets": float(np.min(sharpes)),
            "max_sharpe_across_offsets": float(np.max(sharpes)),
            "mean_t_stat_across_offsets": float(np.mean(tstats)),
            "median_t_stat_across_offsets": float(np.median(tstats)),
            "fraction_offsets_positive_mean": float(np.mean([m > 0.0 for m in means])),
        },
        "all_offsets": offsets,
    }


def purged_cscv_pbo(
    performance_matrix: np.ndarray,
    *,
    n_splits: int = 10,
    purge_eras: int = 12,
    max_combinations: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Combinatorially Symmetric Cross-Validation PBO with strict boundary purging.

    When ``purge_eras > 0``, every OOS period ``t`` within ``purge_eras`` eras of ANY
    in-sample period ``s`` (``min_{s in IS} |t - s| <= purge_eras``) is dropped before
    evaluating OOS performance, guaranteeing strictly zero overlap across 60-day
    (12-era) overlapping targets.
    """
    mat = np.asarray(performance_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("performance_matrix must be 2D with at least 2 models/rules.")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 4.")
    if purge_eras < 0:
        raise ValueError("purge_eras must be >= 0.")

    t_len, n_models = mat.shape
    block_size = t_len // n_splits
    if block_size < 2:
        raise ValueError(f"Insufficient periods ({t_len}) for n_splits={n_splits}.")

    t_used = block_size * n_splits
    trimmed = mat[:t_used]
    block_ranges = [np.arange(b * block_size, (b + 1) * block_size) for b in range(n_splits)]

    half = n_splits // 2
    all_combos = list(itertools.combinations(range(n_splits), half))
    if len(all_combos) > max_combinations:
        rng = np.random.default_rng(seed)
        chosen_ix = rng.choice(len(all_combos), size=max_combinations, replace=False)
        combos = [all_combos[int(i)] for i in sorted(chosen_ix)]
    else:
        combos = all_combos

    all_block_ids = set(range(n_splits))
    logits: list[float] = []
    oos_rel_ranks: list[float] = []
    oos_counts: list[int] = []
    skipped = 0

    for is_blocks in combos:
        is_set = set(is_blocks)
        oos_blocks = sorted(all_block_ids - is_set)
        is_idx = np.concatenate([block_ranges[b] for b in is_blocks])

        if purge_eras == 0:
            oos_idx = np.concatenate([block_ranges[b] for b in oos_blocks])
        else:
            # Drop every OOS index within purge_eras of any IS index
            is_mask = np.zeros(t_used, dtype=bool)
            is_mask[is_idx] = True
            contaminated = np.zeros(t_used, dtype=bool)
            for b in is_blocks:
                lo = max(0, b * block_size - purge_eras)
                hi = min(t_used, (b + 1) * block_size + purge_eras)
                contaminated[lo:hi] = True
            oos_idx = np.where((~is_mask) & (~contaminated))[0]

        if len(oos_idx) < 4:
            skipped += 1
            continue

        oos_counts.append(int(len(oos_idx)))
        is_mat = trimmed[is_idx]
        oos_mat = trimmed[oos_idx]

        is_mean = np.nanmean(is_mat, axis=0)
        is_std = np.nanstd(is_mat, axis=0, ddof=1)
        is_sr = np.where(is_std > 1e-12, is_mean / is_std, -np.inf)
        best_m = int(np.argmax(is_sr))

        oos_mean = np.nanmean(oos_mat, axis=0)
        oos_std = np.nanstd(oos_mat, axis=0, ddof=1)
        oos_sr = np.where(oos_std > 1e-12, oos_mean / oos_std, -np.inf)

        ranks = stats.rankdata(oos_sr, method="average")
        omega = float(ranks[best_m]) / float(n_models + 1)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        oos_rel_ranks.append(omega)
        logits.append(math.log(omega / (1.0 - omega)))

    logits_arr = np.asarray(logits, dtype=np.float64)
    return {
        "n_periods_used": int(t_used),
        "n_models": int(n_models),
        "n_splits": int(n_splits),
        "block_size": int(block_size),
        "purge_eras": int(purge_eras),
        "n_combinations_evaluated": int(len(logits)),
        "n_combinations_skipped": int(skipped),
        "min_oos_eras_after_purge": int(min(oos_counts)) if oos_counts else 0,
        "mean_oos_eras_after_purge": float(np.mean(oos_counts)) if oos_counts else 0.0,
        "pbo": float(np.mean(logits_arr < 0.0)) if len(logits_arr) else float("nan"),
        "median_logit": float(np.median(logits_arr)) if len(logits_arr) else float("nan"),
        "mean_oos_relative_rank": float(np.mean(oos_rel_ranks)) if oos_rel_ranks else float("nan"),
    }


def _politis_romano_sensitivity_suite(
    series: np.ndarray,
    *,
    block_lengths: tuple[int, ...] = (6, 12, 18, 26),
    n_boot: int = 5000,
    seed: int = DEFAULT_SEED,
    periods_per_year: int = 52,
) -> dict[str, Any]:
    """Evaluate Politis-Romano stationary block-bootstrap SE & 95% CI across block lengths."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    def _mean_fn(a: np.ndarray) -> float:
        return float(np.mean(a))

    def _sharpe_fn(a: np.ndarray) -> float:
        sd = float(np.std(a, ddof=1))
        return (float(np.mean(a)) / sd) * math.sqrt(float(periods_per_year)) if sd > 1e-12 else 0.0

    by_len: dict[str, Any] = {}
    base_se_mean: float | None = None
    base_se_sr: float | None = None
    for idx, bl in enumerate(block_lengths):
        ci_m = time_block_bootstrap_ci(
            arr, _mean_fn, mean_block_len=float(bl), n_boot=n_boot, seed=seed + idx * 10
        )
        ci_s = time_block_bootstrap_ci(
            arr, _sharpe_fn, mean_block_len=float(bl), n_boot=n_boot, seed=seed + idx * 10 + 1
        )
        if base_se_mean is None:
            base_se_mean = float(ci_m["se"])
            base_se_sr = float(ci_s["se"])
        by_len[f"L={bl}"] = {
            "mean_block_len": bl,
            "mean_bmc": {
                **ci_m,
                "ci_width": float(ci_m["ci_high"] - ci_m["ci_low"]),
                "se_ratio_vs_L6": float(ci_m["se"]) / base_se_mean if base_se_mean else 1.0,
            },
            "sharpe": {
                **ci_s,
                "ci_width": float(ci_s["ci_high"] - ci_s["ci_low"]),
                "se_ratio_vs_L6": float(ci_s["se"]) / base_se_sr if base_se_sr else 1.0,
            },
        }
    return by_len


def _benchmark_regime_shift_analysis(
    va_dates: np.ndarray,
    va_targets: np.ndarray,
    bm_vals: np.ndarray,
    bm_cols: list[str],
    total_bm_rows: int,
    total_bm_eras: int,
    splits_by_window: dict[str, list[Any]],
) -> dict[str, Any]:
    """Audit validation_benchmark_models.parquet schema and lgbm_jupiter_60 regime shift."""
    bm_df = pd.DataFrame({"lgbm_jupiter_60": bm_vals})
    sc = per_era_scores(bm_df, pd.Series(va_targets), pd.Series(bm_vals), pd.Series(va_dates))
    corr_s = sc["corr"]["lgbm_jupiter_60"].dropna()
    dates_idx = corr_s.index.astype(str)
    vals = corr_s.to_numpy(dtype=np.float64)

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        sub = vals[mask]
        diag = lo2002_sharpe_diagnostics(sub, periods_per_year=52, nw_lags=min(12, len(sub) - 5))
        return {
            "n_eras": int(len(sub)),
            "start_date": str(dates_idx[mask][0]),
            "end_date": str(dates_idx[mask][-1]),
            "mean_corr": float(np.mean(sub)),
            "sd_corr": float(np.std(sub, ddof=1)),
            "naive_sharpe": diag["naive_sharpe"],
            "lo2002_nw12_sharpe": diag["lo2002_nw12_sharpe"],
            "lo2002_nw12_inflation_factor": diag["lo2002_nw12_inflation_factor"],
        }

    def _diff_test(mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, float]:
        a, b = vals[mask_a], vals[mask_b]
        diff = float(np.mean(b) - np.mean(a))
        t_w, p_w = stats.ttest_ind(b, a, equal_var=False)
        # Newey-West HAC variance of mean for independent blocks a and b
        da = lo2002_sharpe_diagnostics(a, periods_per_year=52, nw_lags=min(12, len(a) - 5))
        db = lo2002_sharpe_diagnostics(b, periods_per_year=52, nw_lags=min(12, len(b) - 5))
        var_mean_a = (float(np.var(a, ddof=0)) * da["lo2002_nw12_variance_ratio"]) / len(a)
        var_mean_b = (float(np.var(b, ddof=0)) * db["lo2002_nw12_variance_ratio"]) / len(b)
        se_hac = math.sqrt(var_mean_a + var_mean_b)
        z_hac = diff / se_hac if se_hac > 1e-15 else 0.0
        p_hac = float(2.0 * stats.norm.sf(abs(z_hac)))
        return {
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "diff_b_minus_a": diff,
            "welch_t_stat": float(t_w),
            "welch_p_value": float(p_w),
            "hac_nw12_se": se_hac,
            "hac_nw12_z_stat": z_hac,
            "hac_nw12_p_value": p_hac,
        }

    m_pre2021 = dates_idx < "2021-01-01"
    m_post2021 = dates_idx >= "2021-01-01"
    m_pre2020 = dates_idx < "2020-01-01"
    m_post2020 = dates_idx >= "2020-01-01"
    oos_all_dates = set()
    for w in sorted(splits_by_window.keys()):
        oos_all_dates.update(splits_by_window[w][0].oos_dates)
    m_oos_w1_w5 = np.asarray([d in oos_all_dates for d in dates_idx], dtype=bool)

    by_year: dict[str, Any] = {}
    years_arr = np.asarray([d[:4] for d in dates_idx])
    for yr in sorted(np.unique(years_arr).tolist()):
        my = years_arr == yr
        sub = vals[my]
        sd = float(np.std(sub, ddof=1)) if len(sub) > 1 else float("nan")
        by_year[yr] = {
            "n_eras": int(len(sub)),
            "mean_corr": float(np.mean(sub)),
            "sd_corr": sd,
            "naive_sharpe": (float(np.mean(sub)) / sd) * math.sqrt(52.0)
            if math.isfinite(sd) and sd > 1e-12
            else 0.0,
        }

    by_window: dict[str, Any] = {}
    for wid in sorted(splits_by_window.keys()):
        w_dates = set(splits_by_window[wid][0].oos_dates)
        mw = np.asarray([d in w_dates for d in dates_idx], dtype=bool)
        by_window[wid] = _slice_stats(mw)

    return {
        "benchmark_parquet_columns": bm_cols,
        "n_official_benchmark_models_in_v6_parquet": len(
            [c for c in bm_cols if c not in ("numerai_ticker", "date", "era", "id")]
        ),
        "total_rows": total_bm_rows,
        "total_eras_in_benchmark_parquet": total_bm_eras,
        "valid_target_and_benchmark_eras": int(len(vals)),
        "valid_date_range": [str(dates_idx[0]), str(dates_idx[-1])],
        "lgbm_jupiter_60_full_valid": _slice_stats(np.ones(len(vals), dtype=bool)),
        "pre_2021_2019_2020": _slice_stats(m_pre2021),
        "post_2021_2021_2026": _slice_stats(m_post2021),
        "pre_2020_2019": _slice_stats(m_pre2020),
        "post_2020_2020_2026": _slice_stats(m_post2020),
        "oos_W1_W5_260w": _slice_stats(m_oos_w1_w5),
        "regime_shift_test_post2021_vs_pre2021": _diff_test(m_pre2021, m_post2021),
        "regime_shift_test_post2020_vs_pre2020": _diff_test(m_pre2020, m_post2020),
        "regime_shift_test_W1W5_vs_pre2021": _diff_test(m_pre2021, m_oos_w1_w5),
        "by_calendar_year": by_year,
        "by_oos_window": by_window,
    }


def _structural_cohort_map(specs: list[ModelSpec]) -> dict[str, str]:
    """Assign each non-control Block 1 model deterministically to a realistic vintage cohort."""
    mapping: dict[str, str] = {}
    for sp in specs:
        if sp.is_control:
            continue
        if sp.feature_set == "small":
            # 13 simpler small-feature models -> early archived vintage
            mapping[sp.spec_id] = "dev_early"
        elif (
            sp.feature_set == "all"
            or sp.family == "mlp"
            or "d7_" in sp.spec_id
            or "raw" in sp.spec_id
        ):
            # Complex all-feature, deep trees, raw-target, and neural models -> recent cohort
            mapping[sp.spec_id] = "dev_recent"
        else:
            # Medium-feature ridge, catboost, hgb, shallow/mid lgbm -> expanding cohort
            mapping[sp.spec_id] = "dev_expanding"
    return mapping


def _run_fixed_model_counterfactual(
    specs: list[ModelSpec],
    era_corr: pd.DataFrame,
    era_bmc: pd.DataFrame,
    splits_by_window: dict[str, list[Any]],
    *,
    n_random_partitions: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """TRUE Fixed-Model DEV-Window Counterfactual on Real Numerai v6.0 (ZERO Retraining!).

    Uses the EXACT SAME 35 frozen models (trained once on pre-2019 train.parquet) across
    all W1..W5 windows, varying ONLY their assigned DEV evaluation window while holding
    OOS predictions 100% identical.
    """
    non_ctrl_ids = [sp.spec_id for sp in specs if not sp.is_control]
    n_models = len(non_ctrl_ids)
    struct_map = _structural_cohort_map(specs)
    struct_cohorts = np.asarray([struct_map[sid] for sid in non_ctrl_ids])
    rng = np.random.default_rng(seed + 500)

    windows = sorted(splits_by_window.keys())
    per_window: dict[str, Any] = {}

    for wid in windows:
        w_splits = [sp for sp in splits_by_window[wid] if sp.design == "1A_staggered"]
        by_cid = {sp.cohort_id: sp for sp in w_splits}
        dev_windows = {
            "dev_early": list(by_cid["cohort_legacy_vintage"].dev_dates),
            "dev_expanding": list(by_cid["cohort_deep_expanding_s4"].dev_dates),
            "dev_recent": list(by_cid["cohort_recent_s3"].dev_dates),
        }
        oos_dates = list(by_cid["cohort_recent_s3"].oos_dates)

        # Exact OOS BMC for the 35 identical frozen models
        oos_bmc_vec = era_bmc.loc[oos_dates, non_ctrl_ids].mean(axis=0).to_numpy(dtype=np.float64)
        # DEV BMC and DEV CORR for the EXACT SAME 35 models on each of the 3 DEV windows
        dev_bmc_by_win = {
            cname: era_bmc.loc[dlist, non_ctrl_ids].mean(axis=0).to_numpy(dtype=np.float64)
            for cname, dlist in dev_windows.items()
        }
        dev_corr_by_win = {
            cname: era_corr.loc[dlist, non_ctrl_ids].mean(axis=0).to_numpy(dtype=np.float64)
            for cname, dlist in dev_windows.items()
        }

        def _topk_oos(score_v: np.ndarray, outcome_v: np.ndarray, k: int) -> float:
            ix = np.argsort(-score_v)[:k]
            return float(np.mean(outcome_v[ix]))

        # 1. Aligned DEV baseline (all 35 identical models scored on dev_recent)
        al_bmc = dev_bmc_by_win["dev_recent"]
        al_corr = dev_corr_by_win["dev_recent"]
        aligned_entry = {
            "n_models": n_models,
            "dev_bmc_vs_oos_bmc": {
                "pearson_r": _safe_pearson(al_bmc, oos_bmc_vec),
                "spearman_rho": _safe_spearman(al_bmc, oos_bmc_vec),
                "top5_mean_oos_bmc": _topk_oos(al_bmc, oos_bmc_vec, 5),
                "top10_mean_oos_bmc": _topk_oos(al_bmc, oos_bmc_vec, 10),
                "with_structural_labels_decomp": _simpson_with_strict_cb_star(
                    al_bmc, oos_bmc_vec, struct_cohorts
                ),
            },
            "dev_corr_vs_oos_bmc": {
                "pearson_r": _safe_pearson(al_corr, oos_bmc_vec),
                "spearman_rho": _safe_spearman(al_corr, oos_bmc_vec),
                "top5_mean_oos_bmc": _topk_oos(al_corr, oos_bmc_vec, 5),
                "top10_mean_oos_bmc": _topk_oos(al_corr, oos_bmc_vec, 10),
                "with_structural_labels_decomp": _simpson_with_strict_cb_star(
                    al_corr, oos_bmc_vec, struct_cohorts
                ),
            },
        }

        # 2. Full 3-copy replication (N=105 = 35 identical models x 3 staggered DEV windows)
        # Exact mathematical guarantee: mu_{Y,g} is identical across all 3 cohorts => C_B == 0!
        rep_cohorts = np.concatenate(
            [np.full(n_models, cn) for cn in ("dev_early", "dev_expanding", "dev_recent")]
        )
        rep_oos = np.tile(oos_bmc_vec, 3)
        rep_dev_bmc = np.concatenate(
            [dev_bmc_by_win[cn] for cn in ("dev_early", "dev_expanding", "dev_recent")]
        )
        rep_dev_corr = np.concatenate(
            [dev_corr_by_win[cn] for cn in ("dev_early", "dev_expanding", "dev_recent")]
        )
        rep_bmc_cent = np.concatenate(
            [
                dev_bmc_by_win[cn] - float(np.mean(dev_bmc_by_win[cn]))
                for cn in ("dev_early", "dev_expanding", "dev_recent")
            ]
        )
        rep_corr_cent = np.concatenate(
            [
                dev_corr_by_win[cn] - float(np.mean(dev_corr_by_win[cn]))
                for cn in ("dev_early", "dev_expanding", "dev_recent")
            ]
        )
        full_rep_entry = {
            "n_entries": int(len(rep_oos)),
            "dev_bmc_vs_oos_bmc": {
                **_simpson_with_strict_cb_star(rep_dev_bmc, rep_oos, rep_cohorts),
                "top5_mean_oos_bmc_pooled": _topk_oos(rep_dev_bmc, rep_oos, 5),
                "top5_mean_oos_bmc_centered": _topk_oos(rep_bmc_cent, rep_oos, 5),
                "top10_mean_oos_bmc_pooled": _topk_oos(rep_dev_bmc, rep_oos, 10),
                "top10_mean_oos_bmc_centered": _topk_oos(rep_bmc_cent, rep_oos, 10),
            },
            "dev_corr_vs_oos_bmc": {
                **_simpson_with_strict_cb_star(rep_dev_corr, rep_oos, rep_cohorts),
                "top5_mean_oos_bmc_pooled": _topk_oos(rep_dev_corr, rep_oos, 5),
                "top5_mean_oos_bmc_centered": _topk_oos(rep_corr_cent, rep_oos, 5),
                "top10_mean_oos_bmc_pooled": _topk_oos(rep_dev_corr, rep_oos, 10),
                "top10_mean_oos_bmc_centered": _topk_oos(rep_corr_cent, rep_oos, 10),
            },
        }

        # 3. Structural vintage assignment (exact same 35 models across 3 staggered DEV windows)
        st_dev_bmc = np.array(
            [dev_bmc_by_win[struct_map[sid]][i] for i, sid in enumerate(non_ctrl_ids)],
            dtype=np.float64,
        )
        st_dev_corr = np.array(
            [dev_corr_by_win[struct_map[sid]][i] for i, sid in enumerate(non_ctrl_ids)],
            dtype=np.float64,
        )
        st_bmc_cent = np.empty_like(st_dev_bmc)
        st_corr_cent = np.empty_like(st_dev_corr)
        for cn in ("dev_early", "dev_expanding", "dev_recent"):
            m = struct_cohorts == cn
            st_bmc_cent[m] = st_dev_bmc[m] - float(np.mean(st_dev_bmc[m]))
            st_corr_cent[m] = st_dev_corr[m] - float(np.mean(st_dev_corr[m]))

        structural_entry = {
            "cohort_counts": {
                cn: int(np.sum(struct_cohorts == cn))
                for cn in ("dev_early", "dev_expanding", "dev_recent")
            },
            "dev_bmc_vs_oos_bmc": {
                **_simpson_with_strict_cb_star(st_dev_bmc, oos_bmc_vec, struct_cohorts),
                "top5_mean_oos_bmc_pooled": _topk_oos(st_dev_bmc, oos_bmc_vec, 5),
                "top5_mean_oos_bmc_centered": _topk_oos(st_bmc_cent, oos_bmc_vec, 5),
                "top10_mean_oos_bmc_pooled": _topk_oos(st_dev_bmc, oos_bmc_vec, 10),
                "top10_mean_oos_bmc_centered": _topk_oos(st_bmc_cent, oos_bmc_vec, 10),
            },
            "dev_corr_vs_oos_bmc": {
                **_simpson_with_strict_cb_star(st_dev_corr, oos_bmc_vec, struct_cohorts),
                "top5_mean_oos_bmc_pooled": _topk_oos(st_dev_corr, oos_bmc_vec, 5),
                "top5_mean_oos_bmc_centered": _topk_oos(st_corr_cent, oos_bmc_vec, 5),
                "top10_mean_oos_bmc_pooled": _topk_oos(st_dev_corr, oos_bmc_vec, 10),
                "top10_mean_oos_bmc_centered": _topk_oos(st_corr_cent, oos_bmc_vec, 10),
            },
        }

        # 4. Random 3-cohort staggered assignment (500 partitions of the exact 35 models: 12/12/11)
        base_labels = np.array(["dev_early"] * 12 + ["dev_expanding"] * 12 + ["dev_recent"] * 11)
        rand_acc: dict[str, dict[str, list[float]]] = {
            mkey: {
                "r_pool": [],
                "r_cent": [],
                "rho_pool": [],
                "rho_with": [],
                "cw": [],
                "cb": [],
                "vsb_over_vsw": [],
                "top5_pool": [],
                "top5_cent": [],
                "cent_beats_pool_r": [],
            }
            for mkey in ("dev_bmc_vs_oos_bmc", "dev_corr_vs_oos_bmc")
        }
        for _ in range(n_random_partitions):
            perm_coh = rng.permutation(base_labels)
            for mkey, dmap in (
                ("dev_bmc_vs_oos_bmc", dev_bmc_by_win),
                ("dev_corr_vs_oos_bmc", dev_corr_by_win),
            ):
                s_vec = np.array(
                    [dmap[str(perm_coh[i])][i] for i in range(n_models)], dtype=np.float64
                )
                s_cent = np.empty_like(s_vec)
                for cn in ("dev_early", "dev_expanding", "dev_recent"):
                    mc = perm_coh == cn
                    s_cent[mc] = s_vec[mc] - float(np.mean(s_vec[mc]))
                dec = _simpson_with_strict_cb_star(s_vec, oos_bmc_vec, perm_coh)
                a = rand_acc[mkey]
                a["r_pool"].append(float(dec["pooled_pearson_r"]))
                a["r_cent"].append(float(dec["cohort_centered_pearson_r"]))
                a["rho_pool"].append(float(dec["pooled_spearman_rho"]))
                a["rho_with"].append(float(dec["weighted_within_spearman_rho"]))
                a["cw"].append(float(dec["within_cov"]))
                a["cb"].append(float(dec["between_cov"]))
                a["vsb_over_vsw"].append(float(dec["score_var_ratio"]))
                a["top5_pool"].append(_topk_oos(s_vec, oos_bmc_vec, 5))
                a["top5_cent"].append(_topk_oos(s_cent, oos_bmc_vec, 5))
                a["cent_beats_pool_r"].append(
                    float(dec["cohort_centered_pearson_r"] > dec["pooled_pearson_r"])
                )

        random_entry = {
            "n_partitions": n_random_partitions,
            "partition_sizes": [12, 12, 11],
            **{
                mkey: {
                    "mean_pooled_pearson_r": float(np.nanmean(a["r_pool"])),
                    "mean_centered_pearson_r": float(np.nanmean(a["r_cent"])),
                    "mean_centered_minus_pooled_pearson": float(
                        np.nanmean(np.asarray(a["r_cent"]) - np.asarray(a["r_pool"]))
                    ),
                    "prob_centered_beats_pooled_pearson": float(np.mean(a["cent_beats_pool_r"])),
                    "mean_pooled_spearman_rho": float(np.nanmean(a["rho_pool"])),
                    "mean_within_spearman_rho": float(np.nanmean(a["rho_with"])),
                    "mean_within_cov": float(np.nanmean(a["cw"])),
                    "mean_between_cov": float(np.nanmean(a["cb"])),
                    "mean_score_var_ratio_vsb_over_vsw": float(np.nanmean(a["vsb_over_vsw"])),
                    "mean_top5_oos_bmc_pooled": float(np.nanmean(a["top5_pool"])),
                    "mean_top5_oos_bmc_centered": float(np.nanmean(a["top5_cent"])),
                }
                for mkey, a in rand_acc.items()
            },
        }

        per_window[wid] = {
            "dev_window_lengths": {k: len(v) for k, v in dev_windows.items()},
            "dev_window_ranges": {k: [v[0], v[-1]] for k, v in dev_windows.items()},
            "oos_range": [oos_dates[0], oos_dates[-1]],
            "aligned_recent_dev": aligned_entry,
            "staggered_full_replication_105": full_rep_entry,
            "staggered_structural_assignment": structural_entry,
            "staggered_random_assignment_500": random_entry,
        }

    # Summarize averages across W1..W5 and W2..W5 (where all 3 DEV windows are distinct)
    summary: dict[str, Any] = {}
    for span_name, wlist in (("W1_to_W5", windows), ("W2_to_W5_distinct_dev", windows[1:])):
        summary[span_name] = {}
        for mkey in ("dev_bmc_vs_oos_bmc", "dev_corr_vs_oos_bmc"):
            summary[span_name][mkey] = {
                "aligned_mean_pearson_r": float(
                    np.mean([per_window[w]["aligned_recent_dev"][mkey]["pearson_r"] for w in wlist])
                ),
                "aligned_mean_spearman_rho": float(
                    np.mean(
                        [per_window[w]["aligned_recent_dev"][mkey]["spearman_rho"] for w in wlist]
                    )
                ),
                "aligned_mean_top5_oos_bmc": float(
                    np.mean(
                        [
                            per_window[w]["aligned_recent_dev"][mkey]["top5_mean_oos_bmc"]
                            for w in wlist
                        ]
                    )
                ),
                "full_rep105_mean_pooled_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_full_replication_105"][mkey][
                                "pooled_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "full_rep105_mean_centered_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_full_replication_105"][mkey][
                                "cohort_centered_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "full_rep105_mean_vsb_over_vsw": float(
                    np.mean(
                        [
                            per_window[w]["staggered_full_replication_105"][mkey]["score_var_ratio"]
                            for w in wlist
                        ]
                    )
                ),
                "full_rep105_mean_top5_oos_bmc_pooled": float(
                    np.mean(
                        [
                            per_window[w]["staggered_full_replication_105"][mkey][
                                "top5_mean_oos_bmc_pooled"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "full_rep105_mean_top5_oos_bmc_centered": float(
                    np.mean(
                        [
                            per_window[w]["staggered_full_replication_105"][mkey][
                                "top5_mean_oos_bmc_centered"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_pooled_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "pooled_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_centered_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "cohort_centered_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_pooled_spearman_rho": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "pooled_spearman_rho"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_within_spearman_rho": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "weighted_within_spearman_rho"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_top5_oos_bmc_pooled": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "top5_mean_oos_bmc_pooled"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "structural_staggered_mean_top5_oos_bmc_centered": float(
                    np.mean(
                        [
                            per_window[w]["staggered_structural_assignment"][mkey][
                                "top5_mean_oos_bmc_centered"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "random500_mean_pooled_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_random_assignment_500"][mkey][
                                "mean_pooled_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "random500_mean_centered_pearson_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_random_assignment_500"][mkey][
                                "mean_centered_pearson_r"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "random500_mean_prob_centered_beats_pooled_r": float(
                    np.mean(
                        [
                            per_window[w]["staggered_random_assignment_500"][mkey][
                                "prob_centered_beats_pooled_pearson"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "random500_mean_top5_oos_bmc_pooled": float(
                    np.mean(
                        [
                            per_window[w]["staggered_random_assignment_500"][mkey][
                                "mean_top5_oos_bmc_pooled"
                            ]
                            for w in wlist
                        ]
                    )
                ),
                "random500_mean_top5_oos_bmc_centered": float(
                    np.mean(
                        [
                            per_window[w]["staggered_random_assignment_500"][mkey][
                                "mean_top5_oos_bmc_centered"
                            ]
                            for w in wlist
                        ]
                    )
                ),
            }

    return {
        "n_frozen_non_control_models": n_models,
        "training_protocol": "single_pre_2019_train_fit_zero_retraining",
        "per_window": per_window,
        "summary": summary,
    }


def _evaluate_high_rho_w5(
    w5_dates: np.ndarray,
    w5_targets: np.ndarray,
    w5_bench: np.ndarray,
    w5_preds_mat: np.ndarray,
    model_ids: list[str],
    dev_dates_set: set[str],
    oos_dates_set: set[str],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Real-data high-rho Proposition 2 Part 1 verification on Numerai W5 (rho in [0.20, 0.98]).

    Evaluates two real-target variants on W5 DEV (52 eras) -> W5 OOS (52 eras):
    1. ``pure_real_benchmark_blends``: 35 real pre-2019 models linearly blended with
       ``lgbm_jupiter_60`` across 8 mixing weights (280 candidates, zero synthetic noise).
    2. ``calibrated_rho_grid_with_estimation_jitter``: 35 real orthogonalized models
       recombined with ``lgbm_jupiter_60`` at exact target grid
       ``rho in {0.20, 0.40, 0.60, 0.75, 0.85, 0.90, 0.95, 0.98}`` plus era-independent
       estimation jitter (sigma = 0.08), directly testing Proposition 2 Part 1 in the
       extreme ``|rho| -> 1`` regime on real W5 targets.
    """
    unique_dates = sorted(np.unique(w5_dates).tolist())
    dev_era_idx = [i for i, d in enumerate(unique_dates) if d in dev_dates_set]
    oos_era_idx = [i for i, d in enumerate(unique_dates) if d in oos_dates_set]
    n_eras = len(unique_dates)
    n_base = len(model_ids)

    # Pre-group row indices by era
    grouped: dict[str, list[int]] = {d: [] for d in unique_dates}
    for row_i, d in enumerate(w5_dates):
        grouped[str(d)].append(row_i)
    era_rows = [np.asarray(grouped[d], dtype=np.int64) for d in unique_dates]

    # Precompute era-level Gaussianized benchmark, targets, and 35 base models
    era_b_g: list[np.ndarray] = []
    era_y_bmc: list[np.ndarray] = []
    era_y_perp: list[np.ndarray] = []
    era_y15_c: list[np.ndarray] = []
    era_y15_norm: list[float] = []
    era_p_g: list[np.ndarray] = []
    era_u_perp: list[np.ndarray] = []

    for ix in era_rows:
        y_v = w5_targets[ix].astype(np.float64)
        b_v = w5_bench[ix].astype(np.float64)
        p_blk = w5_preds_mat[ix].astype(np.float64)

        b_g = gaussianize(b_v)
        b_g = (b_g - np.mean(b_g)) / max(float(np.std(b_g)), 1e-12)
        b_dot = float(np.dot(b_g, b_g))

        y_bmc = y_v * 4.0 if (float(np.min(y_v)) >= 0.0 and float(np.max(y_v)) <= 1.0) else y_v
        y_bmc_c = y_bmc - float(np.mean(y_bmc))
        y_perp = y_bmc_c - (float(np.dot(b_g, y_bmc_c)) / b_dot) * b_g

        y_c = y_v - float(np.mean(y_v))
        y15 = np.sign(y_c) * (np.abs(y_c) ** 1.5)
        y15_c = y15 - float(np.mean(y15))
        y15_n = float(np.linalg.norm(y15_c))

        p_g_mat = np.empty_like(p_blk)
        u_perp_mat = np.empty_like(p_blk)
        for j in range(n_base):
            pg = gaussianize(p_blk[:, j])
            pg = (pg - np.mean(pg)) / max(float(np.std(pg)), 1e-12)
            p_g_mat[:, j] = pg
            up = pg - (float(np.dot(b_g, pg)) / b_dot) * b_g
            up_sd = float(np.std(up))
            u_perp_mat[:, j] = up / up_sd if up_sd > 1e-12 else up

        era_b_g.append(b_g)
        era_y_bmc.append(y_bmc_c)
        era_y_perp.append(y_perp)
        era_y15_c.append(y15_c)
        era_y15_norm.append(y15_n)
        era_p_g.append(p_g_mat)
        era_u_perp.append(u_perp_mat)

    def _score_candidate_family(
        s_generator: Any,
        n_levels: int,
        level_labels: list[float],
    ) -> dict[str, Any]:
        n_cand = n_base * n_levels
        mat_alpha = np.empty((n_eras, n_cand), dtype=np.float64)
        mat_bmc = np.empty((n_eras, n_cand), dtype=np.float64)
        mat_pcorr = np.empty((n_eras, n_cand), dtype=np.float64)
        mat_corr = np.empty((n_eras, n_cand), dtype=np.float64)
        mat_rho = np.empty((n_eras, n_cand), dtype=np.float64)

        for e_i in range(n_eras):
            b_g = era_b_g[e_i]
            b_dot = float(np.dot(b_g, b_g))
            y_bmc_c = era_y_bmc[e_i]
            y_perp = era_y_perp[e_i]
            y_perp_norm = max(float(np.linalg.norm(y_perp)), 1e-12)
            y15_c = era_y15_c[e_i]
            y15_n = era_y15_norm[e_i]
            n_row = float(len(b_g))

            s_blk = s_generator(e_i)  # (N_row, n_cand)
            # Standardize each candidate column cleanly to Gaussianized/unit-std scale
            s_c = s_blk - np.mean(s_blk, axis=0, keepdims=True)
            s_sd = np.maximum(np.std(s_c, axis=0, keepdims=True), 1e-12)
            s_std = s_c / s_sd

            # Vectorized projection orthogonal to benchmark b_g across all 280 candidates
            proj_coef = (b_g @ s_std) / b_dot  # (n_cand,)
            s_perp = s_std - np.outer(b_g, proj_coef)  # (N_row, n_cand)
            sp_dot = np.maximum(np.sum(s_perp * s_perp, axis=0), 1e-12)
            ys_perp = y_bmc_c @ s_perp  # (n_cand,)

            mat_rho[e_i] = np.clip(proj_coef, -0.9999, 0.9999)
            mat_bmc[e_i] = ys_perp / n_row
            mat_alpha[e_i] = ys_perp / sp_dot
            mat_pcorr[e_i] = (y_perp @ s_perp) / (y_perp_norm * np.sqrt(sp_dot))

            # Tail-weighted CORR (signed 1.5 power on standardized Gaussian-like blend)
            s15 = np.sign(s_std) * (np.abs(s_std) ** 1.5)
            s15_c = s15 - np.mean(s15, axis=0, keepdims=True)
            s15_n = np.maximum(np.linalg.norm(s15_c, axis=0), 1e-12)
            mat_corr[e_i] = (y15_c @ s15_c) / (y15_n * s15_n)

        dev_ix = np.asarray(dev_era_idx, dtype=np.int64)
        oos_ix = np.asarray(oos_era_idx, dtype=np.int64)

        dev_alpha = np.mean(mat_alpha[dev_ix], axis=0)
        dev_bmc = np.mean(mat_bmc[dev_ix], axis=0)
        dev_pcorr = np.mean(mat_pcorr[dev_ix], axis=0)
        dev_corr = np.mean(mat_corr[dev_ix], axis=0)
        dev_rho = np.mean(mat_rho[dev_ix], axis=0)

        oos_bmc = np.mean(mat_bmc[oos_ix], axis=0)
        oos_pcorr = np.mean(mat_pcorr[oos_ix], axis=0)
        oos_corr = np.mean(mat_corr[oos_ix], axis=0)
        oos_alpha = np.mean(mat_alpha[oos_ix], axis=0)

        dev_rankers = {
            "alpha_perp_hat": dev_alpha,
            "bmc_hat": dev_bmc,
            "partial_corr_hat": dev_pcorr,
            "raw_corr": dev_corr,
        }

        overall_rankers: dict[str, Any] = {}
        for rname, score_vec in dev_rankers.items():
            r_out: dict[str, Any] = {
                "spearman_vs_oos_bmc": _safe_spearman(score_vec, oos_bmc),
                "spearman_vs_oos_partial_corr": _safe_spearman(score_vec, oos_pcorr),
                "spearman_vs_oos_corr": _safe_spearman(score_vec, oos_corr),
                "spearman_vs_oos_alpha_perp": _safe_spearman(score_vec, oos_alpha),
            }
            for k in (5, 10):
                top_ix = np.argsort(-score_vec)[:k]
                oos_bmc_ts = np.mean(mat_bmc[oos_ix][:, top_ix], axis=1)
                sd_ts = float(np.std(oos_bmc_ts, ddof=1))
                sh_ts = (
                    (float(np.mean(oos_bmc_ts)) / sd_ts) * math.sqrt(52.0)
                    if sd_ts > 1e-12
                    else 0.0
                )
                r_out[f"top{k}"] = {
                    "mean_dev_rho": float(np.mean(dev_rho[top_ix])),
                    "mean_oos_bmc": float(np.mean(oos_bmc[top_ix])),
                    "oos_bmc_sharpe_equal_blend": sh_ts,
                    "mean_oos_partial_corr": float(np.mean(oos_pcorr[top_ix])),
                    "mean_oos_corr": float(np.mean(oos_corr[top_ix])),
                    "mean_dev_score": float(np.mean(score_vec[top_ix])),
                }
            overall_rankers[rname] = r_out

        # Stratified by DEV rho bins
        rho_bins_out: list[dict[str, Any]] = []
        for b_label, lo, hi in (
            ("low_rho_lt_0.60", -1.0, 0.60),
            ("mid_rho_0.60_0.85", 0.60, 0.85),
            ("high_rho_ge_0.85", 0.85, 1.01),
        ):
            m = (dev_rho >= lo) & (dev_rho < hi)
            if int(m.sum()) >= 5:
                rho_bins_out.append(
                    {
                        "bin": b_label,
                        "n_candidates": int(m.sum()),
                        "mean_dev_rho": float(np.mean(dev_rho[m])),
                        "mean_oos_bmc": float(np.mean(oos_bmc[m])),
                        "spearman_alpha_perp_vs_oos_bmc": _safe_spearman(dev_alpha[m], oos_bmc[m]),
                        "spearman_bmc_vs_oos_bmc": _safe_spearman(dev_bmc[m], oos_bmc[m]),
                        "spearman_partial_corr_vs_oos_bmc": _safe_spearman(
                            dev_pcorr[m], oos_bmc[m]
                        ),
                        "spearman_raw_corr_vs_oos_bmc": _safe_spearman(dev_corr[m], oos_bmc[m]),
                        "spearman_partial_corr_vs_oos_partial_corr": _safe_spearman(
                            dev_pcorr[m], oos_pcorr[m]
                        ),
                    }
                )

        # Per grid level diagnostics (35 models at each mixing / rho level)
        by_level: list[dict[str, Any]] = []
        for lv_i, lv_val in enumerate(level_labels):
            cols_lv = np.arange(lv_i * n_base, (lv_i + 1) * n_base)
            # Temporal SD of per-era scores on DEV averaged across the 35 models
            dev_sd_a = float(np.mean(np.std(mat_alpha[dev_ix][:, cols_lv], axis=0, ddof=1)))
            dev_sd_b = float(np.mean(np.std(mat_bmc[dev_ix][:, cols_lv], axis=0, ddof=1)))
            dev_sd_p = float(np.mean(np.std(mat_pcorr[dev_ix][:, cols_lv], axis=0, ddof=1)))
            by_level.append(
                {
                    "grid_param": float(lv_val),
                    "mean_dev_rho": float(np.mean(dev_rho[cols_lv])),
                    "mean_dev_alpha_perp_sd_over_eras": dev_sd_a,
                    "mean_dev_bmc_sd_over_eras": dev_sd_b,
                    "mean_dev_pcorr_sd_over_eras": dev_sd_p,
                    "spearman_alpha_perp_vs_oos_bmc": _safe_spearman(
                        dev_alpha[cols_lv], oos_bmc[cols_lv]
                    ),
                    "spearman_bmc_vs_oos_bmc": _safe_spearman(dev_bmc[cols_lv], oos_bmc[cols_lv]),
                    "spearman_partial_corr_vs_oos_bmc": _safe_spearman(
                        dev_pcorr[cols_lv], oos_bmc[cols_lv]
                    ),
                    "spearman_raw_corr_vs_oos_bmc": _safe_spearman(
                        dev_corr[cols_lv], oos_bmc[cols_lv]
                    ),
                }
            )

        return {
            "n_candidates": n_cand,
            "dev_rho_min": float(np.min(dev_rho)),
            "dev_rho_max": float(np.max(dev_rho)),
            "rankers": overall_rankers,
            "by_rho_bin": rho_bins_out,
            "by_grid_level": by_level,
        }

    # Variant 1: 100% pure real-model + lgbm_jupiter_60 linear blends (zero synthetic noise)
    mix_weights = [0.0, 0.35, 0.55, 0.70, 0.80, 0.88, 0.94, 0.97]

    def _pure_blend_gen(e_i: int) -> np.ndarray:
        b_g = era_b_g[e_i][:, None]
        p_g = era_p_g[e_i]
        return np.hstack([(wb * b_g + (1.0 - wb) * p_g) for wb in mix_weights])

    pure_res = _score_candidate_family(_pure_blend_gen, len(mix_weights), mix_weights)

    # Variant 2: Exact rho grid [0.20..0.98] + realistic finite-sample estimation jitter
    # (jitter is independent of target y and benchmark b, reflecting finite training noise
    # on the total-prediction scale so orthogonal SNR scales as sqrt(1 - rho^2))
    rho_targets = [0.20, 0.40, 0.60, 0.75, 0.85, 0.90, 0.95, 0.98]
    jitter_sd = 0.08
    rng_jit = np.random.default_rng(seed + 777)

    def _jittered_grid_gen(e_i: int) -> np.ndarray:
        b_g = era_b_g[e_i][:, None]
        u_p = era_u_perp[e_i]
        parts = []
        for rho_t in rho_targets:
            eps = jitter_sd * rng_jit.standard_normal(u_p.shape)
            parts.append(rho_t * b_g + math.sqrt(1.0 - rho_t**2) * u_p + eps)
        return np.hstack(parts)

    jittered_res = _score_candidate_family(_jittered_grid_gen, len(rho_targets), rho_targets)

    return {
        "window_id": "W5",
        "n_dev_eras": len(dev_era_idx),
        "n_oos_eras": len(oos_era_idx),
        "dev_date_range": [unique_dates[dev_era_idx[0]], unique_dates[dev_era_idx[-1]]],
        "oos_date_range": [unique_dates[oos_era_idx[0]], unique_dates[oos_era_idx[-1]]],
        "n_base_real_models": n_base,
        "pure_real_benchmark_blends": pure_res,
        "calibrated_rho_grid_with_estimation_jitter": jittered_res,
    }


def _run_autocorr_and_purged_pbo_260w(
    specs: list[ModelSpec],
    era_corr: pd.DataFrame,
    era_bmc: pd.DataFrame,
    era_bcorr: pd.DataFrame,
    va_dates: np.ndarray,
    va_targets: np.ndarray,
    bm_vals: np.ndarray,
    preds_all_f32: np.ndarray,
    spec_index: dict[str, int],
    splits_by_window: dict[str, list[Any]],
    block1_full_results: dict[str, Any],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Autocorrelation, Lo (2002), 12-week subsampling, block-length sensitivity, and
    12-era purged model-level & selector-level CSCV PBO on real 260-week Numerai W1..W5.
    """
    windows = sorted(splits_by_window.keys())
    non_ctrl_specs = [sp for sp in specs if not sp.is_control]
    non_ctrl_ids = [sp.spec_id for sp in non_ctrl_specs]
    ctrl_spec = [sp for sp in specs if sp.is_control][0]
    struct_map = _structural_cohort_map(specs)

    oos_260_dates: list[str] = []
    for wid in windows:
        oos_260_dates.extend(splits_by_window[wid][0].oos_dates)
    assert len(oos_260_dates) == 260, f"Expected 260 OOS weeks, got {len(oos_260_dates)}"

    # 1. Real 260-week x 35-model OOS BMC matrix
    oos_model_bmc_mat = era_bmc.loc[oos_260_dates, non_ctrl_ids].to_numpy(dtype=np.float64)
    pool_eq_bmc_260 = np.mean(oos_model_bmc_mat, axis=1)
    pool_eq_corr_260 = np.mean(
        era_corr.loc[oos_260_dates, non_ctrl_ids].to_numpy(dtype=np.float64), axis=1
    )

    # Individual model Lo (2002) diagnostics across 35 real models
    indiv_lo = [
        lo2002_sharpe_diagnostics(oos_model_bmc_mat[:, j], periods_per_year=52, nw_lags=12)
        for j in range(len(non_ctrl_ids))
    ]
    indiv_inflations = [d["lo2002_nw12_inflation_factor"] for d in indiv_lo]
    indiv_lag1 = [d["lag1_autocorr"] for d in indiv_lo]
    indiv_lag12 = [d["lag12_autocorr"] for d in indiv_lo]

    # 2. Build real 260-week walk-forward OOS ensemble BMC series for ALL 12 selection rules
    # at K=5 and K=10 (using strictly pre-embargo DEV summaries + DEV peer correlations)
    selector_series_260: dict[str, dict[str, list[float]]] = {
        "K=5": {r: [] for r in ALL_SELECTION_RULES},
        "K=10": {r: [] for r in ALL_SELECTION_RULES},
    }

    for wid in windows:
        w_splits = [sp for sp in splits_by_window[wid] if sp.design == "1A_staggered"]
        by_cid = {sp.cohort_id: sp for sp in w_splits}
        dev_windows = {
            "dev_early": list(by_cid["cohort_legacy_vintage"].dev_dates),
            "dev_expanding": list(by_cid["cohort_deep_expanding_s4"].dev_dates),
            "dev_recent": list(by_cid["cohort_recent_s3"].dev_dates),
        }
        oos_dates_w = list(by_cid["cohort_recent_s3"].oos_dates)
        oos_mask_w = np.isin(va_dates, oos_dates_w)
        oos_dates_s = pd.Series(va_dates[oos_mask_w])
        oos_targets_s = pd.Series(va_targets[oos_mask_w])
        oos_bench_s = pd.Series(bm_vals[oos_mask_w])

        # Build DEV peer correlation lookup on dev_recent (strictly pre-embargo)
        dev_recent_mask = np.isin(va_dates, dev_windows["dev_recent"])
        dev_recent_df = pd.DataFrame(
            {
                sid: preds_all_f32[dev_recent_mask, spec_index[sid]].astype(np.float64)
                for sid in non_ctrl_ids
            }
        )
        dev_corr_lookup = _pairwise_spearman_dict(
            dev_recent_df, pd.Series(va_dates[dev_recent_mask])
        )
        del dev_recent_df

        # Build CandidateSummary list with structural staggered cohorts + cohort controls
        summaries: list[CandidateSummary] = []
        for cname, dlist in dev_windows.items():
            mid = max(1, len(dlist) // 2)
            h1_d, h2_d = dlist[:mid], dlist[mid:]
            # Add frozen control scored in this cohort's DEV window
            ctrl_c = era_corr.loc[dlist, ctrl_spec.spec_id].to_numpy(dtype=np.float64)
            ctrl_b = era_bmc.loc[dlist, ctrl_spec.spec_id].to_numpy(dtype=np.float64)
            ctrl_bc = era_bcorr.loc[dlist, ctrl_spec.spec_id].to_numpy(dtype=np.float64)
            summaries.append(
                CandidateSummary(
                    candidate_id=f"{cname}__CONTROL",
                    cohort=cname,
                    family=ctrl_spec.family,
                    is_control=True,
                    dev_corr=float(np.nanmean(ctrl_c)),
                    dev_bmc=float(np.nanmean(ctrl_b)),
                    dev_corr_h1=float(np.nanmean(era_corr.loc[h1_d, ctrl_spec.spec_id])),
                    dev_corr_h2=float(np.nanmean(era_corr.loc[h2_d, ctrl_spec.spec_id])),
                    dev_bench_corr=float(np.nanmean(ctrl_bc)),
                )
            )

        for sp in non_ctrl_specs:
            cname = struct_map[sp.spec_id]
            dlist = dev_windows[cname]
            mid = max(1, len(dlist) // 2)
            h1_d, h2_d = dlist[:mid], dlist[mid:]
            summaries.append(
                CandidateSummary(
                    candidate_id=sp.spec_id,
                    cohort=cname,
                    family=sp.family,
                    is_control=False,
                    dev_corr=float(np.nanmean(era_corr.loc[dlist, sp.spec_id])),
                    dev_bmc=float(np.nanmean(era_bmc.loc[dlist, sp.spec_id])),
                    dev_corr_h1=float(np.nanmean(era_corr.loc[h1_d, sp.spec_id])),
                    dev_corr_h2=float(np.nanmean(era_corr.loc[h2_d, sp.spec_id])),
                    dev_bench_corr=float(np.nanmean(era_bcorr.loc[dlist, sp.spec_id])),
                )
            )

        oos_preds_w = pd.DataFrame(
            {
                sid: preds_all_f32[oos_mask_w, spec_index[sid]].astype(np.float64)
                for sid in non_ctrl_ids
            }
        )

        for k_val in (5, 10):
            k_lbl = f"K={k_val}"
            for rule in ALL_SELECTION_RULES:
                sel = select_candidates(
                    summaries,
                    rule=rule,
                    k=k_val,
                    dev_corr_matrix=dev_corr_lookup,
                    rho_max=0.85,
                    bench_corr_cap=0.92,
                )
                sel_ids = list(sel.selected_ids)
                sel_w = np.asarray(sel.weights, dtype=np.float64)
                blend_pred = rank_blend(oos_preds_w[sel_ids], oos_dates_s, weights=sel_w)
                blend_sc = per_era_scores(
                    pd.DataFrame({"blend": blend_pred}),
                    oos_targets_s,
                    oos_bench_s,
                    oos_dates_s,
                )
                ts = blend_sc["bmc"].loc[oos_dates_w, "blend"].to_numpy(dtype=np.float64)
                selector_series_260[k_lbl][rule].extend(ts.tolist())
        del oos_preds_w

    # 3. Lo (2002) & Non-overlapping 12-week subsampling for pool + all 12 selectors
    pool_lo_bmc = lo2002_sharpe_diagnostics(pool_eq_bmc_260, periods_per_year=52, nw_lags=12)
    pool_lo_corr = lo2002_sharpe_diagnostics(pool_eq_corr_260, periods_per_year=52, nw_lags=12)
    pool_nonoverlap = non_overlapping_subsampled_bmc(
        pool_eq_bmc_260, stride=12, periods_per_year=52
    )

    selector_lo: dict[str, dict[str, Any]] = {}
    selector_nonoverlap: dict[str, dict[str, Any]] = {}
    for k_lbl in ("K=5", "K=10"):
        selector_lo[k_lbl] = {}
        selector_nonoverlap[k_lbl] = {}
        for rule in ALL_SELECTION_RULES:
            arr = np.asarray(selector_series_260[k_lbl][rule], dtype=np.float64)
            selector_lo[k_lbl][rule] = lo2002_sharpe_diagnostics(
                arr, periods_per_year=52, nw_lags=12
            )
            selector_nonoverlap[k_lbl][rule] = non_overlapping_subsampled_bmc(
                arr, stride=12, periods_per_year=52
            )

    # Apply empirical median selector Lo (2002) NW-12 inflation factor to Block 1 full results
    sel_k5_inflations = [
        selector_lo["K=5"][r]["lo2002_nw12_inflation_factor"] for r in ALL_SELECTION_RULES
    ]
    med_sel_inflation = float(np.median(sel_k5_inflations))
    block1_implied_lo2002: dict[str, Any] = {}
    for design in ("1A_staggered", "1B_aligned_dev"):
        block1_implied_lo2002[design] = {}
        for rule in (
            "naive_pooled_bmc",
            "naive_pooled_corr",
            "cohort_delta_bmc",
            "cohort_pct_corr",
            "proposed_full",
            "ablation_use_bmc",
        ):
            naive_sh = float(
                np.mean(
                    [
                        block1_full_results["windows"][w]["designs"][design]["selector_results"][
                            "K=5"
                        ][rule]["ensemble_oos_bmc_sharpe"]
                        for w in windows
                    ]
                )
            )
            block1_implied_lo2002[design][rule] = {
                "block1_naive_sqrt52_sharpe_k5": naive_sh,
                "implied_lo2002_nw12_sharpe_at_median_selector_factor": (
                    naive_sh / med_sel_inflation
                ),
                "implied_lo2002_nw12_sharpe_at_pool_factor": (
                    naive_sh / float(pool_lo_bmc["lo2002_nw12_inflation_factor"])
                ),
            }

    # 4. Politis-Romano block-length sensitivity across L in {6, 12, 18, 26} weeks
    pr_sensitivity = {
        "pool_equal_weight_260w": _politis_romano_sensitivity_suite(
            pool_eq_bmc_260, block_lengths=(6, 12, 18, 26), n_boot=5000, seed=seed + 900
        ),
        "selector_k5_proposed_full_260w": _politis_romano_sensitivity_suite(
            np.asarray(selector_series_260["K=5"]["proposed_full"], dtype=np.float64),
            block_lengths=(6, 12, 18, 26),
            n_boot=5000,
            seed=seed + 950,
        ),
        "selector_k5_naive_pooled_corr_260w": _politis_romano_sensitivity_suite(
            np.asarray(selector_series_260["K=5"]["naive_pooled_corr"], dtype=np.float64),
            block_lengths=(6, 12, 18, 26),
            n_boot=5000,
            seed=seed + 980,
        ),
    }

    # Also block-length sensitivity for W5 within-minus-pooled Simpson Spearman difference
    w5_oos_dates = list(splits_by_window["W5"][0].oos_dates)
    w5_dev_map = {
        "dev_early": list(
            [s for s in splits_by_window["W5"] if s.cohort_id == "cohort_legacy_vintage"][
                0
            ].dev_dates
        ),
        "dev_expanding": list(
            [s for s in splits_by_window["W5"] if s.cohort_id == "cohort_deep_expanding_s4"][
                0
            ].dev_dates
        ),
        "dev_recent": list(
            [s for s in splits_by_window["W5"] if s.cohort_id == "cohort_recent_s3"][0].dev_dates
        ),
    }
    w5_st_dev_bmc = np.array(
        [float(era_bmc.loc[w5_dev_map[struct_map[sid]], sid].mean()) for sid in non_ctrl_ids],
        dtype=np.float64,
    )
    w5_st_cohorts = np.asarray([struct_map[sid] for sid in non_ctrl_ids])
    w5_oos_mat = era_bmc.loc[w5_oos_dates, non_ctrl_ids].to_numpy(dtype=np.float64)

    def _w5_simpson_diff(era_sub: np.ndarray) -> float:
        yb = np.nanmean(era_sub, axis=0)
        return float(
            simpson_covariance_decomposition(w5_st_dev_bmc, yb, w5_st_cohorts)[
                "within_minus_pooled_spearman"
            ]  # type: ignore[arg-type]
        )

    pr_simpson_w5: dict[str, Any] = {}
    base_se_simp: float | None = None
    for idx, bl in enumerate((6, 12, 18, 26)):
        ci = time_block_bootstrap_ci(
            w5_oos_mat,
            _w5_simpson_diff,
            mean_block_len=float(bl),
            n_boot=3000,
            seed=seed + 1000 + idx,
        )
        if base_se_simp is None:
            base_se_simp = float(ci["se"])
        pr_simpson_w5[f"L={bl}"] = {
            **ci,
            "ci_width": float(ci["ci_high"] - ci["ci_low"]),
            "se_ratio_vs_L6": float(ci["se"]) / base_se_simp if base_se_simp else 1.0,
        }
    pr_sensitivity["w5_simpson_within_minus_pooled_spearman"] = pr_simpson_w5

    # 5. Unpurged vs 12-era Purged CSCV PBO — BOTH Model-Level AND Selector-Level!
    pbo_results: dict[str, Any] = {
        "model_level_260w_x_35models": {
            "S8_unpurged": purged_cscv_pbo(
                oos_model_bmc_mat, n_splits=8, purge_eras=0, max_combinations=500, seed=seed
            ),
            "S8_purged_12eras": purged_cscv_pbo(
                oos_model_bmc_mat, n_splits=8, purge_eras=12, max_combinations=500, seed=seed
            ),
            "S10_unpurged": purged_cscv_pbo(
                oos_model_bmc_mat, n_splits=10, purge_eras=0, max_combinations=500, seed=seed
            ),
            "S10_purged_12eras": purged_cscv_pbo(
                oos_model_bmc_mat, n_splits=10, purge_eras=12, max_combinations=500, seed=seed
            ),
        },
        "selector_level_260w_x_12rules": {},
    }
    for k_lbl in ("K=5", "K=10"):
        sel_mat = np.column_stack(
            [
                np.asarray(selector_series_260[k_lbl][r], dtype=np.float64)
                for r in ALL_SELECTION_RULES
            ]
        )
        pbo_results["selector_level_260w_x_12rules"][k_lbl] = {
            "rules_order": list(ALL_SELECTION_RULES),
            "S8_unpurged": purged_cscv_pbo(
                sel_mat, n_splits=8, purge_eras=0, max_combinations=500, seed=seed
            ),
            "S8_purged_12eras": purged_cscv_pbo(
                sel_mat, n_splits=8, purge_eras=12, max_combinations=500, seed=seed
            ),
            "S10_unpurged": purged_cscv_pbo(
                sel_mat, n_splits=10, purge_eras=0, max_combinations=500, seed=seed
            ),
            "S10_purged_12eras": purged_cscv_pbo(
                sel_mat, n_splits=10, purge_eras=12, max_combinations=500, seed=seed
            ),
        }

    return {
        "n_oos_weeks": len(oos_260_dates),
        "oos_date_range": [oos_260_dates[0], oos_260_dates[-1]],
        "pool_equal_weight_bmc_lo2002": pool_lo_bmc,
        "pool_equal_weight_corr_lo2002": pool_lo_corr,
        "individual_35_models_lo2002_summary": {
            "median_nw12_inflation_factor": float(np.median(indiv_inflations)),
            "iqr_nw12_inflation_factor": [
                float(np.percentile(indiv_inflations, 25)),
                float(np.percentile(indiv_inflations, 75)),
            ],
            "min_nw12_inflation_factor": float(np.min(indiv_inflations)),
            "max_nw12_inflation_factor": float(np.max(indiv_inflations)),
            "median_lag1_autocorr": float(np.median(indiv_lag1)),
            "iqr_lag1_autocorr": [
                float(np.percentile(indiv_lag1, 25)),
                float(np.percentile(indiv_lag1, 75)),
            ],
            "median_lag12_autocorr": float(np.median(indiv_lag12)),
        },
        "selector_lo2002_by_k": selector_lo,
        "median_selector_k5_nw12_inflation_factor": med_sel_inflation,
        "block1_full_results_implied_lo2002_adjustment_k5": block1_implied_lo2002,
        "non_overlapping_12w_subsampling": {
            "pool_equal_weight": pool_nonoverlap,
            "selectors": selector_nonoverlap,
        },
        "politis_romano_block_length_sensitivity": pr_sensitivity,
        "cscv_pbo_unpurged_vs_purged12": pbo_results,
    }


def run_numerai_v6_diagnostics(
    data_dir: Path,
    block1_full_results: dict[str, Any],
    *,
    era_stride: int = 8,
    n_jobs: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Stream public Numerai v6.0 parquets to run all real-data v3 diagnostics."""
    t0 = time.perf_counter()
    pa.set_cpu_count(min(2, max(1, n_jobs)))
    pa.set_io_thread_count(min(2, max(1, n_jobs)))

    # 1. Inspect validation_benchmark_models.parquet schema and lightweight metadata (~60 MB RAM)
    bm_pf = pq.ParquetFile(data_dir / "validation_benchmark_models.parquet")
    bm_cols = list(bm_pf.schema_arrow.names)
    total_bm_rows = int(bm_pf.metadata.num_rows)

    features_meta = json.loads((data_dir / "features.json").read_text())
    fsets_raw = features_meta["feature_sets"]
    feature_sets: dict[str, list[str]] = {
        "small": list(fsets_raw["small"]),
        "medium": list(fsets_raw["medium"]),
        "all": list(fsets_raw["all"]),
    }

    tr_dates_col = pd.read_parquet(data_dir / "train.parquet", columns=["date"])["date"].astype(str)
    va_meta = pd.read_parquet(data_dir / "validation.parquet", columns=["date", "target"])
    bm_meta = pd.read_parquet(
        data_dir / "validation_benchmark_models.parquet", columns=["date", "lgbm_jupiter_60"]
    )
    va_dates_all = va_meta["date"].astype(str).to_numpy()
    bm_dates_all = bm_meta["date"].astype(str).to_numpy()
    if len(va_dates_all) != len(bm_dates_all) or not bool((va_dates_all == bm_dates_all).all()):
        raise ValueError("Row/date alignment mismatch between validation and benchmark parquets.")

    va_target_all = va_meta["target"].to_numpy(dtype=np.float32)
    bm_vals_all = bm_meta["lgbm_jupiter_60"].to_numpy(dtype=np.float32)
    total_bm_eras = int(len(np.unique(bm_dates_all)))

    train_unique_dates = sorted(tr_dates_col.unique().tolist())
    val_unique_dates = sorted(np.unique(va_dates_all).tolist())
    all_dates = sorted(set(train_unique_dates) | set(val_unique_dates))

    va_valid_mask = np.isfinite(va_target_all) & np.isfinite(bm_vals_all)
    va_dates_v = va_dates_all[va_valid_mask]
    va_targets_v = va_target_all[va_valid_mask]
    bm_vals_v = bm_vals_all[va_valid_mask]
    benchmark_valid_dates = sorted(np.unique(va_dates_v).tolist())
    del tr_dates_col, va_meta, bm_meta
    pa.default_memory_pool().release_unused()
    gc.collect()

    splits_by_window = build_walkforward_splits(
        all_dates=all_dates,
        benchmark_dates=benchmark_valid_dates,
        embargo=EMBARGO_ERAS,
        oos_len=52,
        n_windows=5,
    )

    print("[block1_diag] computing lgbm_jupiter_60 benchmark regime-shift analysis...", flush=True)
    bench_regime = _benchmark_regime_shift_analysis(
        va_dates_v,
        va_targets_v,
        bm_vals_v,
        bm_cols,
        total_bm_rows,
        total_bm_eras,
        splits_by_window,
    )

    # 2. Fit the exact 36 pre-registered Block 1 open models ONCE on pre-2019 train.parquet
    # (zero post-2018 training data!) and stream-predict all 394 valid validation eras into
    # a single compact float32 array (~360 MB RAM).
    specs = build_candidate_grid(mode="full")
    spec_index = {sp.spec_id: i for i, sp in enumerate(specs)}
    specs_by_fset: dict[str, list[ModelSpec]] = {}
    for sp in specs:
        specs_by_fset.setdefault(sp.feature_set, []).append(sp)

    train_dates_eff = set(train_unique_dates[::era_stride])
    preds_all_f32 = np.empty((len(va_dates_v), len(specs)), dtype=np.float32)

    t_fit0 = time.perf_counter()
    for fset, group_specs in specs_by_fset.items():
        t_fs = time.perf_counter()
        fcols = feature_sets[fset]
        tcols = sorted({"target"} | {sp.target_col for sp in group_specs})
        tr_df = _stream_read_dates(
            data_dir / "train.parquet", train_dates_eff, ["date", *tcols, *fcols]
        )
        x_tr, enc, num_cols, cat_cols = _fit_encoder_and_matrix(tr_df, fcols)
        y_cache = {tc: tr_df[tc].to_numpy(dtype=np.float32, copy=True) for tc in tcols}
        n_tr_rows = len(tr_df)
        del tr_df
        pa.default_memory_pool().release_unused()
        gc.collect()

        fitted_models: list[tuple[ModelSpec, Any]] = []
        for sp in group_specs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                mdl = fit_model(sp, x_tr, y_cache[sp.target_col], n_jobs=n_jobs)
            fitted_models.append((sp, mdl))
        del x_tr, y_cache
        gc.collect()

        valid_preds = _stream_predict_all_valid(
            data_dir=data_dir,
            bm_dates=bm_dates_all,
            bm_vals=bm_vals_all,
            fcols=fcols,
            num_cols=num_cols,
            cat_cols=cat_cols,
            enc=enc,
            fitted_models=fitted_models,
        )
        for sp, _ in fitted_models:
            preds_all_f32[:, spec_index[sp.spec_id]] = valid_preds[sp.spec_id].astype(np.float32)
        del valid_preds, fitted_models, enc
        gc.collect()
        print(
            f"[block1_diag] feature_set={fset:6s}: fit & predicted {len(group_specs):2d} models "
            f"({n_tr_rows:,} train rows) in {time.perf_counter() - t_fs:.1f}s",
            flush=True,
        )

    t_fit_elapsed = round(time.perf_counter() - t_fit0, 2)
    print(
        f"[block1_diag] computing 394-era scores for all {len(specs)} frozen models...",
        flush=True,
    )
    preds_df = pd.DataFrame(
        {sp.spec_id: preds_all_f32[:, spec_index[sp.spec_id]] for sp in specs}
    )
    scores_all = per_era_scores(
        preds_df, pd.Series(va_targets_v), pd.Series(bm_vals_v), pd.Series(va_dates_v)
    )
    del preds_df
    gc.collect()
    era_corr = scores_all["corr"]
    era_bmc = scores_all["bmc"]
    era_bcorr = scores_all["bench_corr"]

    # 3. TRUE Fixed-Model DEV-Window Counterfactual across W1..W5 (zero retraining)
    print("[block1_diag] running Fixed-Model DEV-Window Counterfactual (W1..W5)...", flush=True)
    counterfactual = _run_fixed_model_counterfactual(
        specs, era_corr, era_bmc, splits_by_window, n_random_partitions=500, seed=seed
    )

    # 4. Real-Data High-Rho Proposition 2 Part 1 test on W5
    print("[block1_diag] running Real-Data High-Rho Proposition 2 test on W5...", flush=True)
    w5_rec_split = [s for s in splits_by_window["W5"] if s.cohort_id == "cohort_recent_s3"][0]
    w5_dev_set = set(w5_rec_split.dev_dates)
    w5_oos_set = set(w5_rec_split.oos_dates)
    w5_mask = np.isin(va_dates_v, list(w5_dev_set | w5_oos_set))
    non_ctrl_ids = [sp.spec_id for sp in specs if not sp.is_control]
    non_ctrl_col_ix = [spec_index[sid] for sid in non_ctrl_ids]
    high_rho_w5 = _evaluate_high_rho_w5(
        va_dates_v[w5_mask],
        va_targets_v[w5_mask],
        bm_vals_v[w5_mask],
        preds_all_f32[w5_mask][:, non_ctrl_col_ix],
        non_ctrl_ids,
        w5_dev_set,
        w5_oos_set,
        seed=seed,
    )

    # 5. Autocorrelation, Lo (2002), 12-week subsampling, Politis-Romano sensitivity, Purged PBO
    print(
        "[block1_diag] running 260-week autocorrelation, Lo (2002), block-length, & Purged PBO...",
        flush=True,
    )
    autocorr_pbo = _run_autocorr_and_purged_pbo_260w(
        specs,
        era_corr,
        era_bmc,
        era_bcorr,
        va_dates_v,
        va_targets_v,
        bm_vals_v,
        preds_all_f32,
        spec_index,
        splits_by_window,
        block1_full_results,
        seed=seed,
    )

    del preds_all_f32
    gc.collect()

    return {
        "fit_and_score_elapsed_seconds": t_fit_elapsed,
        "total_numerai_diag_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "train_era_stride": era_stride,
        "n_frozen_models_total": len(specs),
        "n_frozen_models_non_control": len(non_ctrl_ids),
        "benchmark_schema_and_regime_shift": bench_regime,
        "fixed_model_counterfactual": counterfactual,
        "real_data_high_rho_prop2_w5": high_rho_w5,
        "autocorrelation_and_purged_pbo_260w": autocorr_pbo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Block 1 v3 deep diagnostics (Design 1B, exact Simpson CIs, "
        "Fixed-Model Counterfactual, High-Rho Prop 2, Lo 2002, Purged PBO)."
    )
    parser.add_argument(
        "--block1-results",
        type=Path,
        default=Path("results/block1/full/block1_full_results.json"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/numerai"),
        help="Path to public Numerai v6.0 parquet directory (never persisted to output JSON).",
    )
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/block1/full/block1_v3_diagnostics.json"),
    )
    parser.add_argument("--era-stride", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    t0 = time.perf_counter()
    block1_full = json.loads(args.block1_results.read_text())

    design_1b = extract_design_1b_and_universe_shift(block1_full)
    per_window_simpson = extract_exact_per_window_simpson(block1_full)
    numerai_diag = run_numerai_v6_diagnostics(
        args.data_dir,
        block1_full,
        era_stride=args.era_stride,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )

    payload = _sanitize_json(
        {
            "provenance": {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "protocol_sha256": _file_sha256(args.protocol),
                "dataset": "numerai-public-v6.0",
                "block1_results_sha256": _file_sha256(args.block1_results),
                "era_stride": args.era_stride,
                "seed": args.seed,
                "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
            "design_1b_and_universe_shift": design_1b,
            "per_window_simpson_exact": per_window_simpson,
            **numerai_diag,
        }
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(
        f"[block1_diag] wrote {args.out} in {payload['provenance']['total_elapsed_seconds']}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
