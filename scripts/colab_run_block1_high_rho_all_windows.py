#!/usr/bin/env python3
"""1-Click Public Colab / CLI Runner: Block 1 All-Window (W1-W5, 260 Weeks)
High-Rho Proposition 2 Verification & Fixed-Model Counterfactual Bootstrap CIs.

Designed to run either:
1. Directly on a Google Colab High-RAM VM (e.g. ``colab run --high-mem
   scripts/colab_run_block1_high_rho_all_windows.py`` or inside a Colab notebook),
   automatically downloading public Numerai v6.0 parquets via anonymous ``numerapi``
   (zero credentials required).
2. Locally against an existing public Numerai v6.0 parquet directory via
   ``--data-dir /path/to/numerai_v6``.

Strictly public & IP-clean: records only ``"dataset": "numerai-public-v6.0"`` and
never persists local paths, hostnames, or credentials.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import subprocess
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_SEED = 20261205
REPO_GIT_URL = "https://github.com/KonstantinRogozhkin/alpha-selection-paradox.git"


def _ensure_dependencies() -> None:
    """Install required open-source packages when running on a fresh Colab VM."""
    required = {
        "numerapi": "numerapi",
        "lightgbm": "lightgbm",
        "catboost": "catboost",
        "sklearn": "scikit-learn",
        "pyarrow": "pyarrow",
        "scipy": "scipy",
        "pandas": "pandas",
        "numpy": "numpy",
    }
    missing = []
    for mod, pkg in required.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[colab_block1] installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    try:
        importlib.import_module("alpha_selection")
    except ImportError:
        local_src = (
            Path(__file__).resolve().parents[1] / "src"
            if "__file__" in globals()
            else Path.cwd() / "src"
        )
        if (local_src / "alpha_selection").is_dir():
            sys.path.insert(0, str(local_src))
        else:
            clone_dir = Path("/tmp/alpha-selection-paradox")
            if not clone_dir.exists():
                print(f"[colab_block1] cloning public repo {REPO_GIT_URL} ...", flush=True)
                subprocess.check_call(
                    ["git", "clone", "--depth", "1", REPO_GIT_URL, str(clone_dir)]
                )
            sys.path.insert(0, str(clone_dir / "src"))


def _download_public_numerai_v6(data_dir: Path) -> Path:
    """Download public Numerai v6.0 parquets via anonymous NumerAPI (zero credentials)."""
    from numerapi import NumerAPI

    data_dir.mkdir(parents=True, exist_ok=True)
    needed = (
        "features.json",
        "train.parquet",
        "validation.parquet",
        "validation_benchmark_models.parquet",
    )
    if all((data_dir / f).exists() for f in needed):
        print(f"[colab_block1] using cached parquets in {data_dir}", flush=True)
        return data_dir

    napi = NumerAPI()
    datasets = napi.list_datasets()
    # Prefer v6.0 (exact dataset used in Block 1); fall back to highest v5/v6 prefix with benchmarks
    prefix = None
    for cand in ("v6.0", "v5.2", "v5.1", "v5.0"):
        if f"{cand}/validation_benchmark_models.parquet" in datasets:
            prefix = cand
            break
    if prefix is None:
        bm_matches = sorted(
            d for d in datasets if d.endswith("/validation_benchmark_models.parquet")
        )
        if not bm_matches:
            raise RuntimeError("Could not locate public Numerai benchmark parquet in API listing.")
        prefix = bm_matches[-1].split("/")[0]

    print(f"[colab_block1] downloading public Numerai {prefix} files to {data_dir} ...", flush=True)
    for fname in needed:
        dest = data_dir / fname
        if dest.exists():
            continue
        remote = f"{prefix}/{fname}"
        t0 = time.perf_counter()
        print(f"  downloading {remote} ...", flush=True)
        napi.download_dataset(remote, str(dest))
        print(f"  done {fname} in {time.perf_counter() - t0:.1f}s", flush=True)
    return data_dir


def _sanitize_json(obj: Any) -> Any:
    import numpy as np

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


def _structural_cohort_map(specs: list[Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for sp in specs:
        if sp.is_control:
            continue
        if sp.feature_set == "small":
            mapping[sp.spec_id] = "dev_early"
        elif (
            sp.feature_set == "all"
            or sp.family == "mlp"
            or "d7_" in sp.spec_id
            or "raw" in sp.spec_id
        ):
            mapping[sp.spec_id] = "dev_recent"
        else:
            mapping[sp.spec_id] = "dev_expanding"
    return mapping


def _safe_spearman(x: Any, y: Any) -> float:
    import numpy as np
    from scipy import stats

    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[m], yv[m]
    if len(xv) < 3 or len(np.unique(xv)) < 2 or len(np.unique(yv)) < 2:
        return float("nan")
    return float(stats.spearmanr(xv, yv).statistic)


def _evaluate_high_rho_all_windows(
    va_dates: Any,
    va_targets: Any,
    bm_vals: Any,
    preds_non_ctrl: Any,
    model_ids: list[str],
    splits_by_window: dict[str, list[Any]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run real-data high-rho Proposition 2 tests across ALL 5 walk-forward windows (W1..W5)."""
    import numpy as np

    from alpha_selection.metrics import gaussianize
    from alpha_selection.statistics import ledoit_wolf_sharpe_test, lo_autocorr_adjusted_sharpe

    windows = sorted(splits_by_window.keys())
    n_base = len(model_ids)
    mix_weights = [0.0, 0.35, 0.55, 0.70, 0.80, 0.88, 0.94, 0.97]
    rho_targets = [0.20, 0.40, 0.60, 0.75, 0.85, 0.90, 0.95, 0.98]
    jitter_sd = 0.08
    ranker_names = ("alpha_perp_hat", "bmc_hat", "partial_corr_hat", "raw_corr")
    family_names = (
        "pure_real_benchmark_blends",
        "calibrated_rho_grid_with_estimation_jitter",
        "unified_fwl_unit_alpha_grid",
    )

    # Collect all distinct eras needed across W1..W5 DEV + OOS
    needed_dates_set: set[str] = set()
    win_splits: dict[str, tuple[set[str], set[str], list[str]]] = {}
    for wid in windows:
        rec_sp = [s for s in splits_by_window[wid] if s.cohort_id == "cohort_recent_s3"][0]
        d_set = set(rec_sp.dev_dates)
        o_set = set(rec_sp.oos_dates)
        needed_dates_set |= d_set | o_set
        win_splits[wid] = (d_set, o_set, list(rec_sp.oos_dates))

    unique_dates = sorted(needed_dates_set)
    date_to_eidx = {d: i for i, d in enumerate(unique_dates)}

    print(
        f"[colab_block1] precomputing Gaussianized era projections across {len(unique_dates)} eras "
        f"({len(windows)} windows) ...",
        flush=True,
    )
    mask_needed = np.isin(va_dates, unique_dates)
    sub_dates = va_dates[mask_needed]
    sub_targets = va_targets[mask_needed]
    sub_bench = bm_vals[mask_needed]
    sub_preds = preds_non_ctrl[mask_needed]

    grouped: dict[str, list[int]] = {d: [] for d in unique_dates}
    for row_i, d in enumerate(sub_dates):
        grouped[str(d)].append(row_i)

    era_b_g: list[Any] = []
    era_y_bmc: list[Any] = []
    era_y_perp: list[Any] = []
    era_y15_c: list[Any] = []
    era_y15_norm: list[float] = []
    era_p_g: list[Any] = []
    era_u_perp: list[Any] = []

    for d in unique_dates:
        ix = np.asarray(grouped[d], dtype=np.int64)
        y_v = sub_targets[ix].astype(np.float64)
        b_v = sub_bench[ix].astype(np.float64)
        p_blk = sub_preds[ix].astype(np.float64)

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

    del sub_dates, sub_targets, sub_bench, sub_preds
    gc.collect()

    n_eras = len(unique_dates)
    rng_jit = np.random.default_rng(seed + 777)

    def _compute_era_matrices(family: str) -> dict[str, Any]:
        levels = mix_weights if family == "pure_real_benchmark_blends" else rho_targets
        n_levels = len(levels)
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

            if family == "pure_real_benchmark_blends":
                p_g = era_p_g[e_i]
                s_blk = np.hstack([(wb * b_g[:, None] + (1.0 - wb) * p_g) for wb in levels])
            elif family == "calibrated_rho_grid_with_estimation_jitter":
                u_p = era_u_perp[e_i]
                parts = []
                for rho_t in levels:
                    eps = jitter_sd * rng_jit.standard_normal(u_p.shape)
                    parts.append(rho_t * b_g[:, None] + math.sqrt(1.0 - rho_t**2) * u_p + eps)
                s_blk = np.hstack(parts)
            else:  # unified_fwl_unit_alpha_grid (zero additive noise; exact FWL invariance check)
                u_p = era_u_perp[e_i]
                s_blk = np.hstack(
                    [rho_t * b_g[:, None] + math.sqrt(1.0 - rho_t**2) * u_p for rho_t in levels]
                )

            s_c = s_blk - np.mean(s_blk, axis=0, keepdims=True)
            s_sd = np.maximum(np.std(s_c, axis=0, keepdims=True), 1e-12)
            s_std = s_c / s_sd

            proj_coef = (b_g @ s_std) / b_dot
            s_perp = s_std - np.outer(b_g, proj_coef)
            sp_dot = np.maximum(np.sum(s_perp * s_perp, axis=0), 1e-12)
            ys_perp = y_bmc_c @ s_perp

            mat_rho[e_i] = np.clip(proj_coef, -0.9999, 0.9999)
            mat_bmc[e_i] = ys_perp / n_row
            mat_alpha[e_i] = ys_perp / sp_dot
            mat_pcorr[e_i] = (y_perp @ s_perp) / (y_perp_norm * np.sqrt(sp_dot))

            s15 = np.sign(s_std) * (np.abs(s_std) ** 1.5)
            s15_c = s15 - np.mean(s15, axis=0, keepdims=True)
            s15_n = np.maximum(np.linalg.norm(s15_c, axis=0), 1e-12)
            mat_corr[e_i] = (y15_c @ s15_c) / (y15_n * s15_n)

        return {
            "levels": levels,
            "n_cand": n_cand,
            "alpha": mat_alpha,
            "bmc": mat_bmc,
            "pcorr": mat_pcorr,
            "corr": mat_corr,
            "rho": mat_rho,
        }

    families_out: dict[str, Any] = {}
    for fam in family_names:
        t_f = time.perf_counter()
        print(f"[colab_block1] evaluating family={fam} across W1..W5 ...", flush=True)
        mats = _compute_era_matrices(fam)
        per_window_out: dict[str, Any] = {}
        stitched_series: dict[str, dict[str, list[float]]] = {
            f"top{k}": {rn: [] for rn in ranker_names} for k in (5, 10)
        }
        stitched_rho: dict[str, dict[str, list[float]]] = {
            f"top{k}": {rn: [] for rn in ranker_names} for k in (5, 10)
        }
        stitched_spearman: dict[str, list[float]] = {rn: [] for rn in ranker_names}

        for wid in windows:
            d_set, o_set, o_ordered = win_splits[wid]
            dev_ix = np.asarray([date_to_eidx[d] for d in sorted(d_set)], dtype=np.int64)
            oos_ix = np.asarray([date_to_eidx[d] for d in o_ordered], dtype=np.int64)

            dev_alpha = np.mean(mats["alpha"][dev_ix], axis=0)
            dev_bmc = np.mean(mats["bmc"][dev_ix], axis=0)
            dev_pcorr = np.mean(mats["pcorr"][dev_ix], axis=0)
            dev_corr = np.mean(mats["corr"][dev_ix], axis=0)
            dev_rho = np.mean(mats["rho"][dev_ix], axis=0)

            oos_bmc = np.mean(mats["bmc"][oos_ix], axis=0)
            oos_pcorr = np.mean(mats["pcorr"][oos_ix], axis=0)

            ranker_vecs = {
                "alpha_perp_hat": dev_alpha,
                "bmc_hat": dev_bmc,
                "partial_corr_hat": dev_pcorr,
                "raw_corr": dev_corr,
            }
            w_rankers: dict[str, Any] = {}
            for rname, svec in ranker_vecs.items():
                sp_bmc = _safe_spearman(svec, oos_bmc)
                stitched_spearman[rname].append(sp_bmc)
                r_rec: dict[str, Any] = {
                    "spearman_vs_oos_bmc": sp_bmc,
                    "spearman_vs_oos_partial_corr": _safe_spearman(svec, oos_pcorr),
                }
                for k in (5, 10):
                    top_ix = np.argsort(-svec)[:k]
                    ts = np.mean(mats["bmc"][oos_ix][:, top_ix], axis=1)
                    lo_d = lo_autocorr_adjusted_sharpe(ts, periods_per_year=52, lags=12)
                    stitched_series[f"top{k}"][rname].extend(ts.tolist())
                    stitched_rho[f"top{k}"][rname].append(float(np.mean(dev_rho[top_ix])))
                    r_rec[f"top{k}"] = {
                        "mean_dev_rho": float(np.mean(dev_rho[top_ix])),
                        "mean_oos_bmc": float(np.mean(ts)),
                        "naive_sharpe": float(lo_d["iid_sharpe"]),
                        "lo_nw12_sharpe": float(lo_d["lo_sharpe"]),
                    }
                w_rankers[rname] = r_rec

            per_window_out[wid] = {
                "n_dev_eras": int(len(dev_ix)),
                "n_oos_eras": int(len(oos_ix)),
                "dev_rho_range": [float(np.min(dev_rho)), float(np.max(dev_rho))],
                "rankers": w_rankers,
            }

        # Aggregate full 260-week concatenated W1..W5 walk-forward metrics + Lo-2002 + LW HAC
        agg_260w: dict[str, Any] = {}
        for k_lbl in ("top5", "top10"):
            k_res: dict[str, Any] = {}
            ts_map = {
                rn: np.asarray(stitched_series[k_lbl][rn], dtype=np.float64)
                for rn in ranker_names
            }
            for rn in ranker_names:
                ts_all = ts_map[rn]
                lo_all = lo_autocorr_adjusted_sharpe(ts_all, periods_per_year=52, lags=12)
                k_res[rn] = {
                    "n_oos_weeks": int(len(ts_all)),
                    "mean_dev_rho_across_windows": float(np.mean(stitched_rho[k_lbl][rn])),
                    "mean_oos_bmc": float(np.mean(ts_all)),
                    "naive_sharpe_260w": float(lo_all["iid_sharpe"]),
                    "lo_nw12_sharpe_260w": float(lo_all["lo_sharpe"]),
                    "lrv_variance_ratio_nw12": float(lo_all["lrv_variance_ratio"]),
                    "lag1_autocorr": float(lo_all["rho_1"]),
                    "mean_spearman_vs_oos_bmc": float(np.nanmean(stitched_spearman[rn])),
                }
            k_res["_lw_hac_nw12_tests"] = {
                "partial_corr_vs_alpha_perp": ledoit_wolf_sharpe_test(
                    ts_map["partial_corr_hat"],
                    ts_map["alpha_perp_hat"],
                    periods_per_year=52,
                    lags=12,
                ),
                "partial_corr_vs_raw_corr": ledoit_wolf_sharpe_test(
                    ts_map["partial_corr_hat"],
                    ts_map["raw_corr"],
                    periods_per_year=52,
                    lags=12,
                ),
                "partial_corr_vs_bmc": ledoit_wolf_sharpe_test(
                    ts_map["partial_corr_hat"],
                    ts_map["bmc_hat"],
                    periods_per_year=52,
                    lags=12,
                ),
                "bmc_vs_alpha_perp": ledoit_wolf_sharpe_test(
                    ts_map["bmc_hat"],
                    ts_map["alpha_perp_hat"],
                    periods_per_year=52,
                    lags=12,
                ),
            }
            agg_260w[k_lbl] = k_res

        families_out[fam] = {
            "n_candidates_per_window": int(mats["n_cand"]),
            "grid_levels": mats["levels"],
            "elapsed_seconds": round(time.perf_counter() - t_f, 2),
            "per_window": per_window_out,
            "stitched_260w_W1_W5": agg_260w,
        }
        del mats
        gc.collect()

    return {
        "windows": windows,
        "n_oos_weeks_total": 52 * len(windows),
        "n_base_real_models": n_base,
        "families": families_out,
    }


def _evaluate_fixed_model_counterfactual_cis(
    specs: list[Any],
    era_bmc: Any,
    splits_by_window: dict[str, list[Any]],
    *,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute 260-week block-bootstrap 95% CIs & LW-12 tests for Fixed-Model Counterfactual."""
    import numpy as np

    from alpha_selection.statistics import (
        ledoit_wolf_sharpe_test,
        lo_autocorr_adjusted_sharpe,
        time_block_bootstrap_ci,
    )

    non_ctrl_ids = [sp.spec_id for sp in specs if not sp.is_control]
    struct_map = _structural_cohort_map(specs)
    struct_cohorts = np.asarray([struct_map[sid] for sid in non_ctrl_ids])
    windows = sorted(splits_by_window.keys())

    out: dict[str, Any] = {}
    spans = (("W1_to_W5_260w", windows), ("W2_to_W5_distinct_dev_208w", windows[1:]))
    for span_name, wlist in spans:
        span_out: dict[str, Any] = {}
        for k in (5, 10):
            ts_aligned: list[float] = []
            ts_pooled: list[float] = []
            ts_centered: list[float] = []
            for wid in wlist:
                w_splits = [sp for sp in splits_by_window[wid] if sp.design == "1A_staggered"]
                by_cid = {sp.cohort_id: sp for sp in w_splits}
                dev_windows = {
                    "dev_early": list(by_cid["cohort_legacy_vintage"].dev_dates),
                    "dev_expanding": list(by_cid["cohort_deep_expanding_s4"].dev_dates),
                    "dev_recent": list(by_cid["cohort_recent_s3"].dev_dates),
                }
                oos_dates = list(by_cid["cohort_recent_s3"].oos_dates)
                oos_mat = era_bmc.loc[oos_dates, non_ctrl_ids].to_numpy(dtype=np.float64)

                dev_recent_vec = (
                    era_bmc.loc[dev_windows["dev_recent"], non_ctrl_ids]
                    .mean(axis=0)
                    .to_numpy(dtype=np.float64)
                )
                st_vec = np.array(
                    [
                        float(era_bmc.loc[dev_windows[struct_map[sid]], sid].mean())
                        for sid in non_ctrl_ids
                    ],
                    dtype=np.float64,
                )
                st_cent = np.empty_like(st_vec)
                for cn in ("dev_early", "dev_expanding", "dev_recent"):
                    mc = struct_cohorts == cn
                    st_cent[mc] = st_vec[mc] - float(np.mean(st_vec[mc]))

                ix_aligned = np.argsort(-dev_recent_vec)[:k]
                ix_pooled = np.argsort(-st_vec)[:k]
                ix_centered = np.argsort(-st_cent)[:k]

                ts_aligned.extend(np.mean(oos_mat[:, ix_aligned], axis=1).tolist())
                ts_pooled.extend(np.mean(oos_mat[:, ix_pooled], axis=1).tolist())
                ts_centered.extend(np.mean(oos_mat[:, ix_centered], axis=1).tolist())

            a_arr = np.asarray(ts_aligned, dtype=np.float64)
            p_arr = np.asarray(ts_pooled, dtype=np.float64)
            c_arr = np.asarray(ts_centered, dtype=np.float64)

            ci_align_minus_pool = time_block_bootstrap_ci(
                a_arr - p_arr,
                lambda x: float(np.mean(x)),
                mean_block_len=12.0,
                n_boot=n_boot,
                seed=seed + k,
            )
            ci_cent_minus_pool = time_block_bootstrap_ci(
                c_arr - p_arr,
                lambda x: float(np.mean(x)),
                mean_block_len=12.0,
                n_boot=n_boot,
                seed=seed + 100 + k,
            )
            span_out[f"top{k}"] = {
                "n_weeks": int(len(a_arr)),
                "aligned_mean_oos_bmc": float(np.mean(a_arr)),
                "staggered_pooled_mean_oos_bmc": float(np.mean(p_arr)),
                "staggered_centered_mean_oos_bmc": float(np.mean(c_arr)),
                "aligned_lo_nw12": lo_autocorr_adjusted_sharpe(a_arr, periods_per_year=52, lags=12),
                "staggered_pooled_lo_nw12": lo_autocorr_adjusted_sharpe(
                    p_arr, periods_per_year=52, lags=12
                ),
                "staggered_centered_lo_nw12": lo_autocorr_adjusted_sharpe(
                    c_arr, periods_per_year=52, lags=12
                ),
                "bootstrap_12w_aligned_minus_pooled_bmc": ci_align_minus_pool,
                "bootstrap_12w_centered_minus_pooled_bmc": ci_cent_minus_pool,
                "lw_nw12_aligned_vs_pooled": ledoit_wolf_sharpe_test(
                    a_arr, p_arr, periods_per_year=52, lags=12
                ),
                "lw_nw12_centered_vs_pooled": ledoit_wolf_sharpe_test(
                    c_arr, p_arr, periods_per_year=52, lags=12
                ),
            }
        out[span_name] = span_out
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Block 1 W1-W5 (260w) High-Rho Prop 2 & Fixed-Model Counterfactual CIs."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/numerai_public_v6"))
    parser.add_argument(
        "--out", type=Path, default=Path("/tmp/block1_v4_all_windows_high_rho.json")
    )
    parser.add_argument("--era-stride", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--emit-json-stdout",
        action="store_true",
        help="Print sanitized JSON between markers to stdout (for ephemeral colab run).",
    )
    args, _unknown = parser.parse_known_args()

    t0 = time.perf_counter()
    _ensure_dependencies()

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from sklearn.exceptions import ConvergenceWarning

    from alpha_selection.block1_numerai import (
        EMBARGO_ERAS,
        _fit_encoder_and_matrix,
        _stream_predict_all_valid,
        _stream_read_dates,
        build_walkforward_splits,
    )
    from alpha_selection.metrics import per_era_scores
    from alpha_selection.models import ModelSpec, build_candidate_grid, fit_model

    data_dir = _download_public_numerai_v6(args.data_dir)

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

    specs = build_candidate_grid(mode="full")
    spec_index = {sp.spec_id: i for i, sp in enumerate(specs)}
    specs_by_fset: dict[str, list[ModelSpec]] = {}
    for sp in specs:
        specs_by_fset.setdefault(sp.feature_set, []).append(sp)

    train_dates_eff = set(train_unique_dates[:: args.era_stride])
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
        for m_i, sp in enumerate(group_specs, 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                mdl = fit_model(sp, x_tr, y_cache[sp.target_col], n_jobs=args.n_jobs)
            fitted_models.append((sp, mdl))
            if m_i % 3 == 0 or m_i == len(group_specs):
                print(
                    f"[colab_block1]   fitted {m_i}/{len(group_specs)} ({fset}) "
                    f"[{sp.spec_id}] ({time.perf_counter() - t_fs:.1f}s)",
                    flush=True,
                )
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
            f"[colab_block1] feature_set={fset:6s}: fit+predict {len(group_specs):2d} models "
            f"({n_tr_rows:,} train rows) in {time.perf_counter() - t_fs:.1f}s",
            flush=True,
        )

    t_fit_elapsed = round(time.perf_counter() - t_fit0, 2)
    preds_df = pd.DataFrame(
        {sp.spec_id: preds_all_f32[:, spec_index[sp.spec_id]] for sp in specs}
    )
    scores_all = per_era_scores(
        preds_df, pd.Series(va_targets_v), pd.Series(bm_vals_v), pd.Series(va_dates_v)
    )
    del preds_df
    gc.collect()
    era_bmc = scores_all["bmc"]

    non_ctrl_ids = [sp.spec_id for sp in specs if not sp.is_control]
    non_ctrl_col_ix = [spec_index[sid] for sid in non_ctrl_ids]

    high_rho_all = _evaluate_high_rho_all_windows(
        va_dates_v,
        va_targets_v,
        bm_vals_v,
        preds_all_f32[:, non_ctrl_col_ix],
        non_ctrl_ids,
        splits_by_window,
        seed=args.seed,
    )
    fmc_cis = _evaluate_fixed_model_counterfactual_cis(
        specs, era_bmc, splits_by_window, n_boot=2000, seed=args.seed
    )

    payload = _sanitize_json(
        {
            "provenance": {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "dataset": "numerai-public-v6.0",
                "era_stride": args.era_stride,
                "seed": args.seed,
                "fit_elapsed_seconds": t_fit_elapsed,
                "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
                "execution_mode": "all_windows_W1_W5_260w",
            },
            "high_rho_prop2_all_windows_W1_W5": high_rho_all,
            "fixed_model_counterfactual_bootstrap_cis": fmc_cis,
        }
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"[colab_block1] wrote {args.out} in {payload['provenance']['total_elapsed_seconds']}s.")

    if args.emit_json_stdout:
        print("===JSON_RESULT_BEGIN===", flush=True)
        print(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
            flush=True,
        )
        print("===JSON_RESULT_END===", flush=True)


if __name__ == "__main__":
    main()
