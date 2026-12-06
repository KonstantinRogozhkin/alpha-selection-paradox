"""Block 2: Real-Market Economic Replication on Public U.S. Equity Factor Zoo.

Uses strictly public, no-account-required academic datasets:
- Open Source Asset Pricing (Chen & Zimmermann, Release 2026.10): 212 U.S. equity
  long-short predictors across three liquidity/weighting screens
  (``liq_nyse20`` = Market Equity > NYSE 20th pct, ``vw_force`` = Value-Weighted,
  ``original_paper`` = Original Paper replication).
- Kenneth R. French Data Library: Fama-French 5 Factors + Momentum (FF6) benchmark.

Tests Hypotheses H1-H5 and Propositions 1-3 under strict Point-in-Time (PIT) zero-look-ahead
eligibility, buy-and-hold monthly weight drift, causal 36-month rolling volatility targeting,
turnover-differentiated implementation drag, realized OOS N_eff & Meucci (2009) PCA ENB,
36-month OOS FF6 regressions, Politis-Romano stationary block bootstrap, Ledoit-Wolf Sharpe
tests, Lo (2002) autocorrelation-adjusted Sharpe, effective-trials DSR, and selector-level
purged CSCV-PBO.
"""

from __future__ import annotations

import io
import math
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from alpha_selection.metrics import effective_number_of_bets, portfolio_metrics
from alpha_selection.selection import (
    ALL_SELECTION_RULES,
    CandidateSummary,
    _greedy_cluster_select,
    _within_cohort_zscore,
    select_candidates,
)
from alpha_selection.statistics import (
    adaptive_cohort_shrinkage_scores,
    cscv_pbo,
    deflated_sharpe_ratio,
    effective_independent_trials,
    hierarchical_empirical_bayes_scores,
    ledoit_wolf_sharpe_test,
    lo_autocorr_sharpe,
    meucci_pca_enb,
    optimal_cohort_shrinkage_lambda,
    purged_cscv_pbo,
    simpson_covariance_decomposition,
    time_block_bootstrap_ci,
)

COST_BPS_GRID: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 50.0)
# Annualized all-in underlying leg friction (stock-level turnover + market impact + short borrow)
ANNUAL_FRICTION_DRAG_BPS: tuple[float, ...] = (0.0, 100.0, 200.0, 300.0, 400.0)
# Realistic 10:1 Novy-Marx & Velikov (2016) unlevered annual-signal cost grid (monthly = 10x)
NMV10_ANNUAL_BASE_BPS: tuple[float, ...] = (10.0, 20.0, 30.0)
EQUAL_ALL_NETTING_MULT: float = 0.50
TARGET_ANN_VOL: float = 0.10
MIN_COHORT_SIZE_ADAPTIVE: int = 15
SHRINKAGE_PRIOR_LAMBDA: float = 0.5
SHRINKAGE_PRIOR_STRENGTH: float = 300.0

# Post-audit exploratory extensions kept strictly separate from frozen ALL_SELECTION_RULES
EXPLORATORY_EXTENSION_RULES: tuple[str, ...] = (
    "naive_pooled_res_cluster",
    "centered_res_cluster",
    "causal_adaptive_raw",
    "causal_adaptive_res",
    "causal_shrinkage_raw",
    "causal_shrinkage_res",
    "causal_shrinkage_cs_snr_res",
    "causal_cohort_zols_res",
    "causal_gate_buffered_res",
    "hier_bayes_raw",
    "hier_bayes_res",
)
CAUSAL_EXTENSION_RULES: tuple[str, ...] = EXPLORATORY_EXTENSION_RULES
ALL_EVAL_RULES: tuple[str, ...] = ALL_SELECTION_RULES + EXPLORATORY_EXTENSION_RULES
EXPORTED_MONTHLY_RULES: tuple[str, ...] = (
    "equal_all",
    "naive_pooled_bmc",
    "naive_pooled_corr",
    "naive_pooled_res_cluster",
    "centered_res_cluster",
    "cohort_zscore_corr",
    "ablation_use_bmc",
    "proposed_full",
    "causal_adaptive_raw",
    "causal_adaptive_res",
    "causal_shrinkage_raw",
    "causal_shrinkage_res",
    "causal_shrinkage_cs_snr_res",
    "causal_cohort_zols_res",
    "causal_gate_buffered_res",
    "hier_bayes_raw",
    "hier_bayes_res",
)


def _parse_french_monthly_csv(zip_path: Path) -> pd.DataFrame:
    """Parse a Kenneth French monthly CSV inside its official ZIP archive into decimal returns."""
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        raw = zf.read(csv_name).decode("utf-8", errors="ignore")

    lines = raw.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") and any(k in stripped for k in ("Mkt-RF", "Mom")):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not locate monthly header row in {zip_path}")

    data_lines = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        s = line.strip()
        if not s:
            break
        first_tok = s.split(",")[0].strip()
        if len(first_tok) == 6 and first_tok.isdigit():
            data_lines.append(line)
        else:
            break

    df = pd.read_csv(io.StringIO("\n".join(data_lines)))
    df = df.rename(columns={df.columns[0]: "ym"})
    df.columns = [c.strip() for c in df.columns]
    df["ym"] = df["ym"].astype(str).str.strip()
    for col in df.columns:
        if col == "ym":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    # Convert YYYYMM to month-end Timestamp for clean alignment with OpenSourceAP
    df["month"] = pd.to_datetime(df["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
    return df.drop(columns=["ym"]).set_index("month").sort_index()


def load_block2_datasets(
    data_dir: Path,
    *,
    universe: str = "liq_nyse20",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load public factor returns (decimal monthly), FF6 benchmarks, and SignalDoc metadata.

    Parameters
    ----------
    universe : str
        - ``"liq_nyse20"``: Microcap-screened (Market Equity > NYSE 20th percentile), LS.
        - ``"vw_force"``: Value-Weighted across all predictors, LS.
        - ``"original_paper"``: Original paper long-short wide returns.
    """
    if universe == "original_paper":
        wide = pd.read_parquet(data_dir / "PredictorLSretWide.parquet")
        wide["month"] = pd.to_datetime(wide["date"]) + pd.offsets.MonthEnd(0)
        factors = wide.drop(columns=["date"]).set_index("month").sort_index()
        factors = factors.apply(pd.to_numeric, errors="coerce") / 100.0
    elif universe in ("liq_nyse20", "vw_force"):
        fname = (
            "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"
            if universe == "liq_nyse20"
            else "PredictorAltPorts_LiqScreen_VWforce.parquet"
        )
        long_df = pd.read_parquet(
            data_dir / fname,
            columns=["signalname", "port", "date", "ret"],
        )
        ls = long_df.loc[long_df["port"] == "LS"].copy()
        ls["month"] = pd.to_datetime(ls["date"]) + pd.offsets.MonthEnd(0)
        ls["ret"] = pd.to_numeric(ls["ret"], errors="coerce") / 100.0
        factors = ls.pivot_table(index="month", columns="signalname", values="ret", aggfunc="mean")
        factors = factors.sort_index()
    else:
        raise ValueError(f"Unknown universe: {universe!r}")

    ff5 = _parse_french_monthly_csv(data_dir / "F-F_Research_Data_5_Factors_2x3_CSV.zip")
    mom = _parse_french_monthly_csv(data_dir / "F-F_Momentum_Factor_CSV.zip")
    mom_col = [c for c in mom.columns if "Mom" in c][0]
    ff6 = ff5.join(mom[[mom_col]].rename(columns={mom_col: "UMD"}), how="inner")

    signal_doc = pd.read_csv(data_dir / "SignalDoc.csv")
    return factors, ff6, signal_doc


def _ols_factor_alpha_full(
    y: np.ndarray,
    x_bench: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray | None]:
    """OLS regression of factor returns ``y`` on ``x_bench`` returning metrics plus factor betas."""
    mask = np.isfinite(y) & np.all(np.isfinite(x_bench), axis=1)
    yv = y[mask]
    xv = x_bench[mask]
    n = len(yv)
    if n < 12 or float(np.std(yv, ddof=1)) <= 1e-12:
        return float("nan"), float("nan"), float("nan"), float("nan"), None

    design = np.column_stack([np.ones(n, dtype=np.float64), xv])
    beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
    alpha_m = float(beta[0])
    fitted = design @ beta
    resid = yv - fitted
    resid_sd = float(np.std(resid, ddof=design.shape[1]))
    tot_var = float(np.var(yv, ddof=0))
    res_var = float(np.var(resid, ddof=0))
    r2 = float(np.clip(1.0 - res_var / tot_var, 0.0, 1.0)) if tot_var > 1e-18 else 0.0
    ir = (alpha_m / resid_sd) * math.sqrt(12.0) if resid_sd > 1e-12 else 0.0
    return alpha_m * 12.0, ir, r2, math.sqrt(r2), beta[1:]


def ols_factor_alpha(
    y: np.ndarray,
    x_bench: np.ndarray,
) -> tuple[float, float, float, float]:
    """Regress monthly factor returns ``y`` on benchmark factors ``x_bench`` (+ intercept).

    Returns ``(ann_alpha, alpha_ir, r2, bench_corr)`` where:
    - ``ann_alpha`` is annualized OLS intercept (``12 * alpha``),
    - ``alpha_ir`` is annualized information ratio (``sqrt(12) * alpha / resid_std``),
    - ``r2`` is unadjusted R-squared against benchmark factors,
    - ``bench_corr`` is correlation between ``y`` and fitted benchmark projection ``sqrt(R^2)``.
    """
    ann_alpha, ir, r2, bcorr, _ = _ols_factor_alpha_full(y, x_bench)
    return ann_alpha, ir, r2, bcorr


def _monthly_rebal_signal_map(signal_doc: pd.DataFrame | None) -> dict[str, bool]:
    """Return ``{acronym: is_monthly_rebalanced}`` from OpenSourceAP ``SignalDoc.csv``."""
    if signal_doc is None or "Acronym" not in signal_doc.columns:
        return {}
    if "Portfolio Period" not in signal_doc.columns:
        return {}
    out: dict[str, bool] = {}
    for _, row in signal_doc.dropna(subset=["Acronym", "Portfolio Period"]).iterrows():
        try:
            out[str(row["Acronym"])] = abs(float(row["Portfolio Period"]) - 1.0) < 1e-6
        except (TypeError, ValueError):
            continue
    return out


def _pub_year_map(signal_doc: pd.DataFrame | None) -> dict[str, int]:
    """Return ``{acronym: publication_year}`` from OpenSourceAP ``SignalDoc.csv``."""
    if (
        signal_doc is None
        or "Acronym" not in signal_doc.columns
        or "Year" not in signal_doc.columns
    ):
        return {}
    out: dict[str, int] = {}
    for _, row in signal_doc.dropna(subset=["Acronym", "Year"]).iterrows():
        try:
            out[str(row["Acronym"])] = int(row["Year"])
        except (TypeError, ValueError):
            continue
    return out


def _select_from_scores(
    pool: list[CandidateSummary],
    scores: dict[str, float],
    *,
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    rho_max: float = 0.65,
    bench_corr_cap: float = 0.85,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Shared bench-cap + greedy cluster-cap selection (no stability gate)."""
    k_eff = min(k, len(pool))
    eligible = [c for c in pool if abs(c.dev_bench_corr) <= bench_corr_cap]
    if len(eligible) < k_eff:
        eligible = list(pool)

    ordered = sorted(eligible, key=lambda c: (-scores[c.candidate_id], c.candidate_id))
    ordered_ids = [c.candidate_id for c in ordered]
    selected = _greedy_cluster_select(ordered_ids, corr_lookup, k=k_eff, rho_max=rho_max)
    weights = tuple(1.0 / len(selected) for _ in selected)
    return tuple(selected), weights


def _select_causal_adaptive(
    candidates: list[CandidateSummary],
    *,
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    use_norm: bool,
    use_residual: bool,
    rho_max: float = 0.65,
    bench_corr_cap: float = 0.85,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Post-audit causal binary-gate selector: lagged C_B < C_B* gate + cluster cap."""
    pool = [c for c in candidates if not c.is_control] or list(candidates)
    attr = "dev_bmc" if use_residual else "dev_corr"
    if use_norm:
        zmap = _within_cohort_zscore(candidates, attr)
        scores = {c.candidate_id: zmap[c.candidate_id] for c in pool}
    else:
        scores = {c.candidate_id: float(getattr(c, attr)) for c in pool}
    return _select_from_scores(
        pool, scores, corr_lookup=corr_lookup, k=k, rho_max=rho_max, bench_corr_cap=bench_corr_cap
    )


def _select_causal_shrinkage(
    candidates: list[CandidateSummary],
    *,
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    lam: float,
    use_residual: bool,
    min_cohort_size: int = MIN_COHORT_SIZE_ADAPTIVE,
    rho_max: float = 0.65,
    bench_corr_cap: float = 0.85,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Proposition 3 causal continuous shrinkage selector S^(lam_t) + cluster cap.

    Applies location centering + continuous shrinkage ``lam`` across cohorts with
    ``n_g >= min_cohort_size``; any smaller cohort uses grand-mean centering (``lam=1``)
    to avoid noisy small-cohort mean distortion.
    """
    pool = [c for c in candidates if not c.is_control] or list(candidates)
    attr = "dev_bmc" if use_residual else "dev_corr"
    raw_arr = np.asarray([float(getattr(c, attr)) for c in pool], dtype=np.float64)
    coh_arr = np.asarray([c.cohort for c in pool])
    shrunk = adaptive_cohort_shrinkage_scores(raw_arr, coh_arr, lam)
    coh_counts = Counter(c.cohort for c in pool)
    grand_mu = float(np.mean(raw_arr)) if raw_arr.size > 0 else 0.0
    scores = {
        c.candidate_id: (
            float(v)
            if coh_counts[c.cohort] >= min_cohort_size
            else float(getattr(c, attr)) - grand_mu
        )
        for c, v in zip(pool, shrunk, strict=True)
    }
    return _select_from_scores(
        pool, scores, corr_lookup=corr_lookup, k=k, rho_max=rho_max, bench_corr_cap=bench_corr_cap
    )


def _select_hier_bayes(
    candidates: list[CandidateSummary],
    *,
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    use_residual: bool,
    dev_n_months: dict[str, int] | None = None,
    rho_max: float = 0.65,
    bench_corr_cap: float = 0.85,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Hierarchical Empirical-Bayes / James-Stein DEV variance-component shrinkage selector."""
    pool = [c for c in candidates if not c.is_control] or list(candidates)
    attr = "dev_bmc" if use_residual else "dev_corr"
    raw_arr = np.asarray([float(getattr(c, attr)) for c in pool], dtype=np.float64)
    coh_arr = np.asarray([c.cohort for c in pool])
    obs_arr = (
        np.asarray([float(dev_n_months.get(c.candidate_id, 36)) for c in pool], dtype=np.float64)
        if dev_n_months is not None
        else None
    )
    eb_scores = hierarchical_empirical_bayes_scores(
        raw_arr, coh_arr, obs_counts=obs_arr, period_scale=12.0
    )
    scores = {c.candidate_id: float(v) for c, v in zip(pool, eb_scores, strict=True)}
    return _select_from_scores(
        pool, scores, corr_lookup=corr_lookup, k=k, rho_max=rho_max, bench_corr_cap=bench_corr_cap
    )


def _eval_causal_cs_snr_lambda(
    hist_years: list[int],
    hist_scores: list[float],
    hist_outcomes: list[float],
    hist_cohorts: list[str],
    *,
    min_years: int = 3,
    min_obs: int = 60,
    warmup_lambda: float = SHRINKAGE_PRIOR_LAMBDA,
) -> float:
    """Strictly causal calendar-year-demeaned Tikhonov SNR-damped lambda_t (Eq. 10).

    Demeans both DEV scores and realized OOS outcomes cross-sectionally within each
    lagged calendar year ``tau < t`` to remove temporal macro-regime confounding
    (the "second Simpson's paradox"), then applies zero-centered Tikhonov SNR damping
    using the empirical year-level standard error of ``C_B,tau``.
    """
    if len(hist_outcomes) < min_obs or len(set(hist_cohorts)) < 2:
        return float(warmup_lambda)

    yr_arr = np.asarray(hist_years, dtype=np.int64)
    s_arr = np.asarray(hist_scores, dtype=np.float64)
    y_arr = np.asarray(hist_outcomes, dtype=np.float64)
    g_arr = np.asarray(hist_cohorts)

    uniq_yrs = np.sort(np.unique(yr_arr))
    s_dm_parts: list[np.ndarray] = []
    y_dm_parts: list[np.ndarray] = []
    g_dm_parts: list[np.ndarray] = []
    cb_by_yr: list[float] = []

    for uy in uniq_yrs:
        m = (yr_arr == uy) & np.isfinite(s_arr) & np.isfinite(y_arr)
        if int(m.sum()) < 6:
            continue
        sy = s_arr[m]
        yy = y_arr[m]
        gy = g_arr[m]
        if len(np.unique(gy)) < 2:
            continue
        sy_dm = sy - float(np.mean(sy))
        yy_dm = yy - float(np.mean(yy))
        s_dm_parts.append(sy_dm)
        y_dm_parts.append(yy_dm)
        g_dm_parts.append(gy)
        dec_y = simpson_covariance_decomposition(sy_dm, yy_dm, gy)
        cb_y = float(dec_y["between_cov"])  # type: ignore[arg-type]
        if math.isfinite(cb_y):
            cb_by_yr.append(cb_y)

    if len(cb_by_yr) < min_years or not s_dm_parts:
        return float(warmup_lambda)

    s_all = np.concatenate(s_dm_parts)
    y_all = np.concatenate(y_dm_parts)
    g_all = np.concatenate(g_dm_parts)
    dec = simpson_covariance_decomposition(s_all, y_all, g_all)
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    vs_w = float(dec["within_score_var"])  # type: ignore[arg-type]
    vs_b = float(dec["between_score_var"])  # type: ignore[arg-type]

    if not (math.isfinite(cw) and math.isfinite(cb)) or cw <= 0.0:
        return 0.0 if (math.isfinite(cb) and cb <= 0.0) else float(warmup_lambda)
    if cb <= 0.0:
        return 0.0
    if vs_b <= 1e-18:
        return float(warmup_lambda)

    lam_raw = float(np.clip((cb * vs_w) / (cw * vs_b), 0.0, 1.0))
    se_cb = float(np.std(np.asarray(cb_by_yr, dtype=np.float64), ddof=1)) / math.sqrt(
        float(len(cb_by_yr))
    )
    snr_weight = (cb * cb) / (cb * cb + se_cb * se_cb) if (cb * cb + se_cb * se_cb) > 1e-24 else 0.0
    return float(np.clip(snr_weight * lam_raw, 0.0, 1.0))


def _fit_causal_cohort_zols(
    hist_years: list[int],
    hist_scores: list[float],
    hist_outcomes: list[float],
    hist_cohorts: list[str],
    *,
    min_years: int = 3,
) -> tuple[dict[str, float], float]:
    """Fit strictly causal outcome-supervised cohort intercepts + within-cohort z-score slope.

    Estimates ``Y_hat_{i,t} = alpha_hat_{c(i),<t} + beta_hat_{W,<t} * z_{i,c(i),t}`` on
    calendar-year-demeaned lagged outcomes ``Y_tilde_{i,tau}`` and within-cohort z-scored
    DEV scores ``z_{i,c,tau}``, applying Tikhonov / James-Stein shrinkage to each cohort
    intercept using its year-level empirical standard error. Remains strictly long-only
    while allowing smooth cross-cohort reallocation away from decaying cohorts and restoring
    within-cohort scale comparability (addressing Proposition 1 heteroskedasticity).
    """
    if len(hist_outcomes) < 30 or len(set(hist_cohorts)) < 2:
        return {}, 1.0

    yr_arr = np.asarray(hist_years, dtype=np.int64)
    s_arr = np.asarray(hist_scores, dtype=np.float64)
    y_arr = np.asarray(hist_outcomes, dtype=np.float64)
    g_arr = np.asarray(hist_cohorts)

    coh_yr_means: dict[str, list[float]] = {}
    z_parts: list[np.ndarray] = []
    y_within_parts: list[np.ndarray] = []

    for uy in np.sort(np.unique(yr_arr)):
        m = (yr_arr == uy) & np.isfinite(s_arr) & np.isfinite(y_arr)
        if int(m.sum()) < 6:
            continue
        sy = s_arr[m]
        yy = y_arr[m]
        gy = g_arr[m]
        if len(np.unique(gy)) < 2:
            continue
        yy_dm = yy - float(np.mean(yy))
        for cn in np.unique(gy):
            mc = gy == cn
            n_c = int(mc.sum())
            if n_c < 3:
                continue
            y_c = yy_dm[mc]
            s_c = sy[mc]
            mu_yc = float(np.mean(y_c))
            coh_yr_means.setdefault(str(cn), []).append(mu_yc)
            sd_sc = float(np.std(s_c))
            if sd_sc > 1e-12:
                z_parts.append((s_c - float(np.mean(s_c))) / sd_sc)
                y_within_parts.append(y_c - mu_yc)

    alphas: dict[str, float] = {}
    for cn, vals in coh_yr_means.items():
        if len(vals) < min_years:
            alphas[cn] = 0.0
            continue
        arr_v = np.asarray(vals, dtype=np.float64)
        mu_a = float(np.mean(arr_v))
        se_a = float(np.std(arr_v, ddof=1)) / math.sqrt(float(len(arr_v)))
        denom = mu_a * mu_a + se_a * se_a
        w_js = (mu_a * mu_a) / denom if denom > 1e-24 else 0.0
        alphas[cn] = float(w_js * mu_a)

    if z_parts:
        z_all = np.concatenate(z_parts)
        yw_all = np.concatenate(y_within_parts)
        var_z = float(np.var(z_all))
        cov_zy = float(np.mean(z_all * yw_all))
        beta_w = max(cov_zy / var_z, 1e-4) if var_z > 1e-12 else 1.0
    else:
        beta_w = 1.0
    return alphas, float(beta_w)


def _select_causal_cohort_zols(
    candidates: list[CandidateSummary],
    *,
    corr_lookup: dict[tuple[str, str], float],
    k: int,
    cohort_alphas: dict[str, float],
    beta_w: float,
    use_residual: bool = True,
    rho_max: float = 0.65,
    bench_corr_cap: float = 0.85,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Select Top-K using outcome-supervised shrunk cohort intercepts + within-cohort z-scores."""
    pool = [c for c in candidates if not c.is_control] or list(candidates)
    attr = "dev_bmc" if use_residual else "dev_corr"
    zmap = _within_cohort_zscore(candidates, attr)
    scores = {
        c.candidate_id: float(cohort_alphas.get(c.cohort, 0.0))
        + float(beta_w) * float(zmap[c.candidate_id])
        for c in pool
    }
    return _select_from_scores(
        pool, scores, corr_lookup=corr_lookup, k=k, rho_max=rho_max, bench_corr_cap=bench_corr_cap
    )


def _scale_to_target_vol(returns: np.ndarray, target_ann_vol: float = TARGET_ANN_VOL) -> np.ndarray:
    """Scale monthly return series to an identical full-sample annualized volatility target."""
    arr = np.asarray(returns, dtype=np.float64)
    sd = float(np.std(arr, ddof=1))
    ann_vol = sd * math.sqrt(12.0)
    if not math.isfinite(ann_vol) or ann_vol <= 1e-12:
        return arr.copy()
    return arr * (target_ann_vol / ann_vol)


def _eval_causal_lagged_gate(
    hist_scores: list[float],
    hist_outcomes: list[float],
    hist_cohorts: list[str],
    *,
    min_obs: int = 150,
    default_during_warmup: bool = False,
) -> bool:
    """Strictly causal ex-ante gate: normalize iff lagged C_B < C_B* = C_W*(sqrt(1+VSB/VSW)-1)."""
    if len(hist_outcomes) < min_obs or len(set(hist_cohorts)) < 2:
        return default_during_warmup
    dec = simpson_covariance_decomposition(
        np.asarray(hist_scores, dtype=np.float64),
        np.asarray(hist_outcomes, dtype=np.float64),
        np.asarray(hist_cohorts),
    )
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    cb_star = float(dec["cb_attenuation_threshold"])  # type: ignore[arg-type]
    return bool(math.isfinite(cb_star) and cw > 0.0 and cb < cb_star)


def _eval_causal_shrinkage_lambda(
    hist_scores: list[float],
    hist_outcomes: list[float],
    hist_cohorts: list[str],
    *,
    prior_lambda: float = SHRINKAGE_PRIOR_LAMBDA,
    prior_strength: float = SHRINKAGE_PRIOR_STRENGTH,
) -> float:
    """Strictly causal expanding-window Proposition 3 shrinkage weight ``lambda_t``.

    Computes ``lambda_hat = clip((C_B * V_{S,W}) / (C_W * V_{S,B}), 0, 1)`` (0 if
    ``C_B <= 0``; ``prior_lambda`` if ``C_W <= 0``) on lagged ``(S_{<t}, Y_{<t}, g_{<t})``,
    damped toward neutral prior ``prior_lambda = 0.5`` with weight
    ``w_n = n_hist / (n_hist + prior_strength)``. Uniform across all designs (2A/2B/2C).
    """
    n_hist = len(hist_outcomes)
    if n_hist < 3 or len(set(hist_cohorts)) < 2:
        return float(prior_lambda)

    dec = simpson_covariance_decomposition(
        np.asarray(hist_scores, dtype=np.float64),
        np.asarray(hist_outcomes, dtype=np.float64),
        np.asarray(hist_cohorts),
    )
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    vs_w = float(dec["within_score_var"])  # type: ignore[arg-type]
    vs_b = float(dec["between_score_var"])  # type: ignore[arg-type]

    if cw <= 0.0:
        lambda_hat_raw = float(prior_lambda)
    elif cb <= 0.0:
        lambda_hat_raw = 0.0
    elif vs_b <= 1e-18:
        lambda_hat_raw = float(prior_lambda)
    else:
        lambda_hat_raw = float(np.clip((cb * vs_w) / (cw * vs_b), 0.0, 1.0))

    w_n = float(n_hist) / (float(n_hist) + float(prior_strength))
    lam = w_n * lambda_hat_raw + (1.0 - w_n) * float(prior_lambda)
    return float(np.clip(lam, 0.0, 1.0))


def _eval_causal_buffered_gate(
    hist_years: list[int],
    hist_scores: list[float],
    hist_outcomes: list[float],
    hist_cohorts: list[str],
    *,
    min_obs: int = 150,
    n_boot: int = 200,
    seed: int = 42,
) -> bool:
    """Statistically buffered causal binary gate (strictly pre-rebalance).

    Activates within-cohort normalization only when ``n_hist >= min_obs`` AND either:
    - expanding lagged ``C_B < 0`` (direct sign reversal / negative cross-cohort covariance), OR
    - ``C_B - C_B* < -1.0 * SE_boot`` where ``SE_boot`` is estimated by block-bootstrapping
      lagged realized years.
    """
    if len(hist_outcomes) < min_obs or len(set(hist_cohorts)) < 2:
        return False

    s_arr = np.asarray(hist_scores, dtype=np.float64)
    y_arr = np.asarray(hist_outcomes, dtype=np.float64)
    g_arr = np.asarray(hist_cohorts)
    yr_arr = np.asarray(hist_years, dtype=np.int64)

    dec = simpson_covariance_decomposition(s_arr, y_arr, g_arr)
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    cb_star = float(dec["cb_attenuation_threshold"])  # type: ignore[arg-type]
    if cw <= 0.0 or not math.isfinite(cb_star):
        return False
    if cb < 0.0:
        return True
    gap = cb - cb_star
    if gap >= 0.0:
        return False

    uniq_yrs = np.sort(np.unique(yr_arr))
    if uniq_yrs.size < 4:
        return False

    # Pre-slice lagged observations by year for fast year-level block bootstrap
    by_yr: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for uy in uniq_yrs:
        m = yr_arr == uy
        by_yr[int(uy)] = (s_arr[m], y_arr[m], g_arr[m])

    def _gap_stat(ys: np.ndarray) -> float:
        s_cat = np.concatenate([by_yr[int(y)][0] for y in ys])
        y_cat = np.concatenate([by_yr[int(y)][1] for y in ys])
        g_cat = np.concatenate([by_yr[int(y)][2] for y in ys])
        if len(np.unique(g_cat)) < 2:
            return float("nan")
        d_b = simpson_covariance_decomposition(s_cat, y_cat, g_cat)
        cw_b = float(d_b["within_cov"])  # type: ignore[arg-type]
        cb_b = float(d_b["between_cov"])  # type: ignore[arg-type]
        cbs_b = float(d_b["cb_attenuation_threshold"])  # type: ignore[arg-type]
        if cw_b <= 0.0 or not math.isfinite(cbs_b):
            return float("nan")
        return cb_b - cbs_b

    boot = time_block_bootstrap_ci(
        uniq_yrs.astype(np.float64),
        _gap_stat,
        mean_block_len=min(3.0, float(uniq_yrs.size)),
        n_boot=n_boot,
        seed=seed,
    )
    se_boot = float(boot["se"])
    return bool(math.isfinite(se_boot) and se_boot > 0.0 and gap < -1.0 * se_boot)


def _vintage_cohort(first_valid_year: int) -> str:
    if first_valid_year < 1965:
        return "vintage_pre1965"
    if first_valid_year < 1985:
        return "vintage_1965_1984"
    return "vintage_1985_plus"


def _sharpe_ann(r: np.ndarray) -> float:
    rv = r[np.isfinite(r)]
    if len(rv) < 6:
        return float("nan")
    sd = float(np.std(rv, ddof=1))
    return (float(np.mean(rv)) / sd) * math.sqrt(12.0) if sd > 1e-12 else 0.0


def _estimate_causal_pre_rebal_ann_vol(
    past_port_net15: list[float],
    fac_dev_all: pd.DataFrame,
    sel_factors: list[str],
    target_w_vec: np.ndarray,
    *,
    window: int = 36,
) -> float:
    """Estimate trailing 36-month annualized portfolio volatility strictly prior to rebalance.

    - Once ``>= window`` realized OOS portfolio net-15bps months exist (OOS year 4+),
      uses the trailing ``window`` realized OOS portfolio monthly returns.
    - During the first 3 OOS years, uses the trailing ``window`` pre-rebalance monthly returns
      of the selected year-``yr`` weights computed strictly on ``fac_dev_all.iloc[-window:]``.
    """
    if len(past_port_net15) >= window:
        trailing = np.asarray(past_port_net15[-window:], dtype=np.float64)
        trailing = trailing[np.isfinite(trailing)]
        if trailing.size >= 6:
            return float(np.std(trailing, ddof=1)) * math.sqrt(12.0)

    if len(sel_factors) == 0 or len(fac_dev_all) == 0:
        return float("nan")

    dev_slice = fac_dev_all[sel_factors].iloc[-window:].to_numpy(dtype=np.float64)
    port_dev_r: list[float] = []
    for row in dev_slice:
        fin = np.isfinite(row) & (target_w_vec > 0.0)
        if np.any(fin):
            w_eff = np.where(fin, target_w_vec, 0.0)
            w_eff = w_eff / float(np.sum(w_eff))
            port_dev_r.append(float(np.dot(w_eff, np.where(fin, row, 0.0))))
    if len(port_dev_r) < 6:
        return float("nan")
    return float(np.std(np.asarray(port_dev_r, dtype=np.float64), ddof=1)) * math.sqrt(12.0)


def _simulate_year_oos_returns(
    fac_oos: pd.DataFrame,
    target_w: dict[str, float],
    prev_w: dict[str, float],
) -> tuple[list[float], float, list[float], dict[str, float], int]:
    """Simulate 12 monthly OOS returns with buy-and-hold weight drift and PIT NaN handling.

    Missing-OOS-return execution rule:
    - In each OOS month ``m``, if any selected factor has a non-finite return, weights are
      re-normalized pro-rata across the remaining finite selected factors (or return ``0.0``
      cash return if all selected factors are ``NaN`` in month ``m``).
    - Tracks actual monthly buy-and-hold compounded weight drift inside the year so next
      year's Jan 1 ``rebal_to`` reflects true drifted end-of-year weights, alongside the
      counterfactual monthly constant-weight re-centering turnover series.
    """
    all_keys = set(prev_w) | set(target_w)
    rebal_to = 0.5 * sum(abs(target_w.get(fn, 0.0) - prev_w.get(fn, 0.0)) for fn in all_keys)

    sel_factors = list(target_w.keys())
    if not sel_factors:
        n_m = len(fac_oos)
        return [0.0] * n_m, rebal_to, [rebal_to if i == 0 else 0.0 for i in range(n_m)], {}, 0

    target_w_vec = np.asarray([target_w[fn] for fn in sel_factors], dtype=np.float64)
    curr_w_vec = target_w_vec.copy()
    ret_mat = fac_oos[sel_factors].to_numpy(dtype=np.float64)

    monthly_returns: list[float] = []
    monthly_const_to: list[float] = []
    missing_count = 0

    for m_idx in range(ret_mat.shape[0]):
        r_m = ret_mat[m_idx]
        missing_count += int(np.sum((~np.isfinite(r_m)) & (target_w_vec > 0.0)))
        finite_mask = np.isfinite(r_m) & (curr_w_vec > 0.0)
        if np.any(finite_mask):
            active_w = np.where(finite_mask, curr_w_vec, 0.0)
            active_w = active_w / float(np.sum(active_w))
            r_safe = np.where(finite_mask, r_m, 0.0)
            port_r = float(np.dot(active_w, r_safe))
            grown = active_w * np.maximum(1.0 + r_safe, 0.0)
            g_sum = float(np.sum(grown))
            curr_w_vec = (grown / g_sum) if g_sum > 1e-12 else active_w

            # Counterfactual 1-month drift turnover if re-centered to target_w every month
            cw_fin = np.isfinite(r_m) & (target_w_vec > 0.0)
            if np.any(cw_fin):
                tw_act = np.where(cw_fin, target_w_vec, 0.0)
                tw_act = tw_act / float(np.sum(tw_act))
                tw_grown = tw_act * np.maximum(1.0 + np.where(cw_fin, r_m, 0.0), 0.0)
                tw_gsum = float(np.sum(tw_grown))
                tw_drifted = (tw_grown / tw_gsum) if tw_gsum > 1e-12 else tw_act
                drift_to = 0.5 * float(np.sum(np.abs(tw_act - tw_drifted)))
            else:
                drift_to = 0.0
        else:
            port_r = 0.0
            curr_w_vec = np.zeros_like(curr_w_vec)
            drift_to = 0.0
        monthly_returns.append(port_r)
        monthly_const_to.append(float(rebal_to if m_idx == 0 else drift_to))

    end_w = {
        fn: float(curr_w_vec[i])
        for i, fn in enumerate(sel_factors)
        if float(curr_w_vec[i]) > 1e-12
    }
    return monthly_returns, rebal_to, monthly_const_to, end_w, missing_count


def _build_panel_record(
    *,
    yr: int,
    coh_name: str,
    col: str,
    sr_dev: float,
    ir_dev: float,
    r2_dev: float,
    bcorr_dev: float,
    dev_betas: np.ndarray | None,
    r_oos: np.ndarray,
    bm_oos_arr: np.ndarray,
    r_oos36: np.ndarray,
    bm_oos36: np.ndarray,
) -> dict[str, Any] | None:
    """Build ex-post Simpson & Proposition 2 panel record (12m + 36m OOS FF6 OLS)."""
    valid_12 = np.isfinite(r_oos) & np.all(np.isfinite(bm_oos_arr), axis=1)
    n_valid_12 = int(valid_12.sum())
    if n_valid_12 < 6:
        return None

    r_oos_v = r_oos[valid_12]
    bm_oos_v = bm_oos_arr[valid_12]
    oos_mean_ann = float(np.mean(r_oos_v) * 12.0)
    oos_sr = _sharpe_ann(r_oos_v)
    if n_valid_12 == 12:
        oos_alpha_ann, oos_ir, _, _ = ols_factor_alpha(r_oos, bm_oos_arr)
    else:
        oos_alpha_ann, oos_ir = float("nan"), float("nan")

    oos_hedged_alpha_ann = (
        float(np.mean(r_oos_v - bm_oos_v @ dev_betas) * 12.0)
        if dev_betas is not None
        else float("nan")
    )

    # 36-month OOS FF6 OLS over [yr, yr+2] requiring >= 30 finite months (23-29 residual df)
    valid_36 = np.isfinite(r_oos36) & np.all(np.isfinite(bm_oos36), axis=1)
    if int(valid_36.sum()) >= 30:
        oos36_alpha_ann, oos36_ir, _, _ = ols_factor_alpha(r_oos36[valid_36], bm_oos36[valid_36])
    else:
        oos36_alpha_ann, oos36_ir = float("nan"), float("nan")

    return {
        "year": yr,
        "cohort": coh_name,
        "factor": col,
        "n_oos_months_valid": n_valid_12,
        "dev_sharpe": sr_dev,
        "dev_ff6_ir": ir_dev,
        "dev_r2": r2_dev,
        "dev_bench_corr": bcorr_dev if math.isfinite(bcorr_dev) else 0.0,
        "oos_mean_ann": oos_mean_ann,
        "oos_sharpe": oos_sr,
        "oos_ff6_alpha_ann": oos_alpha_ann,
        "oos_ff6_ir": oos_ir,
        "oos_hedged_alpha_ann": oos_hedged_alpha_ann,
        "oos36_ff6_alpha_ann": oos36_alpha_ann,
        "oos36_ff6_ir": oos36_ir,
    }


def _build_corr_lookup(dev_ret_for_corr: dict[str, pd.Series]) -> dict[tuple[str, str], float]:
    """Compute pairwise Spearman correlation lookup strictly on trailing pre-OOS DEV returns."""
    dev_corr_df = pd.DataFrame(dev_ret_for_corr).corr(method="spearman").fillna(0.0)
    corr_lookup: dict[tuple[str, str], float] = {}
    cols_c = list(dev_corr_df.columns)
    mat_c = dev_corr_df.to_numpy(dtype=np.float64)
    for i, ci in enumerate(cols_c):
        for j, cj in enumerate(cols_c):
            corr_lookup[(ci, cj)] = float(mat_c[i, j])
    return corr_lookup


def _init_simulation_state(
    k_values: tuple[int, ...],
    *,
    track_cohorts: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Initialize shared simulation accumulators across Designs 2A, 2B, and 2C."""
    state: dict[str, Any] = {
        "port_returns": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_turnovers": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_turnovers_const_w": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_net15_hist": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_causal_vt_returns": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_causal_scales": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_monthly_shares": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "port_drag_mults": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "prev_weights": {k: {r: {} for r in ALL_EVAL_RULES} for k in k_values},
        "neff_history": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "selected_weights_history": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "monthly_rebal_history": {k: {r: [] for r in ALL_EVAL_RULES} for k in k_values},
        "missing_selected_factor_months": {k: {r: 0 for r in ALL_EVAL_RULES} for k in k_values},
        "causal_vol_scales": {k: {r: {} for r in ALL_EVAL_RULES} for k in k_values},
        "cohort_counts_by_year": {},
        "causal_norm_active": {
            "causal_adaptive_raw": [],
            "causal_adaptive_res": [],
            "causal_gate_buffered_res": [],
        },
        "causal_lambda_history": {
            "causal_shrinkage_raw": [],
            "causal_shrinkage_res": [],
            "causal_shrinkage_cs_snr_res": [],
        },
        "cohort_weight_history": (
            {
                k: {r: {c: [] for c in track_cohorts} for r in ALL_EVAL_RULES}
                for k in k_values
            }
            if track_cohorts is not None
            else None
        ),
        "selection_audit": {},
    }
    return state


def _execute_year_selections(
    *,
    yr: int,
    summaries: list[CandidateSummary],
    cid_to_factor: dict[str, str],
    cid_to_cohort: dict[str, str] | None,
    dev_n_months: dict[str, int] | None,
    corr_lookup: dict[tuple[str, str], float],
    fac_dev_all: pd.DataFrame,
    fac_oos: pd.DataFrame,
    monthly_map: dict[str, bool],
    k_values: tuple[int, ...],
    use_norm_raw: bool,
    use_norm_res: bool,
    use_norm_buf: bool,
    lam_raw: float,
    lam_res: float,
    lam_cs_snr_res: float,
    zols_alphas: dict[str, float],
    zols_beta_w: float,
    state: dict[str, Any],
    record_audit: bool = False,
) -> None:
    """Run all frozen + post-audit rules for year ``yr`` and simulate causal OOS execution."""
    yr_audit_sel: dict[str, dict[str, list[str]]] = {}

    for k in k_values:
        k_lbl = f"K={k}"
        if record_audit:
            yr_audit_sel[k_lbl] = {}

        for rule in ALL_EVAL_RULES:
            if rule in ALL_SELECTION_RULES:
                sel = select_candidates(
                    summaries,
                    rule=rule,
                    k=k,
                    dev_corr_matrix=corr_lookup,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
                sel_ids_t, sel_wts_t = sel.selected_ids, sel.weights
            elif rule == "naive_pooled_res_cluster":
                sel_ids_t, sel_wts_t = _select_causal_shrinkage(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    lam=1.0,
                    use_residual=True,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule == "centered_res_cluster":
                sel_ids_t, sel_wts_t = _select_causal_shrinkage(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    lam=0.0,
                    use_residual=True,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule in ("causal_adaptive_raw", "causal_adaptive_res"):
                is_res = rule == "causal_adaptive_res"
                sel_ids_t, sel_wts_t = _select_causal_adaptive(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    use_norm=use_norm_res if is_res else use_norm_raw,
                    use_residual=is_res,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule == "causal_gate_buffered_res":
                sel_ids_t, sel_wts_t = _select_causal_adaptive(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    use_norm=use_norm_buf,
                    use_residual=True,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule in ("causal_shrinkage_raw", "causal_shrinkage_res"):
                is_res = rule == "causal_shrinkage_res"
                sel_ids_t, sel_wts_t = _select_causal_shrinkage(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    lam=lam_res if is_res else lam_raw,
                    use_residual=is_res,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule == "causal_shrinkage_cs_snr_res":
                sel_ids_t, sel_wts_t = _select_causal_shrinkage(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    lam=lam_cs_snr_res,
                    use_residual=True,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule == "causal_cohort_zols_res":
                sel_ids_t, sel_wts_t = _select_causal_cohort_zols(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    cohort_alphas=zols_alphas,
                    beta_w=zols_beta_w,
                    use_residual=True,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            elif rule in ("hier_bayes_raw", "hier_bayes_res"):
                is_res = rule == "hier_bayes_res"
                sel_ids_t, sel_wts_t = _select_hier_bayes(
                    summaries,
                    corr_lookup=corr_lookup,
                    k=k,
                    use_residual=is_res,
                    dev_n_months=dev_n_months,
                    rho_max=0.65,
                    bench_corr_cap=0.85,
                )
            else:
                raise AssertionError(f"Unhandled Block 2 selection rule: {rule}")

            if record_audit:
                yr_audit_sel[k_lbl][rule] = list(sel_ids_t)

            # Map selected candidate IDs to underlying factor weights (merging duplicates)
            new_w: dict[str, float] = {}
            coh_w: dict[str, float] | None = None
            if state["cohort_weight_history"] is not None and cid_to_cohort is not None:
                coh_w = {c: 0.0 for c in state["cohort_weight_history"][k][rule]}
            for cid, wt in zip(sel_ids_t, sel_wts_t, strict=True):
                fn = cid_to_factor[cid]
                new_w[fn] = new_w.get(fn, 0.0) + float(wt)
                if coh_w is not None and cid_to_cohort is not None:
                    coh_w[cid_to_cohort[cid]] += float(wt)
            tot_w = sum(new_w.values())
            if tot_w > 0.0:
                new_w = {fn: wt / tot_w for fn, wt in new_w.items()}
            if coh_w is not None:
                for cname, cval in coh_w.items():
                    state["cohort_weight_history"][k][rule][cname].append(cval)

            state["selected_weights_history"][k][rule].append(dict(new_w))

            # Effective independent bets on trailing 36m pre-OOS DEV correlation
            sel_ids = list(sel_ids_t)
            r_sub = np.eye(len(sel_ids), dtype=np.float64)
            for i in range(len(sel_ids)):
                for j in range(len(sel_ids)):
                    r_sub[i, j] = corr_lookup.get(
                        (sel_ids[i], sel_ids[j]), 1.0 if i == j else 0.0
                    )
            state["neff_history"][k][rule].append(
                effective_number_of_bets(
                    r_sub, weights=np.asarray(sel_wts_t, dtype=np.float64)
                )["n_eff_bets"]
            )

            # Weight share allocated to monthly-rebalanced signals (known strictly pre-rebal)
            known_w = sum(wt for fn, wt in new_w.items() if fn in monthly_map)
            if known_w > 1e-12:
                m_share = (
                    sum(wt for fn, wt in new_w.items() if monthly_map.get(fn, False)) / known_w
                )
                state["monthly_rebal_history"][k][rule].append(float(m_share))
                drag_mult_yr = 0.5 + 1.0 * float(m_share)
                m_share_yr = float(m_share)
            else:
                drag_mult_yr = 1.0
                m_share_yr = 0.5

            # Strictly causal ex-ante 36-month pre-rebalance volatility targeting scale
            sel_factors = list(new_w.keys())
            sel_w_vec = np.asarray([new_w[fn] for fn in sel_factors], dtype=np.float64)
            ann_vol_pre = _estimate_causal_pre_rebal_ann_vol(
                state["port_net15_hist"][k][rule],
                fac_dev_all,
                sel_factors,
                sel_w_vec,
                window=36,
            )
            scale_yr = (
                float(np.clip(TARGET_ANN_VOL / ann_vol_pre, 0.5, 4.0))
                if math.isfinite(ann_vol_pre) and ann_vol_pre > 1e-12
                else 1.0
            )
            state["causal_vol_scales"][k][rule][yr] = float(scale_yr)

            # Simulate 12 monthly OOS returns with buy-and-hold drift & PIT NaN handling
            monthly_r, rebal_to, monthly_const_to, end_w, n_missing = _simulate_year_oos_returns(
                fac_oos, new_w, state["prev_weights"][k][rule]
            )
            state["prev_weights"][k][rule] = end_w
            state["missing_selected_factor_months"][k][rule] += int(n_missing)

            for m_idx, r_val in enumerate(monthly_r):
                to_val = float(rebal_to if m_idx == 0 else 0.0)
                r_net15_m = float(r_val) - to_val * (15.0 / 10_000.0)
                state["port_returns"][k][rule].append(float(r_val))
                state["port_turnovers"][k][rule].append(to_val)
                state["port_turnovers_const_w"][k][rule].append(float(monthly_const_to[m_idx]))
                state["port_net15_hist"][k][rule].append(r_net15_m)
                state["port_causal_vt_returns"][k][rule].append(float(scale_yr * r_net15_m))
                state["port_causal_scales"][k][rule].append(float(scale_yr))
                state["port_monthly_shares"][k][rule].append(float(m_share_yr))
                state["port_drag_mults"][k][rule].append(float(drag_mult_yr))

    if record_audit:
        state["selection_audit"][yr] = {
            "eligible_ids": sorted(cid_to_factor.keys()),
            "selections": yr_audit_sel,
        }


def run_block2_backtest(
    factors_df: pd.DataFrame,
    ff6_df: pd.DataFrame,
    *,
    signal_doc: pd.DataFrame | None = None,
    design: str = "2A_natural_vintage",
    start_oos_year: int = 1995,
    end_oos_year: int = 2025,
    k_values: tuple[int, ...] = (5, 10, 15),
    n_boot: int = 5000,
    seed: int = 42,
    strict_pit: bool = True,
    pub_date_filter: bool = False,
    require_published_before_rebal: bool = False,
    return_selection_audit: bool = False,
) -> dict[str, Any]:
    """Run causal annual-rebalanced multi-cohort factor allocation backtest.

    Designs:
    - ``"2A_natural_vintage"``: Every available factor at rebalance year ``t`` is evaluated
      over its full since-inception history up to ``t-1`` (matching standard asset-manager
      fact sheets), grouped by its natural inception vintage (pre-1965, 1965-1984, 1985+).
    - ``"2B_multi_lookback"``: Controlled multi-horizon allocator where the same universe of
      factors is pooled across three heterogeneous trailing evaluation cohorts
      (``lookback_3y``, ``lookback_7y``, ``lookback_15y``) at each rebalance year ``t``.

    Point-in-Time (PIT) contract when ``strict_pit=True`` (default):
    - Candidate eligibility on Jan 1 of year ``yr`` depends exclusively on ``year < yr``:
      sufficient pre-rebalance observations AND finite return in the immediately preceding
      month (Dec of ``yr - 1``). Future OOS data in ``year >= yr`` is never inspected.
    - When ``require_published_before_rebal=True`` and ``signal_doc`` is supplied, also
      restricts the Jan 1 universe strictly to factors with ``Year < yr``.
    """
    t0 = time.time()
    bench_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    common_idx = factors_df.index.intersection(ff6_df.index).sort_values()
    fac = factors_df.loc[common_idx].copy()
    bm = ff6_df.loc[common_idx, bench_cols].copy()

    oos_years = [
        y
        for y in range(start_oos_year, end_oos_year + 1)
        if int((common_idx.year == y).sum()) == 12
    ]
    if len(oos_years) < 5:
        raise ValueError(f"Insufficient full OOS years in [{start_oos_year}, {end_oos_year}].")

    use_pub_filter = bool(pub_date_filter or require_published_before_rebal)
    monthly_map = _monthly_rebal_signal_map(signal_doc)
    pub_map = _pub_year_map(signal_doc) if use_pub_filter else None

    state = _init_simulation_state(k_values, track_cohorts=None)
    panel_records: list[dict[str, Any]] = []
    hist_years: list[int] = []
    hist_raw_s: list[float] = []
    hist_res_s: list[float] = []
    hist_y: list[float] = []
    hist_g: list[str] = []
    oos_months_all: list[pd.Timestamp] = []
    valid_oos_years: list[int] = []
    last_summary: CandidateSummary | None = None

    if design == "2A_natural_vintage":
        cohorts_spec: list[tuple[str, int | None]] = [("since_inception", None)]
    elif design == "2B_multi_lookback":
        cohorts_spec = [
            ("lookback_3y", 36),
            ("lookback_7y", 84),
            ("lookback_15y", 180),
        ]
    else:
        raise ValueError(f"Unknown Block 2 design: {design!r}")

    for yr in oos_years:
        # Strictly pre-OOS development history: all months strictly before Jan of year yr
        dev_mask = common_idx.year < yr
        oos_mask = common_idx.year == yr
        oos36_mask = (common_idx.year >= yr) & (common_idx.year <= yr + 2)

        fac_dev_all = fac.loc[dev_mask]
        bm_dev_all = bm.loc[dev_mask]
        fac_oos = fac.loc[oos_mask]
        bm_oos_arr = bm.loc[oos_mask].to_numpy(dtype=np.float64)
        fac_oos36 = fac.loc[oos36_mask]
        bm_oos36 = bm.loc[oos36_mask].to_numpy(dtype=np.float64)

        summaries: list[CandidateSummary] = []
        cid_to_factor: dict[str, str] = {}
        dev_n_months: dict[str, int] = {}
        dev_ret_for_corr: dict[str, pd.Series] = {}

        for coh_tag, win_months in cohorts_spec:
            sub_fac = fac_dev_all.iloc[-win_months:] if win_months is not None else fac_dev_all
            sub_bm = bm_dev_all.iloc[-win_months:] if win_months is not None else bm_dev_all
            sub_bm_arr = sub_bm.to_numpy(dtype=np.float64)
            req_obs = 36 if win_months is None else win_months

            avail_cols: list[str] = []
            for c in sub_fac.columns:
                if pub_map is not None and (c not in pub_map or pub_map[c] >= yr):
                    continue
                if len(sub_fac) == 0 or int(sub_fac[c].notna().sum()) < req_obs:
                    continue
                if strict_pit:
                    # Strictly causal liveness check: finite return in immediately preceding month
                    if not bool(np.isfinite(sub_fac[c].iloc[-1])):
                        continue
                else:
                    # Legacy non-PIT mode (used ONLY for pit_audit_diff comparison)
                    if int(fac_oos[c].notna().sum()) != 12:
                        continue
                avail_cols.append(c)

            if len(avail_cols) < 10:
                continue

            # Strictly causal first valid year from fac_dev_all only
            first_yr_yr: dict[str, int] = {}
            if design == "2A_natural_vintage":
                by_vint: dict[str, list[str]] = {}
                for col in avail_cols:
                    fy = int(fac_dev_all[col].dropna().index[0].year)
                    first_yr_yr[col] = fy
                    by_vint.setdefault(_vintage_cohort(fy), []).append(col)
                for v_coh, v_cols in by_vint.items():
                    ctrl_r = sub_fac[v_cols].mean(axis=1).to_numpy(dtype=np.float64)
                    c_sr = _sharpe_ann(ctrl_r)
                    _, c_ir, _, c_bc = ols_factor_alpha(ctrl_r, sub_bm_arr)
                    half = len(ctrl_r) // 2
                    summaries.append(
                        CandidateSummary(
                            candidate_id=f"{v_coh}__CONTROL",
                            cohort=v_coh,
                            family="control",
                            is_control=True,
                            dev_corr=c_sr,
                            dev_bmc=c_ir,
                            dev_corr_h1=_sharpe_ann(ctrl_r[:half]),
                            dev_corr_h2=_sharpe_ann(ctrl_r[half:]),
                            dev_bench_corr=c_bc if math.isfinite(c_bc) else 0.0,
                        )
                    )
            else:
                ctrl_r = sub_fac[avail_cols].mean(axis=1).to_numpy(dtype=np.float64)
                c_sr = _sharpe_ann(ctrl_r)
                _, c_ir, _, c_bc = ols_factor_alpha(ctrl_r, sub_bm_arr)
                half = len(ctrl_r) // 2
                summaries.append(
                    CandidateSummary(
                        candidate_id=f"{coh_tag}__CONTROL",
                        cohort=coh_tag,
                        family="control",
                        is_control=True,
                        dev_corr=c_sr,
                        dev_bmc=c_ir,
                        dev_corr_h1=_sharpe_ann(ctrl_r[:half]),
                        dev_corr_h2=_sharpe_ann(ctrl_r[half:]),
                        dev_bench_corr=c_bc if math.isfinite(c_bc) else 0.0,
                    )
                )

            for col in avail_cols:
                r_dev = sub_fac[col].to_numpy(dtype=np.float64)
                valid_m = np.isfinite(r_dev)
                r_dev_v = r_dev[valid_m]
                bm_dev_v = sub_bm_arr[valid_m]
                if len(r_dev_v) < 36:
                    continue

                sr_dev = _sharpe_ann(r_dev_v)
                _, ir_dev, r2_dev, bcorr_dev, dev_betas = _ols_factor_alpha_full(
                    r_dev_v, bm_dev_v
                )
                if not (math.isfinite(sr_dev) and math.isfinite(ir_dev)):
                    continue

                half = len(r_dev_v) // 2
                sr_h1 = _sharpe_ann(r_dev_v[:half])
                sr_h2 = _sharpe_ann(r_dev_v[half:])

                coh_name = (
                    _vintage_cohort(first_yr_yr[col])
                    if design == "2A_natural_vintage"
                    else coh_tag
                )
                cid = f"{coh_name}__{col}"
                summaries.append(
                    CandidateSummary(
                        candidate_id=cid,
                        cohort=coh_name,
                        family="equity_factor",
                        is_control=False,
                        dev_corr=sr_dev,
                        dev_bmc=ir_dev,
                        dev_corr_h1=sr_h1 if math.isfinite(sr_h1) else 0.0,
                        dev_corr_h2=sr_h2 if math.isfinite(sr_h2) else 0.0,
                        dev_bench_corr=bcorr_dev if math.isfinite(bcorr_dev) else 0.0,
                    )
                )
                cid_to_factor[cid] = col
                dev_n_months[cid] = int(len(r_dev_v))
                dev_ret_for_corr[cid] = fac_dev_all[col].iloc[-36:]

                # Record strictly post-selection OOS outcome for ex-post Simpson / Prop 2
                rec = _build_panel_record(
                    yr=yr,
                    coh_name=coh_name,
                    col=col,
                    sr_dev=sr_dev,
                    ir_dev=ir_dev,
                    r2_dev=r2_dev,
                    bcorr_dev=bcorr_dev,
                    dev_betas=dev_betas,
                    r_oos=fac_oos[col].to_numpy(dtype=np.float64),
                    bm_oos_arr=bm_oos_arr,
                    r_oos36=fac_oos36[col].to_numpy(dtype=np.float64),
                    bm_oos36=bm_oos36,
                )
                if rec is not None:
                    panel_records.append(rec)

        non_ctrl = [c for c in summaries if not c.is_control]
        if len(non_ctrl) < max(k_values):
            continue

        valid_oos_years.append(yr)
        oos_months_all.extend(common_idx[oos_mask].tolist())
        last_summary = summaries[0]

        # Strictly causal ex-ante decisions BEFORE seeing year yr OOS outcomes
        coh_counts = Counter(c.cohort for c in non_ctrl)
        state["cohort_counts_by_year"][str(yr)] = {
            str(k_c): int(v_c) for k_c, v_c in sorted(coh_counts.items())
        }
        cohorts_sufficient = (
            sum(1 for v_c in coh_counts.values() if v_c >= MIN_COHORT_SIZE_ADAPTIVE) >= 2
        )
        use_norm_raw = _eval_causal_lagged_gate(
            hist_raw_s, hist_y, hist_g, min_obs=150, default_during_warmup=False
        )
        use_norm_res = _eval_causal_lagged_gate(
            hist_res_s, hist_y, hist_g, min_obs=150, default_during_warmup=False
        )
        if cohorts_sufficient:
            lam_raw = _eval_causal_shrinkage_lambda(hist_raw_s, hist_y, hist_g)
            lam_res = _eval_causal_shrinkage_lambda(hist_res_s, hist_y, hist_g)
            lam_cs_snr_res = _eval_causal_cs_snr_lambda(hist_years, hist_res_s, hist_y, hist_g)
            zols_alphas, zols_beta_w = _fit_causal_cohort_zols(
                hist_years, hist_res_s, hist_y, hist_g
            )
            use_norm_buf = _eval_causal_buffered_gate(
                hist_years, hist_res_s, hist_y, hist_g, min_obs=150, n_boot=200, seed=seed + yr
            )
        else:
            lam_raw = 1.0
            lam_res = 1.0
            lam_cs_snr_res = 1.0
            zols_alphas, zols_beta_w = {}, 1.0
            use_norm_buf = False

        state["causal_norm_active"]["causal_adaptive_raw"].append(int(use_norm_raw))
        state["causal_norm_active"]["causal_adaptive_res"].append(int(use_norm_res))
        state["causal_norm_active"]["causal_gate_buffered_res"].append(int(use_norm_buf))
        state["causal_lambda_history"]["causal_shrinkage_raw"].append(float(lam_raw))
        state["causal_lambda_history"]["causal_shrinkage_res"].append(float(lam_res))
        state["causal_lambda_history"]["causal_shrinkage_cs_snr_res"].append(float(lam_cs_snr_res))

        corr_lookup = _build_corr_lookup(dev_ret_for_corr)
        _execute_year_selections(
            yr=yr,
            summaries=summaries,
            cid_to_factor=cid_to_factor,
            cid_to_cohort=None,
            dev_n_months=dev_n_months,
            corr_lookup=corr_lookup,
            fac_dev_all=fac_dev_all,
            fac_oos=fac_oos,
            monthly_map=monthly_map,
            k_values=k_values,
            use_norm_raw=use_norm_raw,
            use_norm_res=use_norm_res,
            use_norm_buf=use_norm_buf,
            lam_raw=lam_raw,
            lam_res=lam_res,
            lam_cs_snr_res=lam_cs_snr_res,
            zols_alphas=zols_alphas,
            zols_beta_w=zols_beta_w,
            state=state,
            record_audit=return_selection_audit,
        )

        # Update causal lagged history ONLY AFTER year yr OOS returns have been realized
        if len(coh_counts) >= 2:
            for rec in panel_records:
                if rec["year"] == yr and math.isfinite(rec["oos_ff6_alpha_ann"]):
                    hist_years.append(yr)
                    hist_raw_s.append(float(rec["dev_sharpe"]))
                    hist_res_s.append(float(rec["dev_ff6_ir"]))
                    hist_y.append(float(rec["oos_ff6_alpha_ann"]))
                    hist_g.append(str(rec["cohort"]))

    full_oos_mask = (common_idx.year >= valid_oos_years[0]) & (
        common_idx.year <= valid_oos_years[-1]
    )
    return _finalize_block2_results(
        design=design,
        t0=t0,
        oos_years=valid_oos_years,
        oos_months_all=oos_months_all,
        fac=fac,
        bm=bm,
        full_oos_fac=fac.loc[full_oos_mask],
        panel_records=panel_records,
        state=state,
        pitch_share_by_year=None,
        both_large_years=None,
        n_excluded_unpublished_lookahead=None,
        strict_pit=strict_pit,
        require_published_before_rebal=use_pub_filter,
        k_values=k_values,
        n_boot=n_boot,
        seed=seed,
        last_summary=last_summary,
        return_selection_audit=return_selection_audit,
    )


def _compute_realized_oos_diversification(
    full_oos_fac: pd.DataFrame,
    selected_weights_history: dict[int, dict[str, list[dict[str, float]]]],
    k_values: tuple[int, ...],
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]]]:
    """Compute realized OOS correlation N_eff and Meucci (2009) PCA ENB per (K, rule)."""
    min_p = 24 if len(full_oos_fac) >= 48 else 12
    oos_cov_df = full_oos_fac.cov(min_periods=min_p)
    oos_corr_df = full_oos_fac.corr(min_periods=min_p)

    mean_neff: dict[int, dict[str, float]] = {k: {} for k in k_values}
    mean_enb: dict[int, dict[str, float]] = {k: {} for k in k_values}

    for k in k_values:
        for rule in ALL_EVAL_RULES:
            neff_vals: list[float] = []
            enb_vals: list[float] = []
            for w_yr in selected_weights_history[k][rule]:
                fns = [
                    fn
                    for fn, wt in w_yr.items()
                    if wt > 1e-12
                    and fn in oos_cov_df.index
                    and pd.notna(oos_cov_df.loc[fn, fn])
                    and float(oos_cov_df.loc[fn, fn]) > 1e-18
                ]
                if not fns:
                    continue
                w_vec = np.asarray([w_yr[fn] for fn in fns], dtype=np.float64)
                w_vec = w_vec / float(np.sum(w_vec))
                r_mat = oos_corr_df.loc[fns, fns].to_numpy(dtype=np.float64)
                r_mat = np.nan_to_num(r_mat, nan=0.0)
                np.fill_diagonal(r_mat, 1.0)
                cov_mat = oos_cov_df.loc[fns, fns].to_numpy(dtype=np.float64)
                cov_mat = np.nan_to_num(cov_mat, nan=0.0)
                neff_vals.append(effective_number_of_bets(r_mat, weights=w_vec)["n_eff_bets"])
                enb_vals.append(meucci_pca_enb(cov_mat, weights=w_vec))
            mean_neff[k][rule] = float(np.mean(neff_vals)) if neff_vals else float("nan")
            mean_enb[k][rule] = float(np.mean(enb_vals)) if enb_vals else float("nan")
    return mean_neff, mean_enb


def _finalize_block2_results(
    *,
    design: str,
    t0: float,
    oos_years: list[int],
    oos_months_all: list[pd.Timestamp],
    fac: pd.DataFrame,
    bm: pd.DataFrame,
    full_oos_fac: pd.DataFrame,
    panel_records: list[dict[str, Any]],
    state: dict[str, Any],
    pitch_share_by_year: dict[str, float] | None,
    both_large_years: set[int] | None,
    n_excluded_unpublished_lookahead: int | None,
    strict_pit: bool,
    require_published_before_rebal: bool,
    k_values: tuple[int, ...],
    n_boot: int,
    seed: int,
    last_summary: CandidateSummary | None,
    return_selection_audit: bool = False,
) -> dict[str, Any]:
    """Shared statistical & economic aggregation for all Block 2 designs (DRY)."""
    panel_df = pd.DataFrame(panel_records)
    simpson_alpha = simpson_covariance_decomposition(
        panel_df["dev_ff6_ir"].to_numpy(),
        panel_df["oos_ff6_alpha_ann"].to_numpy(),
        panel_df["cohort"].to_numpy(),
    )
    simpson_sharpe_to_alpha = simpson_covariance_decomposition(
        panel_df["dev_sharpe"].to_numpy(),
        panel_df["oos_ff6_alpha_ann"].to_numpy(),
        panel_df["cohort"].to_numpy(),
    )
    simpson_sharpe_to_ret = simpson_covariance_decomposition(
        panel_df["dev_sharpe"].to_numpy(),
        panel_df["oos_mean_ann"].to_numpy(),
        panel_df["cohort"].to_numpy(),
    )

    # Calendar-year-demeaned Simpson decompositions (removes macro regime confounding)
    df_alpha_valid = panel_df.dropna(subset=["dev_ff6_ir", "oos_ff6_alpha_ann"]).copy()
    s_ir_yd = df_alpha_valid["dev_ff6_ir"] - df_alpha_valid.groupby("year")["dev_ff6_ir"].transform(
        "mean"
    )
    y_a_yd = df_alpha_valid["oos_ff6_alpha_ann"] - df_alpha_valid.groupby("year")[
        "oos_ff6_alpha_ann"
    ].transform("mean")
    simpson_alpha_year_demeaned = simpson_covariance_decomposition(
        s_ir_yd.to_numpy(dtype=np.float64),
        y_a_yd.to_numpy(dtype=np.float64),
        df_alpha_valid["cohort"].to_numpy(),
    )
    s_sr_yd = df_alpha_valid["dev_sharpe"] - df_alpha_valid.groupby("year")["dev_sharpe"].transform(
        "mean"
    )
    simpson_sharpe_year_demeaned = simpson_covariance_decomposition(
        s_sr_yd.to_numpy(dtype=np.float64),
        y_a_yd.to_numpy(dtype=np.float64),
        df_alpha_valid["cohort"].to_numpy(),
    )

    years_unique = np.asarray(oos_years)

    def _year_simpson_diff(yr_sample: np.ndarray, x_col: str, y_col: str) -> float:
        parts = [panel_df.loc[panel_df["year"] == int(y)] for y in yr_sample]
        sub = pd.concat(parts, ignore_index=True)
        dec = simpson_covariance_decomposition(
            sub[x_col].to_numpy(), sub[y_col].to_numpy(), sub["cohort"].to_numpy()
        )
        return float(dec["within_minus_pooled_spearman"])  # type: ignore[arg-type]

    ci_simpson_alpha = time_block_bootstrap_ci(
        years_unique,
        lambda ys: _year_simpson_diff(ys, "dev_ff6_ir", "oos_ff6_alpha_ann"),
        mean_block_len=4.0,
        n_boot=min(n_boot, 1000),
        seed=seed,
    )
    ci_simpson_sharpe = time_block_bootstrap_ci(
        years_unique,
        lambda ys: _year_simpson_diff(ys, "dev_sharpe", "oos_ff6_alpha_ann"),
        mean_block_len=4.0,
        n_boot=min(n_boot, 1000),
        seed=seed + 1,
    )

    bm_oos_full = bm.loc[oos_months_all].to_numpy(dtype=np.float64)
    port_returns = state["port_returns"]
    port_turnovers = state["port_turnovers"]
    port_causal_vt_returns = state["port_causal_vt_returns"]
    port_drag_mults = state["port_drag_mults"]
    neff_history = state["neff_history"]
    monthly_rebal_history = state["monthly_rebal_history"]
    missing_selected_factor_months = state["missing_selected_factor_months"]
    causal_norm_active = state["causal_norm_active"]
    causal_lambda_history = state["causal_lambda_history"]
    cohort_weight_history = state["cohort_weight_history"]

    realized_oos_neff, realized_oos_enb = _compute_realized_oos_diversification(
        full_oos_fac, state["selected_weights_history"], k_values
    )

    # Empirical cross-sectional std of annualized Sharpe ratios + effective trials across factor zoo
    fac_valid_cols = [
        c for c in full_oos_fac.columns if int(full_oos_fac[c].notna().sum()) >= 24
    ]
    fac_srs = [
        _sharpe_ann(full_oos_fac[c].to_numpy(dtype=np.float64)) for c in fac_valid_cols
    ]
    fac_srs_clean = np.asarray([x for x in fac_srs if math.isfinite(x)], dtype=np.float64)
    t_months = max(len(oos_months_all), 12)
    null_sr_std_ann = math.sqrt(12.0 / float(max(t_months - 1, 1)))
    empirical_trial_sr_std = (
        max(float(np.std(fac_srs_clean, ddof=1)), null_sr_std_ann)
        if len(fac_srs_clean) >= 5
        else null_sr_std_ann
    )
    if len(fac_valid_cols) >= 2:
        eff_fac_info = effective_independent_trials(
            full_oos_fac[fac_valid_cols].to_numpy(dtype=np.float64),
            is_corr_matrix=False,
            min_periods=12,
        )
        n_eff_factor_trials = float(eff_fac_info["n_eff_trials"])
    else:
        n_eff_factor_trials = float(max(fac.shape[1], 1))
        eff_fac_info = {
            "n_nominal_trials": float(max(fac.shape[1], 1)),
            "n_eff_trials": n_eff_factor_trials,
            "n_eff_trials_int": float(max(1, int(round(n_eff_factor_trials)))),
            "mean_offdiag_corr": 0.0,
            "mean_abs_offdiag_corr": 0.0,
            "top_eigenvalue_share": 1.0,
        }

    # Full search space: N_factors * N_frozen_rules * N_k_grid (conservative upper bound)
    n_trials_strict = int(fac.shape[1]) * len(ALL_SELECTION_RULES) * max(len(k_values), 1)

    # Build full selector-grid monthly Net@15bps matrix (T, N_k * N_rules) for selector PBO & DSR
    all_selector_cols: list[np.ndarray] = []
    active_selector_cols: list[np.ndarray] = []
    all_selector_srs: list[float] = []
    for k in k_values:
        for rule in ALL_EVAL_RULES:
            r_n15 = np.asarray(state["port_net15_hist"][k][rule], dtype=np.float64)
            all_selector_cols.append(r_n15)
            if rule != "equal_all":
                active_selector_cols.append(r_n15)
            sr_v = _sharpe_ann(r_n15)
            if math.isfinite(sr_v):
                all_selector_srs.append(sr_v)
    all_selector_mat = np.column_stack(all_selector_cols)
    active_selector_mat = np.column_stack(active_selector_cols)
    n_selector_trials = int(all_selector_mat.shape[1])
    selector_sr_std = (
        max(float(np.std(np.asarray(all_selector_srs, dtype=np.float64), ddof=1)), null_sr_std_ann)
        if len(all_selector_srs) >= 3
        else null_sr_std_ann
    )
    try:
        eff_sel_info = effective_independent_trials(
            all_selector_mat, is_corr_matrix=False, min_periods=12
        )
        n_eff_selector_trials = float(eff_sel_info["n_eff_trials"])
    except ValueError:
        n_eff_selector_trials = 1.0

    selector_cscv_pbo: dict[str, Any] | None = None
    selector_cscv_pbo_active_only: dict[str, Any] | None = None
    if all_selector_mat.shape[0] >= 48 and all_selector_mat.shape[1] >= 2:
        unpurged_sel_pbo = cscv_pbo(
            all_selector_mat, n_splits=12, purge_gap=0, max_combinations=924, seed=seed
        )
        purged_sel_pbo = purged_cscv_pbo(
            all_selector_mat, n_splits=12, purge_gap=1, max_combinations=924, seed=seed
        )
        selector_cscv_pbo = {
            **unpurged_sel_pbo,
            "n_selector_strategies": n_selector_trials,
            "n_eff_selector_trials": n_eff_selector_trials,
            "selector_sr_std_ann": selector_sr_std,
            "unpurged": unpurged_sel_pbo,
            "purged_1m": purged_sel_pbo,
        }
        if active_selector_mat.shape[1] >= 2:
            unpurged_act_pbo = cscv_pbo(
                active_selector_mat, n_splits=12, purge_gap=0, max_combinations=924, seed=seed
            )
            purged_act_pbo = purged_cscv_pbo(
                active_selector_mat, n_splits=12, purge_gap=1, max_combinations=924, seed=seed
            )
            selector_cscv_pbo_active_only = {
                **unpurged_act_pbo,
                "n_active_selector_strategies": int(active_selector_mat.shape[1]),
                "unpurged": unpurged_act_pbo,
                "purged_1m": purged_act_pbo,
            }

    prop3_oracle_alpha = optimal_cohort_shrinkage_lambda(
        panel_df["dev_ff6_ir"].to_numpy(),
        panel_df["oos_ff6_alpha_ann"].to_numpy(),
        panel_df["cohort"].to_numpy(),
    )
    prop3_oracle_sharpe = optimal_cohort_shrinkage_lambda(
        panel_df["dev_sharpe"].to_numpy(),
        panel_df["oos_ff6_alpha_ann"].to_numpy(),
        panel_df["cohort"].to_numpy(),
    )

    oos_month_years = np.asarray([m.year for m in oos_months_all], dtype=np.int64)
    active_2c_mask = oos_month_years <= 2016
    both_large_mask = (
        np.asarray([int(y) in both_large_years for y in oos_month_years], dtype=bool)
        if both_large_years is not None
        else None
    )

    selector_summaries: dict[str, Any] = {}
    for k in k_values:
        k_out: dict[str, Any] = {}
        series_map: dict[str, np.ndarray] = {}
        series_map_net15: dict[str, np.ndarray] = {}
        series_map_net200: dict[str, np.ndarray] = {}
        series_map_vm_net200: dict[str, np.ndarray] = {}
        series_map_vm_net100: dict[str, np.ndarray] = {}
        series_map_cvt_net200: dict[str, np.ndarray] = {}
        series_map_cvt_net100: dict[str, np.ndarray] = {}
        series_map_td_net200: dict[str, np.ndarray] = {}
        series_map_nmv10_200: dict[str, np.ndarray] = {}
        series_map_nmv10_300: dict[str, np.ndarray] = {}

        for rule in ALL_EVAL_RULES:
            r_arr = np.asarray(port_returns[k][rule], dtype=np.float64)
            to_arr = np.asarray(port_turnovers[k][rule], dtype=np.float64)
            r_net15 = np.asarray(state["port_net15_hist"][k][rule], dtype=np.float64)
            r_cvt_base = np.asarray(port_causal_vt_returns[k][rule], dtype=np.float64)
            scales_arr = np.asarray(state["port_causal_scales"][k][rule], dtype=np.float64)
            mshare_arr = np.asarray(state["port_monthly_shares"][k][rule], dtype=np.float64)
            drag_mult_arr = np.asarray(port_drag_mults[k][rule], dtype=np.float64)
            series_map[rule] = r_arr
            series_map_net15[rule] = r_net15

            cost_sweep = {
                f"{int(bps)}bps": portfolio_metrics(
                    r_arr, turnover=to_arr, cost_bps=bps, periods_per_year=12
                )
                for bps in COST_BPS_GRID
            }

            # Raw (unscaled) all-in drag stress grid
            impl_stress: dict[str, Any] = {}
            for drag_bps in ANNUAL_FRICTION_DRAG_BPS:
                r_stressed = r_net15 - (drag_bps / 10_000.0) / 12.0
                pm_st = portfolio_metrics(
                    r_stressed, turnover=None, cost_bps=0.0, periods_per_year=12
                )
                dsr_st = deflated_sharpe_ratio(
                    r_stressed,
                    n_trials=n_trials_strict,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                impl_stress[f"{int(drag_bps)}bps_yr"] = {
                    **pm_st,
                    "annual_drag_bps": float(drag_bps),
                    "dsr_strict": dsr_st,
                }
            series_map_net200[rule] = r_net15 - (200.0 / 10_000.0) / 12.0

            # Full-sample ex-post vol-matched stress (kept for backward compatibility)
            r_vm_base = _scale_to_target_vol(r_net15, TARGET_ANN_VOL)
            vol_matched_stress: dict[str, Any] = {}
            for drag_bps in ANNUAL_FRICTION_DRAG_BPS:
                r_vm = r_vm_base - (drag_bps / 10_000.0) / 12.0
                pm_vm = portfolio_metrics(r_vm, turnover=None, cost_bps=0.0, periods_per_year=12)
                dsr_vm = deflated_sharpe_ratio(
                    r_vm,
                    n_trials=n_trials_strict,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                vol_matched_stress[f"{int(drag_bps)}bps_yr"] = {
                    **pm_vm,
                    "annual_drag_bps": float(drag_bps),
                    "target_ann_vol": TARGET_ANN_VOL,
                    "dsr_strict": dsr_vm,
                }
            series_map_vm_net200[rule] = r_vm_base - (200.0 / 10_000.0) / 12.0
            series_map_vm_net100[rule] = r_vm_base - (100.0 / 10_000.0) / 12.0

            # Strictly causal annual pre-rebalance 36m vol-targeted stress (0-400 bps/yr)
            causal_vt_stress: dict[str, Any] = {}
            turnover_diff_stress: dict[str, Any] = {}
            nmv10_netting_stress: dict[str, Any] = {}
            n_trials_strict_all = int(fac.shape[1]) * len(ALL_EVAL_RULES) * len(k_values)
            mean_drag_mult = float(np.mean(drag_mult_arr)) if drag_mult_arr.size > 0 else 1.0
            for drag_bps in ANNUAL_FRICTION_DRAG_BPS:
                r_cvt = r_cvt_base - (drag_bps / 10_000.0) / 12.0
                pm_cvt = portfolio_metrics(r_cvt, turnover=None, cost_bps=0.0, periods_per_year=12)
                dsr_cvt_strict = deflated_sharpe_ratio(
                    r_cvt,
                    n_trials=n_trials_strict,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_cvt_strict_all = deflated_sharpe_ratio(
                    r_cvt,
                    n_trials=n_trials_strict_all,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_cvt_eff = deflated_sharpe_ratio(
                    r_cvt,
                    n_trials=n_eff_factor_trials,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_cvt_sg = deflated_sharpe_ratio(
                    r_cvt,
                    n_trials=n_selector_trials,
                    periods_per_year=12,
                    trial_sr_std=selector_sr_std,
                )
                dsr_cvt_n1 = deflated_sharpe_ratio(r_cvt, n_trials=1, periods_per_year=12)
                causal_vt_stress[f"{int(drag_bps)}bps_yr"] = {
                    **pm_cvt,
                    "annual_drag_bps": float(drag_bps),
                    "target_ann_vol": TARGET_ANN_VOL,
                    "dsr_strict": dsr_cvt_strict,
                    "dsr_strict_all": dsr_cvt_strict_all,
                    "dsr_strict_all19": dsr_cvt_strict_all,
                    "dsr_effective_trials": dsr_cvt_eff,
                    "dsr_selector_grid": dsr_cvt_sg,
                    "dsr_n1": dsr_cvt_n1,
                }

                # Turnover-differentiated drag: scales drag by (0.5 + 1.0 * monthly_share)
                r_td = r_cvt_base - ((drag_bps * drag_mult_arr) / 10_000.0) / 12.0
                pm_td = portfolio_metrics(r_td, turnover=None, cost_bps=0.0, periods_per_year=12)
                dsr_td_strict = deflated_sharpe_ratio(
                    r_td,
                    n_trials=n_trials_strict,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_td_strict_all = deflated_sharpe_ratio(
                    r_td,
                    n_trials=n_trials_strict_all,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_td_eff = deflated_sharpe_ratio(
                    r_td,
                    n_trials=n_eff_factor_trials,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_td_sg = deflated_sharpe_ratio(
                    r_td,
                    n_trials=n_selector_trials,
                    periods_per_year=12,
                    trial_sr_std=selector_sr_std,
                )
                dsr_td_n1 = deflated_sharpe_ratio(r_td, n_trials=1, periods_per_year=12)
                turnover_diff_stress[f"{int(drag_bps)}bps_yr"] = {
                    **pm_td,
                    "base_annual_drag_bps": float(drag_bps),
                    "mean_drag_multiplier": mean_drag_mult,
                    "effective_annual_drag_bps": float(drag_bps * mean_drag_mult),
                    "target_ann_vol": TARGET_ANN_VOL,
                    "dsr_strict": dsr_td_strict,
                    "dsr_strict_all": dsr_td_strict_all,
                    "dsr_strict_all19": dsr_td_strict_all,
                    "dsr_effective_trials": dsr_td_eff,
                    "dsr_selector_grid": dsr_td_sg,
                    "dsr_n1": dsr_td_n1,
                }

            # Realistic 10:1 Novy-Marx & Velikov (2016) + causal leverage + 1/N netting stress
            netting_mult = EQUAL_ALL_NETTING_MULT if rule == "equal_all" else 1.0
            for ann_bps in NMV10_ANNUAL_BASE_BPS:
                mo_bps = 10.0 * ann_bps
                ann_drag_series = (
                    scales_arr
                    * netting_mult
                    * (ann_bps * (1.0 - mshare_arr) + mo_bps * mshare_arr)
                )
                r_nmv = r_cvt_base - (ann_drag_series / 10_000.0) / 12.0
                pm_nmv = portfolio_metrics(r_nmv, turnover=None, cost_bps=0.0, periods_per_year=12)
                dsr_nmv_strict = deflated_sharpe_ratio(
                    r_nmv,
                    n_trials=n_trials_strict,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_nmv_strict_all = deflated_sharpe_ratio(
                    r_nmv,
                    n_trials=n_trials_strict_all,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_nmv_eff = deflated_sharpe_ratio(
                    r_nmv,
                    n_trials=n_eff_factor_trials,
                    periods_per_year=12,
                    trial_sr_std=empirical_trial_sr_std,
                )
                dsr_nmv_sg = deflated_sharpe_ratio(
                    r_nmv,
                    n_trials=n_selector_trials,
                    periods_per_year=12,
                    trial_sr_std=selector_sr_std,
                )
                dsr_nmv_n1 = deflated_sharpe_ratio(r_nmv, n_trials=1, periods_per_year=12)
                nmv10_netting_stress[f"{int(mo_bps)}bps_mo"] = {
                    **pm_nmv,
                    "annual_signal_unlevered_bps": float(ann_bps),
                    "monthly_signal_unlevered_bps": float(mo_bps),
                    "netting_multiplier": float(netting_mult),
                    "mean_effective_annual_drag_bps": float(np.mean(ann_drag_series)),
                    "target_ann_vol": TARGET_ANN_VOL,
                    "dsr_strict": dsr_nmv_strict,
                    "dsr_strict_all": dsr_nmv_strict_all,
                    "dsr_effective_trials": dsr_nmv_eff,
                    "dsr_selector_grid": dsr_nmv_sg,
                    "dsr_n1": dsr_nmv_n1,
                }
                if int(mo_bps) == 200:
                    series_map_nmv10_200[rule] = r_nmv
                elif int(mo_bps) == 300:
                    series_map_nmv10_300[rule] = r_nmv
            series_map_cvt_net200[rule] = r_cvt_base - (200.0 / 10_000.0) / 12.0
            series_map_cvt_net100[rule] = r_cvt_base - (100.0 / 10_000.0) / 12.0
            series_map_td_net200[rule] = r_cvt_base - ((200.0 * drag_mult_arr) / 10_000.0) / 12.0

            # Break-even annualized all-in borrow+impact drag (bps/yr) on top of 15 bps meta-cost
            ann_mean_net15 = float(np.mean(r_net15) * 12.0)
            ann_vol_net15 = float(np.std(r_net15, ddof=1) * math.sqrt(12.0))
            breakeven_drag_bps_yr = ann_mean_net15 * 10_000.0
            breakeven_drag_sr05_bps_yr = (ann_mean_net15 - 0.5 * ann_vol_net15) * 10_000.0
            breakeven_vm_drag_bps_yr = float(np.mean(r_vm_base) * 12.0 * 10_000.0)
            breakeven_cvt_drag_bps_yr = float(np.mean(r_cvt_base) * 12.0 * 10_000.0)

            mean_to = float(np.mean(to_arr))
            breakeven_bps = (
                float((np.mean(r_arr) / mean_to) * 10_000.0) if mean_to > 1e-12 else float("nan")
            )
            ff6_alpha, ff6_ir, ff6_r2, _ = ols_factor_alpha(r_arr, bm_oos_full)

            sr_ci = time_block_bootstrap_ci(
                r_arr,
                _sharpe_ann,
                mean_block_len=6.0,
                n_boot=n_boot,
                seed=seed + 10,
            )
            dsr = deflated_sharpe_ratio(r_arr, n_trials=int(fac.shape[1]), periods_per_year=12)
            dsr_eff = deflated_sharpe_ratio(
                r_net15,
                n_trials=n_eff_factor_trials,
                periods_per_year=12,
                trial_sr_std=empirical_trial_sr_std,
            )
            dsr_sel_grid = deflated_sharpe_ratio(
                r_net15,
                n_trials=n_selector_trials,
                periods_per_year=12,
                trial_sr_std=selector_sr_std,
            )
            dsr_sel_grid_eff = deflated_sharpe_ratio(
                r_net15,
                n_trials=n_eff_selector_trials,
                periods_per_year=12,
                trial_sr_std=selector_sr_std,
            )
            dsr_strict_net200 = impl_stress["200bps_yr"]["dsr_strict"]
            lo_net15 = lo_autocorr_sharpe(r_net15, periods_per_year=12)
            lo_cvt_net200 = lo_autocorr_sharpe(series_map_cvt_net200[rule], periods_per_year=12)

            m_hist = monthly_rebal_history[k][rule]
            mean_monthly_share = float(np.mean(m_hist)) if m_hist else float("nan")
            to_const_arr = np.asarray(state["port_turnovers_const_w"][k][rule], dtype=np.float64)
            ann_to_annual = float(np.mean(to_arr) * 12.0)
            ann_to_monthly_cw = float(np.mean(to_const_arr) * 12.0)
            scale_vals = list(state["causal_vol_scales"][k][rule].values())
            mean_causal_lev = float(np.mean(scale_vals)) if scale_vals else 1.0
            mean_neff_dev = float(np.mean(neff_history[k][rule]))
            n_miss = int(missing_selected_factor_months[k][rule])

            entry: dict[str, Any] = {
                "n_months": int(len(r_arr)),
                "is_post_audit_causal_extension": rule in CAUSAL_EXTENSION_RULES,
                "gross": cost_sweep["0bps"],
                "cost_sweep": cost_sweep,
                "implementation_stress": impl_stress,
                "vol_matched_stress": vol_matched_stress,
                "causal_vol_targeted_stress": causal_vt_stress,
                "causal_vol_matched_stress": causal_vt_stress,
                "turnover_differentiated_stress": turnover_diff_stress,
                "turnover_weighted_stress": turnover_diff_stress,
                "nmv10_netting_stress": nmv10_netting_stress,
                "mean_causal_leverage": mean_causal_lev,
                "mean_drag_multiplier": mean_drag_mult,
                "mean_turnover_drag_multiplier": mean_drag_mult,
                "ann_turnover_annual_rebal": ann_to_annual,
                "ann_turnover_monthly_const_weight": ann_to_monthly_cw,
                "breakeven_cost_bps": breakeven_bps,
                "breakeven_annual_drag_bps": breakeven_drag_bps_yr,
                "breakeven_annual_drag_sr05_bps": breakeven_drag_sr05_bps_yr,
                "breakeven_vol_matched_drag_bps": breakeven_vm_drag_bps_yr,
                "breakeven_causal_vt_drag_bps": breakeven_cvt_drag_bps_yr,
                "ff6_alpha_ann": ff6_alpha,
                "ff6_ir": ff6_ir,
                "ff6_r2": ff6_r2,
                "mean_n_eff_bets": mean_neff_dev,
                "mean_n_eff_bets_dev": mean_neff_dev,
                "mean_realized_oos_neff": realized_oos_neff[k][rule],
                "mean_n_eff_bets_oos": realized_oos_neff[k][rule],
                "mean_realized_oos_meucci_enb": realized_oos_enb[k][rule],
                "mean_meucci_enb_oos": realized_oos_enb[k][rule],
                "mean_monthly_rebal_signal_share": mean_monthly_share,
                "missing_selected_factor_months": n_miss,
                "n_missing_selected_factor_months": n_miss,
                "sharpe_block_bootstrap_ci": sr_ci,
                "lo_sharpe_net15": lo_net15,
                "lo_sharpe_causal_vt_net200": lo_cvt_net200,
                "dsr": dsr,
                "dsr_effective_trials": dsr_eff,
                "dsr_eff_trials": dsr_eff,
                "dsr_selector_grid": dsr_sel_grid,
                "dsr_selector_grid_effective": dsr_sel_grid_eff,
                "dsr_strict_net200": dsr_strict_net200,
                "dsr_strict_meta": {
                    "n_trials_strict": n_trials_strict,
                    "n_eff_factor_trials": n_eff_factor_trials,
                    "n_selector_trials": n_selector_trials,
                    "n_eff_selector_trials": n_eff_selector_trials,
                    "empirical_trial_sr_std_ann": empirical_trial_sr_std,
                    "selector_sr_std_ann": selector_sr_std,
                },
            }
            if rule in causal_norm_active:
                entry["n_years_norm_active"] = int(sum(causal_norm_active[rule]))
                entry["n_years_total"] = int(len(causal_norm_active[rule]))
            if rule in causal_lambda_history:
                lams = causal_lambda_history[rule]
                mean_lam = float(np.mean(lams)) if lams else float("nan")
                lam_by_yr = {
                    str(y): round(float(lv), 4) for y, lv in zip(oos_years, lams, strict=True)
                }
                entry["mean_lambda"] = mean_lam
                entry["mean_causal_lambda"] = mean_lam
                entry["min_causal_lambda"] = float(np.min(lams)) if lams else float("nan")
                entry["max_causal_lambda"] = float(np.max(lams)) if lams else float("nan")
                entry["lambda_by_year"] = lam_by_yr
                entry["causal_lambda_by_year"] = lam_by_yr
            if cohort_weight_history is not None:
                entry["mean_cohort_weights"] = {
                    coh: float(np.mean(vals))
                    for coh, vals in cohort_weight_history[k][rule].items()
                }
                if int(active_2c_mask.sum()) >= 24:
                    entry["active_overlap_2000_2016_sharpe"] = _sharpe_ann(
                        r_net15[active_2c_mask]
                    )
                if both_large_mask is not None and int(both_large_mask.sum()) >= 24:
                    entry["active_overlap_both_large_sharpe"] = _sharpe_ann(
                        r_net15[both_large_mask]
                    )
            k_out[rule] = entry

        k_mat = np.column_stack([series_map_net15[r] for r in ALL_EVAL_RULES])
        k_mat_active = np.column_stack(
            [series_map_net15[r] for r in ALL_EVAL_RULES if r != "equal_all"]
        )
        k_mat_frozen = np.column_stack([series_map_net15[r] for r in ALL_SELECTION_RULES])
        k_pbo = (
            {
                "unpurged": cscv_pbo(
                    k_mat, n_splits=12, purge_gap=0, max_combinations=924, seed=seed
                ),
                "purged_1m": purged_cscv_pbo(
                    k_mat, n_splits=12, purge_gap=1, max_combinations=924, seed=seed
                ),
            }
            if k_mat.shape[0] >= 48
            else None
        )
        k_pbo_active = (
            {
                "unpurged": cscv_pbo(
                    k_mat_active, n_splits=12, purge_gap=0, max_combinations=924, seed=seed
                ),
                "purged_1m": purged_cscv_pbo(
                    k_mat_active, n_splits=12, purge_gap=1, max_combinations=924, seed=seed
                ),
            }
            if k_mat_active.shape[0] >= 48
            else None
        )
        k_pbo_frozen = (
            {
                "unpurged": cscv_pbo(
                    k_mat_frozen, n_splits=12, purge_gap=0, max_combinations=924, seed=seed
                ),
                "purged_1m": purged_cscv_pbo(
                    k_mat_frozen, n_splits=12, purge_gap=1, max_combinations=924, seed=seed
                ),
            }
            if k_mat_frozen.shape[0] >= 48
            else None
        )

        k_out["_tests"] = {
            "selector_cscv_pbo": k_pbo,
            "selector_cscv_pbo_active_only": k_pbo_active,
            "selector_cscv_pbo_frozen12": k_pbo_frozen,
            "ledoit_wolf_proposed_vs_naive_pooled_bmc": ledoit_wolf_sharpe_test(
                series_map["proposed_full"],
                series_map["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_naive_pooled_corr": ledoit_wolf_sharpe_test(
                series_map["proposed_full"],
                series_map["naive_pooled_corr"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all": ledoit_wolf_sharpe_test(
                series_map["proposed_full"],
                series_map["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_cohort_zscore_vs_naive_pooled_bmc": ledoit_wolf_sharpe_test(
                series_map["cohort_zscore_corr"],
                series_map["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_ablation_bmc_vs_naive_pooled_bmc": ledoit_wolf_sharpe_test(
                series_map["ablation_use_bmc"],
                series_map["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_net200": ledoit_wolf_sharpe_test(
                series_map_net200["proposed_full"],
                series_map_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_naive_bmc_net200": ledoit_wolf_sharpe_test(
                series_map_net200["proposed_full"],
                series_map_net200["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_volmatched_net200": ledoit_wolf_sharpe_test(
                series_map_vm_net200["proposed_full"],
                series_map_vm_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_netting_half_drag": ledoit_wolf_sharpe_test(
                series_map_vm_net200["proposed_full"],
                series_map_vm_net100["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_naive_bmc_volmatched_net200": ledoit_wolf_sharpe_test(
                series_map_vm_net200["proposed_full"],
                series_map_vm_net200["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_causal_vt_net200": ledoit_wolf_sharpe_test(
                series_map_cvt_net200["proposed_full"],
                series_map_cvt_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_causal_vm_net200": ledoit_wolf_sharpe_test(
                series_map_cvt_net200["proposed_full"],
                series_map_cvt_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_causal_vm_netting_half_drag": (
                ledoit_wolf_sharpe_test(
                    series_map_cvt_net200["proposed_full"],
                    series_map_cvt_net100["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_proposed_vs_naive_bmc_causal_vm_net200": ledoit_wolf_sharpe_test(
                series_map_cvt_net200["proposed_full"],
                series_map_cvt_net200["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_turnover_diff_net200": ledoit_wolf_sharpe_test(
                series_map_td_net200["proposed_full"],
                series_map_td_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_proposed_vs_equal_all_turnover_weighted_net200": ledoit_wolf_sharpe_test(
                series_map_td_net200["proposed_full"],
                series_map_td_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_equal_all": ledoit_wolf_sharpe_test(
                series_map_net15["causal_shrinkage_res"],
                series_map_net15["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_hier_bayes_res_vs_equal_all": ledoit_wolf_sharpe_test(
                series_map_net15["hier_bayes_res"],
                series_map_net15["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_naive_pooled_bmc": ledoit_wolf_sharpe_test(
                series_map_net15["causal_shrinkage_res"],
                series_map_net15["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_hier_bayes_res": ledoit_wolf_sharpe_test(
                series_map_net15["causal_shrinkage_res"],
                series_map_net15["hier_bayes_res"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_equal_all_causal_vt_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_cvt_net200["causal_shrinkage_res"],
                    series_map_cvt_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_equal_all_turnover_diff_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_td_net200["causal_shrinkage_res"],
                    series_map_td_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            # Unbundled factorial Ledoit-Wolf tests (isolating H5 clustering vs Prop. 3 vs EB)
            "ledoit_wolf_naive_res_cluster_vs_naive_pooled_bmc": ledoit_wolf_sharpe_test(
                series_map_net15["naive_pooled_res_cluster"],
                series_map_net15["naive_pooled_bmc"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_naive_res_cluster": ledoit_wolf_sharpe_test(
                series_map_net15["causal_shrinkage_res"],
                series_map_net15["naive_pooled_res_cluster"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_naive_res_cluster": (
                ledoit_wolf_sharpe_test(
                    series_map_net15["causal_shrinkage_cs_snr_res"],
                    series_map_net15["naive_pooled_res_cluster"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_centered_res_cluster": (
                ledoit_wolf_sharpe_test(
                    series_map_net15["causal_shrinkage_cs_snr_res"],
                    series_map_net15["centered_res_cluster"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_cohort_zols_res_vs_naive_res_cluster": ledoit_wolf_sharpe_test(
                series_map_net15["causal_cohort_zols_res"],
                series_map_net15["naive_pooled_res_cluster"],
                periods_per_year=12,
            ),
            "ledoit_wolf_hier_bayes_res_vs_naive_res_cluster": ledoit_wolf_sharpe_test(
                series_map_net15["hier_bayes_res"],
                series_map_net15["naive_pooled_res_cluster"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_hier_bayes_res": (
                ledoit_wolf_sharpe_test(
                    series_map_net15["causal_shrinkage_cs_snr_res"],
                    series_map_net15["hier_bayes_res"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_cohort_zols_res_vs_hier_bayes_res": ledoit_wolf_sharpe_test(
                series_map_net15["causal_cohort_zols_res"],
                series_map_net15["hier_bayes_res"],
                periods_per_year=12,
            ),
            "ledoit_wolf_hier_bayes_res_vs_equal_all_causal_vt_net200": ledoit_wolf_sharpe_test(
                series_map_cvt_net200["hier_bayes_res"],
                series_map_cvt_net200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_hier_bayes_res_vs_equal_all_turnover_diff_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_td_net200["hier_bayes_res"],
                    series_map_td_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_naive_res_cluster_vs_equal_all_turnover_diff_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_td_net200["naive_pooled_res_cluster"],
                    series_map_td_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_equal_all_turnover_diff_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_td_net200["causal_shrinkage_cs_snr_res"],
                    series_map_td_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_cohort_zols_res_vs_equal_all_turnover_diff_net200": (
                ledoit_wolf_sharpe_test(
                    series_map_td_net200["causal_cohort_zols_res"],
                    series_map_td_net200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_hier_bayes_res_vs_equal_all_nmv10_200": ledoit_wolf_sharpe_test(
                series_map_nmv10_200["hier_bayes_res"],
                series_map_nmv10_200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_res_vs_equal_all_nmv10_200": ledoit_wolf_sharpe_test(
                series_map_nmv10_200["causal_shrinkage_res"],
                series_map_nmv10_200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_equal_all_nmv10_200": (
                ledoit_wolf_sharpe_test(
                    series_map_nmv10_200["causal_shrinkage_cs_snr_res"],
                    series_map_nmv10_200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_causal_cohort_zols_res_vs_equal_all_nmv10_200": (
                ledoit_wolf_sharpe_test(
                    series_map_nmv10_200["causal_cohort_zols_res"],
                    series_map_nmv10_200["equal_all"],
                    periods_per_year=12,
                )
            ),
            "ledoit_wolf_naive_res_cluster_vs_equal_all_nmv10_200": ledoit_wolf_sharpe_test(
                series_map_nmv10_200["naive_pooled_res_cluster"],
                series_map_nmv10_200["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_res_vs_equal_all": ledoit_wolf_sharpe_test(
                series_map["causal_adaptive_res"],
                series_map["equal_all"],
                periods_per_year=12,
            ),
            "ledoit_wolf_causal_res_vs_proposed_full": ledoit_wolf_sharpe_test(
                series_map["causal_adaptive_res"],
                series_map["proposed_full"],
                periods_per_year=12,
            ),
        }
        selector_summaries[f"K={k}"] = k_out

    complete_cols = [c for c in full_oos_fac.columns if full_oos_fac[c].notna().all()]
    pbo_res = None
    if len(complete_cols) >= 10 and len(full_oos_fac) >= 48:
        pbo_res = cscv_pbo(
            full_oos_fac[complete_cols].to_numpy(dtype=np.float64),
            n_splits=12,
            max_combinations=924,
            seed=seed,
        )

    prop2_tertiles: list[dict[str, Any]] = []
    bc_arr = panel_df["dev_bench_corr"].to_numpy(dtype=np.float64)
    edges = np.quantile(bc_arr, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    for q_idx in range(3):
        lo, hi = float(edges[q_idx]), float(edges[q_idx + 1])
        m = (bc_arr >= lo) & (bc_arr <= hi if q_idx == 2 else bc_arr < hi)
        if int(m.sum()) >= 20:
            sub = panel_df.loc[m]
            sub12 = sub.dropna(subset=["oos_ff6_alpha_ann", "oos_ff6_ir"])
            r_alpha = (
                float(stats.spearmanr(sub12["dev_ff6_ir"], sub12["oos_ff6_alpha_ann"]).statistic)
                if len(sub12) >= 20
                else float("nan")
            )
            r_sr = (
                float(stats.spearmanr(sub12["dev_sharpe"], sub12["oos_ff6_alpha_ann"]).statistic)
                if len(sub12) >= 20
                else float("nan")
            )
            r_ir_ir = (
                float(stats.spearmanr(sub12["dev_ff6_ir"], sub12["oos_ff6_ir"]).statistic)
                if len(sub12) >= 20
                else float("nan")
            )
            r_sr_ir = (
                float(stats.spearmanr(sub12["dev_sharpe"], sub12["oos_ff6_ir"]).statistic)
                if len(sub12) >= 20
                else float("nan")
            )
            hedged_sub = sub.dropna(subset=["oos_hedged_alpha_ann"])
            r_ir_hedged = (
                float(
                    stats.spearmanr(
                        hedged_sub["dev_ff6_ir"], hedged_sub["oos_hedged_alpha_ann"]
                    ).statistic
                )
                if len(hedged_sub) >= 20
                else float("nan")
            )
            r_sr_hedged = (
                float(
                    stats.spearmanr(
                        hedged_sub["dev_sharpe"], hedged_sub["oos_hedged_alpha_ann"]
                    ).statistic
                )
                if len(hedged_sub) >= 20
                else float("nan")
            )

            # 36-month multi-year OOS FF6 OLS correlations (23-29 residual df)
            sub36 = sub.dropna(subset=["oos36_ff6_alpha_ann", "oos36_ff6_ir"])
            r_ir_oos36_alpha = (
                float(
                    stats.spearmanr(sub36["dev_ff6_ir"], sub36["oos36_ff6_alpha_ann"]).statistic
                )
                if len(sub36) >= 20
                else float("nan")
            )
            r_sr_oos36_alpha = (
                float(
                    stats.spearmanr(sub36["dev_sharpe"], sub36["oos36_ff6_alpha_ann"]).statistic
                )
                if len(sub36) >= 20
                else float("nan")
            )
            r_ir_oos36_ir = (
                float(stats.spearmanr(sub36["dev_ff6_ir"], sub36["oos36_ff6_ir"]).statistic)
                if len(sub36) >= 20
                else float("nan")
            )
            r_sr_oos36_ir = (
                float(stats.spearmanr(sub36["dev_sharpe"], sub36["oos36_ff6_ir"]).statistic)
                if len(sub36) >= 20
                else float("nan")
            )

            sub_yrs = np.sort(sub12["year"].unique())

            def _sr_minus_ir(ys: np.ndarray, df_sub: pd.DataFrame = sub12) -> float:
                parts = [df_sub.loc[df_sub["year"] == int(y)] for y in ys]
                cat = pd.concat(parts, ignore_index=True)
                if len(cat) < 10:
                    return float("nan")
                return float(
                    stats.spearmanr(cat["dev_sharpe"], cat["oos_ff6_alpha_ann"]).statistic
                    - stats.spearmanr(cat["dev_ff6_ir"], cat["oos_ff6_alpha_ann"]).statistic
                )

            diff_ci = time_block_bootstrap_ci(
                sub_yrs,
                _sr_minus_ir,
                mean_block_len=4.0,
                n_boot=min(n_boot, 500),
                seed=seed + 50 + q_idx,
            )
            se_d = float(diff_ci["se"])
            pt_d = float(diff_ci["point"])
            p_two = (
                float(2.0 * (1.0 - stats.norm.cdf(abs(pt_d) / se_d)))
                if math.isfinite(se_d) and se_d > 1e-12
                else float("nan")
            )
            prop2_tertiles.append(
                {
                    "tertile": float(q_idx + 1),
                    "n": float(len(sub)),
                    "n_oos12": float(len(sub12)),
                    "n_oos36": float(len(sub36)),
                    "n_36m": float(len(sub36)),
                    "mean_r2": float(sub["dev_r2"].mean()) if "dev_r2" in sub else float("nan"),
                    "mean_bench_corr": float(np.mean(bc_arr[m])),
                    "mean_vif": float(np.mean(1.0 / np.clip(1.0 - bc_arr[m] ** 2, 1e-4, 1.0))),
                    "spearman_dev_ff6_ir_oos_alpha": r_alpha,
                    "spearman_dev_sharpe_oos_alpha": r_sr,
                    "spearman_dev_ff6_ir_oos_ir": r_ir_ir,
                    "spearman_dev_sharpe_oos_ir": r_sr_ir,
                    "spearman_dev_ff6_ir_oos_hedged_alpha": r_ir_hedged,
                    "spearman_dev_sharpe_oos_hedged_alpha": r_sr_hedged,
                    "spearman_dev_ff6_ir_oos36_alpha": r_ir_oos36_alpha,
                    "spearman_dev_sharpe_oos36_alpha": r_sr_oos36_alpha,
                    "spearman_dev_ff6_ir_oos36_ir": r_ir_oos36_ir,
                    "spearman_dev_sharpe_oos36_ir": r_sr_oos36_ir,
                    "spearman_dev_ff6_ir_oos_36m_alpha": r_ir_oos36_alpha,
                    "spearman_dev_sharpe_oos_36m_alpha": r_sr_oos36_alpha,
                    "spearman_dev_ff6_ir_oos_36m_ir": r_ir_oos36_ir,
                    "spearman_dev_sharpe_oos_36m_ir": r_sr_oos36_ir,
                    "sr_minus_ir_vs_oos_alpha_ci_low": float(diff_ci["ci_low"]),
                    "sr_minus_ir_vs_oos_alpha_ci_high": float(diff_ci["ci_high"]),
                    "sr_minus_ir_vs_oos_alpha_p_two_sided": p_two,
                }
            )

    cohort_summary = {}
    for coh_name, grp in panel_df.groupby("cohort", sort=True):
        cohort_summary[str(coh_name)] = {
            "n_obs": int(len(grp)),
            "mean_dev_sharpe": float(grp["dev_sharpe"].mean()),
            "mean_dev_ff6_ir": float(grp["dev_ff6_ir"].mean()),
            "mean_oos_return_ann": float(grp["oos_mean_ann"].mean()),
            "mean_oos_ff6_alpha_ann": float(grp["oos_ff6_alpha_ann"].mean()),
            "mean_oos36_ff6_alpha_ann": float(grp["oos36_ff6_alpha_ann"].mean()),
        }

    out: dict[str, Any] = {
        "design": design,
        "strict_pit": bool(strict_pit),
        "pub_date_filter": bool(require_published_before_rebal),
        "require_published_before_rebal": bool(require_published_before_rebal),
        "oos_year_start": oos_years[0],
        "oos_year_end": oos_years[-1],
        "n_oos_years": len(oos_years),
        "n_oos_months": len(oos_months_all),
        "n_factors_total": int(fac.shape[1]),
        "n_eff_factor_trials": n_eff_factor_trials,
        "effective_factor_trials": eff_fac_info,
        "n_panel_observations": int(len(panel_df)),
        "cohort_counts_by_year": state["cohort_counts_by_year"],
        "cohort_summary": cohort_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
        "simpson_dev_ff6_ir_vs_oos_alpha": simpson_alpha,
        "simpson_dev_ff6_ir_vs_oos_alpha_year_demeaned": simpson_alpha_year_demeaned,
        "simpson_dev_sharpe_vs_oos_alpha": simpson_sharpe_to_alpha,
        "simpson_dev_sharpe_vs_oos_alpha_year_demeaned": simpson_sharpe_year_demeaned,
        "simpson_within_year_demeaned": {
            "dev_ff6_ir_vs_oos_alpha": simpson_alpha_year_demeaned,
            "dev_sharpe_vs_oos_alpha": simpson_sharpe_year_demeaned,
        },
        "proposition3_oracle_shrinkage": {
            "dev_ff6_ir_vs_oos_alpha": prop3_oracle_alpha,
            "dev_sharpe_vs_oos_alpha": prop3_oracle_sharpe,
        },
        "simpson_dev_sharpe_vs_oos_ret": simpson_sharpe_to_ret,
        "bootstrap_ci_simpson_alpha_within_minus_pooled": ci_simpson_alpha,
        "bootstrap_ci_simpson_sharpe_within_minus_pooled": ci_simpson_sharpe,
        "proposition2_ff6_r2_tertiles": prop2_tertiles,
        "cscv_pbo": pbo_res,
        "selector_cscv_pbo": selector_cscv_pbo,
        "selector_cscv_pbo_active_only": selector_cscv_pbo_active_only,
        "selector_results": selector_summaries,
        "monthly_returns": {
            f"K={k}": {
                rule: [round(x, 6) for x in port_returns[k][rule]]
                for rule in EXPORTED_MONTHLY_RULES
            }
            for k in k_values
        },
        "pitch_share_by_year": pitch_share_by_year,
        "oos_months": [m.strftime("%Y-%m-%d") for m in oos_months_all],
        "summary_meta": asdict(last_summary) if last_summary is not None else None,
    }
    if n_excluded_unpublished_lookahead is not None:
        out["n_excluded_unpublished_lookahead"] = int(n_excluded_unpublished_lookahead)
        out["n_unpublished_factor_years_removed"] = int(n_excluded_unpublished_lookahead)
    if return_selection_audit:
        out["selection_audit"] = state["selection_audit"]
        out["causal_vol_scales"] = {
            f"K={k}": state["causal_vol_scales"][k] for k in k_values
        }
    return out


def run_block2_pitch_vs_live(
    exec_factors_df: pd.DataFrame,
    ff6_df: pd.DataFrame,
    signal_doc: pd.DataFrame,
    *,
    pitch_factors_df: pd.DataFrame | None = None,
    design_label: str = "2C_pitch_vs_live",
    start_oos_year: int = 2000,
    end_oos_year: int = 2025,
    k_values: tuple[int, ...] = (5, 10, 15),
    n_boot: int = 3000,
    seed: int = 42,
    strict_pit: bool = True,
    return_selection_audit: bool = False,
) -> dict[str, Any]:
    """Design 2C: McLean-Pontiff In-Sample Pitch vs Live Post-Publication Track Record.

    Under ``strict_pit=True`` (default), pools two strictly causal, mutually exclusive cohorts
    on Jan 1 of year ``yr`` using public ``SignalDoc.csv`` dates (``SampleEndYear``, ``Year``):
    - ``new_pitch_insample``: factors published strictly before rebalance within
      ``yr - 5 <= pub_y < yr`` and ``s_end < yr`` (ZERO unpublished papers ``pub_y >= yr``!),
      evaluated strictly on their in-sample window ``(year <= s_end) & (year < yr)``.
    - ``postpub_live``: established factors published ``pub_y <= yr - 6``, evaluated strictly
      on their post-publication live window ``(year > pub_y) & (year < yr)`` (``>= 36`` months).

    All selected portfolios are executed identically in the institutional liquid universe
    ``exec_factors_df`` during OOS year ``yr`` with zero future-availability filtering.
    """
    t0 = time.time()
    bench_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    common_idx = exec_factors_df.index.intersection(ff6_df.index).sort_values()
    if pitch_factors_df is not None:
        common_idx = common_idx.intersection(pitch_factors_df.index).sort_values()

    fac = exec_factors_df.loc[common_idx].copy()
    pitch_fac = pitch_factors_df.loc[common_idx].copy() if pitch_factors_df is not None else fac
    bm = ff6_df.loc[common_idx, bench_cols].copy()

    sdoc_map = (
        signal_doc.dropna(subset=["Acronym"])
        .drop_duplicates(subset=["Acronym"])
        .set_index("Acronym")[["SampleEndYear", "Year"]]
        .to_dict("index")
    )

    oos_years = [
        y
        for y in range(start_oos_year, end_oos_year + 1)
        if int((common_idx.year == y).sum()) == 12
    ]
    if len(oos_years) < 5:
        raise ValueError(f"Insufficient full OOS years in [{start_oos_year}, {end_oos_year}].")

    monthly_map = _monthly_rebal_signal_map(signal_doc)
    state = _init_simulation_state(
        k_values, track_cohorts=("new_pitch_insample", "postpub_live")
    )

    panel_records: list[dict[str, Any]] = []
    hist_years: list[int] = []
    hist_raw_s: list[float] = []
    hist_res_s: list[float] = []
    hist_y: list[float] = []
    hist_g: list[str] = []
    pitch_share_by_year: dict[str, float] = {}
    both_large_years: set[int] = set()
    oos_months_all: list[pd.Timestamp] = []
    valid_oos_years: list[int] = []
    last_summary: CandidateSummary | None = None
    n_excluded_unpublished_lookahead = 0

    for yr in oos_years:
        dev_mask_all = common_idx.year < yr
        oos_mask = common_idx.year == yr
        oos36_mask = (common_idx.year >= yr) & (common_idx.year <= yr + 2)

        fac_dev_all = fac.loc[dev_mask_all]
        fac_oos = fac.loc[oos_mask]
        bm_oos_arr = bm.loc[oos_mask].to_numpy(dtype=np.float64)
        fac_oos36 = fac.loc[oos36_mask]
        bm_oos36 = bm.loc[oos36_mask].to_numpy(dtype=np.float64)

        summaries: list[CandidateSummary] = []
        cid_to_factor: dict[str, str] = {}
        cid_to_cohort: dict[str, str] = {}
        dev_n_months_2c: dict[str, int] = {}
        dev_ret_for_corr: dict[str, pd.Series] = {}
        coh_stats: dict[str, list[tuple[float, float, float]]] = {
            "new_pitch_insample": [],
            "postpub_live": [],
        }

        for col in fac.columns:
            meta = sdoc_map.get(col)
            if not meta:
                continue
            s_end_raw, pub_y_raw = meta.get("SampleEndYear"), meta.get("Year")
            if pd.isna(s_end_raw) or pd.isna(pub_y_raw):
                continue
            s_end, pub_y = int(s_end_raw), int(pub_y_raw)

            if strict_pit:
                # Strictly causal liveness check on Jan 1 of year yr: finite Dec (yr-1) return
                if len(fac_dev_all) == 0 or not bool(np.isfinite(fac_dev_all[col].iloc[-1])):
                    continue
                if pub_y >= yr:
                    # Audit count of unpublished factors the legacy rule would have admitted
                    if s_end < yr:
                        dm_audit = (common_idx.year <= s_end) & (common_idx.year < yr)
                        dsrc_audit = pitch_fac if col in pitch_fac.columns else fac
                        if int(dsrc_audit.loc[dm_audit, col].notna().sum()) >= 36:
                            n_excluded_unpublished_lookahead += 1
                    continue
                if pub_y <= yr - 6:
                    dm = (common_idx.year > pub_y) & (common_idx.year < yr)
                    coh_name = "postpub_live"
                    dev_src = fac
                elif yr - 5 <= pub_y < yr and s_end < yr:
                    dm = (common_idx.year <= s_end) & (common_idx.year < yr)
                    coh_name = "new_pitch_insample"
                    dev_src = pitch_fac if col in pitch_fac.columns else fac
                else:
                    continue
            else:
                # Legacy non-PIT mode (used ONLY for pit_audit_diff comparison)
                r_oos_chk = fac_oos[col].to_numpy(dtype=np.float64)
                if not bool(np.isfinite(r_oos_chk).all()):
                    continue
                if pub_y <= yr - 5 and s_end < yr - 3:
                    dm = (common_idx.year > s_end) & (common_idx.year < yr)
                    coh_name = "postpub_live"
                    dev_src = fac
                elif s_end < yr and pub_y >= yr - 4:
                    dm = (common_idx.year <= s_end) & (common_idx.year < yr)
                    coh_name = "new_pitch_insample"
                    dev_src = pitch_fac if col in pitch_fac.columns else fac
                else:
                    continue

            r_dev = dev_src.loc[dm, col].to_numpy(dtype=np.float64)
            vm = np.isfinite(r_dev)
            if int(vm.sum()) < 36:
                continue
            r_dev_v = r_dev[vm]
            bm_dev_v = bm.loc[dm].to_numpy(dtype=np.float64)[vm]
            sr_dev = _sharpe_ann(r_dev_v)
            _, ir_dev, r2_dev, bcorr_dev, dev_betas = _ols_factor_alpha_full(r_dev_v, bm_dev_v)
            if not (math.isfinite(sr_dev) and math.isfinite(ir_dev)):
                continue

            half = len(r_dev_v) // 2
            sr_h1 = _sharpe_ann(r_dev_v[:half])
            sr_h2 = _sharpe_ann(r_dev_v[half:])
            cid = f"{coh_name}__{col}"
            summaries.append(
                CandidateSummary(
                    candidate_id=cid,
                    cohort=coh_name,
                    family="equity_factor",
                    is_control=False,
                    dev_corr=sr_dev,
                    dev_bmc=ir_dev,
                    dev_corr_h1=sr_h1 if math.isfinite(sr_h1) else 0.0,
                    dev_corr_h2=sr_h2 if math.isfinite(sr_h2) else 0.0,
                    dev_bench_corr=bcorr_dev if math.isfinite(bcorr_dev) else 0.0,
                )
            )
            cid_to_factor[cid] = col
            cid_to_cohort[cid] = coh_name
            dev_n_months_2c[cid] = int(len(r_dev_v))
            dev_ret_for_corr[cid] = fac_dev_all[col].iloc[-36:]
            bc_clean = bcorr_dev if math.isfinite(bcorr_dev) else 0.0
            coh_stats[coh_name].append((sr_dev, ir_dev, bc_clean))

            rec = _build_panel_record(
                yr=yr,
                coh_name=coh_name,
                col=col,
                sr_dev=sr_dev,
                ir_dev=ir_dev,
                r2_dev=r2_dev,
                bcorr_dev=bcorr_dev,
                dev_betas=dev_betas,
                r_oos=fac_oos[col].to_numpy(dtype=np.float64),
                bm_oos_arr=bm_oos_arr,
                r_oos36=fac_oos36[col].to_numpy(dtype=np.float64),
                bm_oos36=bm_oos36,
            )
            if rec is not None:
                panel_records.append(rec)

        if len(summaries) < max(k_values) + 5:
            continue

        n_pitch_yr = len(coh_stats["new_pitch_insample"])
        n_live_yr = len(coh_stats["postpub_live"])
        state["cohort_counts_by_year"][str(yr)] = {
            "new_pitch_insample": int(n_pitch_yr),
            "postpub_live": int(n_live_yr),
        }
        pitch_share_by_year[str(yr)] = float(n_pitch_yr / max(n_pitch_yr + n_live_yr, 1))
        both_large = (
            n_pitch_yr >= MIN_COHORT_SIZE_ADAPTIVE and n_live_yr >= MIN_COHORT_SIZE_ADAPTIVE
        )
        if both_large:
            both_large_years.add(yr)

        # Strictly causal ex-ante decisions BEFORE seeing year yr OOS outcomes
        if not both_large:
            use_norm_raw = False
            use_norm_res = False
            use_norm_buf = False
            lam_raw = 1.0
            lam_res = 1.0
            lam_cs_snr_res = 1.0
            zols_alphas, zols_beta_w = {}, 1.0
        else:
            use_norm_raw = _eval_causal_lagged_gate(
                hist_raw_s, hist_y, hist_g, min_obs=150, default_during_warmup=True
            )
            use_norm_res = _eval_causal_lagged_gate(
                hist_res_s, hist_y, hist_g, min_obs=150, default_during_warmup=True
            )
            use_norm_buf = _eval_causal_buffered_gate(
                hist_years, hist_res_s, hist_y, hist_g, min_obs=150, n_boot=200, seed=seed + yr
            )
            # Uniform Proposition 3 shrinkage across ALL designs (2A/2B/2C, neutral prior 0.5)
            lam_raw = _eval_causal_shrinkage_lambda(hist_raw_s, hist_y, hist_g)
            lam_res = _eval_causal_shrinkage_lambda(hist_res_s, hist_y, hist_g)
            lam_cs_snr_res = _eval_causal_cs_snr_lambda(hist_years, hist_res_s, hist_y, hist_g)
            zols_alphas, zols_beta_w = _fit_causal_cohort_zols(
                hist_years, hist_res_s, hist_y, hist_g
            )

        state["causal_norm_active"]["causal_adaptive_raw"].append(int(use_norm_raw))
        state["causal_norm_active"]["causal_adaptive_res"].append(int(use_norm_res))
        state["causal_norm_active"]["causal_gate_buffered_res"].append(int(use_norm_buf))
        state["causal_lambda_history"]["causal_shrinkage_raw"].append(float(lam_raw))
        state["causal_lambda_history"]["causal_shrinkage_res"].append(float(lam_res))
        state["causal_lambda_history"]["causal_shrinkage_cs_snr_res"].append(float(lam_cs_snr_res))

        for coh_name, vals in coh_stats.items():
            if vals:
                summaries.append(
                    CandidateSummary(
                        candidate_id=f"{coh_name}__CONTROL",
                        cohort=coh_name,
                        family="control",
                        is_control=True,
                        dev_corr=float(np.mean([v[0] for v in vals])),
                        dev_bmc=float(np.mean([v[1] for v in vals])),
                        dev_corr_h1=0.0,
                        dev_corr_h2=0.0,
                        dev_bench_corr=float(np.mean([v[2] for v in vals])),
                    )
                )

        valid_oos_years.append(yr)
        oos_months_all.extend(common_idx[oos_mask].tolist())
        last_summary = summaries[0]

        corr_lookup = _build_corr_lookup(dev_ret_for_corr)
        _execute_year_selections(
            yr=yr,
            summaries=summaries,
            cid_to_factor=cid_to_factor,
            cid_to_cohort=cid_to_cohort,
            dev_n_months=dev_n_months_2c,
            corr_lookup=corr_lookup,
            fac_dev_all=fac_dev_all,
            fac_oos=fac_oos,
            monthly_map=monthly_map,
            k_values=k_values,
            use_norm_raw=use_norm_raw,
            use_norm_res=use_norm_res,
            use_norm_buf=use_norm_buf,
            lam_raw=lam_raw,
            lam_res=lam_res,
            lam_cs_snr_res=lam_cs_snr_res,
            zols_alphas=zols_alphas,
            zols_beta_w=zols_beta_w,
            state=state,
            record_audit=return_selection_audit,
        )

        # Update causal lagged history ONLY AFTER year yr completes and both cohorts are active
        if both_large:
            for rec in panel_records:
                if rec["year"] == yr and math.isfinite(rec["oos_ff6_alpha_ann"]):
                    hist_years.append(yr)
                    hist_raw_s.append(float(rec["dev_sharpe"]))
                    hist_res_s.append(float(rec["dev_ff6_ir"]))
                    hist_y.append(float(rec["oos_ff6_alpha_ann"]))
                    hist_g.append(str(rec["cohort"]))

    full_oos_mask = (common_idx.year >= valid_oos_years[0]) & (
        common_idx.year <= valid_oos_years[-1]
    )
    return _finalize_block2_results(
        design=design_label,
        t0=t0,
        oos_years=valid_oos_years,
        oos_months_all=oos_months_all,
        fac=fac,
        bm=bm,
        full_oos_fac=fac.loc[full_oos_mask],
        panel_records=panel_records,
        state=state,
        pitch_share_by_year=pitch_share_by_year,
        both_large_years=both_large_years,
        n_excluded_unpublished_lookahead=n_excluded_unpublished_lookahead,
        strict_pit=strict_pit,
        require_published_before_rebal=True,
        k_values=k_values,
        n_boot=n_boot,
        seed=seed,
        last_summary=last_summary,
        return_selection_audit=return_selection_audit,
    )
