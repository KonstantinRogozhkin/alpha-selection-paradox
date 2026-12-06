"""Block 2: Real-Market Economic Replication on Public U.S. Equity Factor Zoo.

Uses strictly public, no-account-required academic datasets:
- Open Source Asset Pricing (Chen & Zimmermann, Release 2026.10): 212 U.S. equity
  long-short predictors across three liquidity/weighting screens
  (``liq_nyse20`` = Market Equity > NYSE 20th pct, ``vw_force`` = Value-Weighted,
  ``original_paper`` = Original Paper replication).
- Kenneth R. French Data Library: Fama-French 5 Factors + Momentum (FF6) benchmark.

Tests Hypotheses H1-H5 and Propositions 1-2 with investable monthly net returns,
turnover, transaction cost stress tests (0-50 bps), Politis-Romano time-block
bootstrap, Ledoit-Wolf Sharpe tests, DSR, and CSCV-PBO.
"""

from __future__ import annotations

import io
import math
import time
import zipfile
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
    cscv_pbo,
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_test,
    simpson_covariance_decomposition,
    time_block_bootstrap_ci,
)

COST_BPS_GRID: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 50.0)
# Annualized all-in underlying leg friction (stock-level turnover + market impact + short borrow)
ANNUAL_FRICTION_DRAG_BPS: tuple[float, ...] = (0.0, 100.0, 200.0, 300.0, 400.0)
TARGET_ANN_VOL: float = 0.10
CAUSAL_EXTENSION_RULES: tuple[str, ...] = ("causal_adaptive_raw", "causal_adaptive_res")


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
    """Post-audit causal adaptive selector: lagged C_B < C_B* gate + cluster cap (no H4 gate)."""
    pool = [c for c in candidates if not c.is_control] or list(candidates)
    k_eff = min(k, len(pool))
    attr = "dev_bmc" if use_residual else "dev_corr"
    if use_norm:
        zmap = _within_cohort_zscore(candidates, attr)
        scores = {c.candidate_id: zmap[c.candidate_id] for c in pool}
    else:
        scores = {c.candidate_id: float(getattr(c, attr)) for c in pool}

    eligible = [c for c in pool if abs(c.dev_bench_corr) <= bench_corr_cap]
    if len(eligible) < k_eff:
        eligible = list(pool)

    ordered = sorted(eligible, key=lambda c: (-scores[c.candidate_id], c.candidate_id))
    ordered_ids = [c.candidate_id for c in ordered]
    selected = _greedy_cluster_select(ordered_ids, corr_lookup, k=k_eff, rho_max=rho_max)
    weights = tuple(1.0 / len(selected) for _ in selected)
    return tuple(selected), weights


def _scale_to_target_vol(returns: np.ndarray, target_ann_vol: float = TARGET_ANN_VOL) -> np.ndarray:
    """Scale monthly return series to an identical annualized volatility target."""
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
) -> dict[str, Any]:
    """Run causal annual-rebalanced multi-cohort factor allocation backtest.

    Designs:
    - ``"2A_natural_vintage"``: Every available factor at rebalance year ``t`` is evaluated
      over its full since-inception history up to ``t-1`` (matching standard asset-manager
      fact sheets), grouped by its natural inception vintage (pre-1965, 1965-1984, 1985+).
    - ``"2B_multi_lookback"``: Controlled multi-horizon allocator where the same universe of
      factors is pooled across three heterogeneous trailing evaluation cohorts
      (``lookback_3y``, ``lookback_7y``, ``lookback_15y``) at each rebalance year ``t``.

    Mapping to Block 1 / PROTOCOL.md terminology:
    - ``dev_corr`` field in ``CandidateSummary`` stores **DEV Raw Sharpe** (raw signal quality).
    - ``dev_bmc`` field stores **DEV FF6 Residual Alpha IR** (benchmark-relative contribution).
    """
    t0 = time.time()
    bench_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    common_idx = factors_df.index.intersection(ff6_df.index).sort_values()
    fac = factors_df.loc[common_idx].copy()
    bm = ff6_df.loc[common_idx, bench_cols].copy()

    # Determine each factor's true inception year (strictly causal: used only once >= 36m exist)
    first_year_map: dict[str, int] = {}
    for col in fac.columns:
        valid_idx = fac[col].dropna().index
        if len(valid_idx) > 0:
            first_year_map[col] = int(valid_idx[0].year)

    # Map factor names -> clean universe with enough history
    oos_years = [
        y
        for y in range(start_oos_year, end_oos_year + 1)
        if int((common_idx.year == y).sum()) == 12
    ]
    if len(oos_years) < 5:
        raise ValueError(f"Insufficient full OOS years in [{start_oos_year}, {end_oos_year}].")

    all_eval_rules = ALL_SELECTION_RULES + CAUSAL_EXTENSION_RULES
    monthly_map = _monthly_rebal_signal_map(signal_doc)

    # Accumulators for cross-sectional pooled Simpson diagnostics across all annual snapshots
    panel_records: list[dict[str, Any]] = []
    # Monthly OOS portfolio returns & turnover per (K, rule)
    port_returns: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    port_turnovers: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    prev_weights: dict[int, dict[str, dict[str, float]]] = {
        k: {rule: {} for rule in all_eval_rules} for k in k_values
    }
    neff_history: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    monthly_rebal_history: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    causal_norm_active: dict[str, list[int]] = {rule: [] for rule in CAUSAL_EXTENSION_RULES}
    hist_raw_s: list[float] = []
    hist_res_s: list[float] = []
    hist_y: list[float] = []
    hist_g: list[str] = []
    oos_months_all: list[pd.Timestamp] = []

    # Also track per-year factor-level OOS return matrix for CSCV-PBO
    full_oos_mask = (common_idx.year >= oos_years[0]) & (common_idx.year <= oos_years[-1])
    full_oos_fac = fac.loc[full_oos_mask]

    for yr in oos_years:
        # Strictly pre-OOS development history: all months strictly before Jan of year yr
        dev_mask = common_idx.year < yr
        oos_mask = common_idx.year == yr
        oos_months = common_idx[oos_mask]
        oos_months_all.extend(oos_months.tolist())

        fac_dev_all = fac.loc[dev_mask]
        bm_dev_all = bm.loc[dev_mask]
        fac_oos = fac.loc[oos_mask]
        bm_oos = bm.loc[oos_mask]

        summaries: list[CandidateSummary] = []
        cid_to_factor: dict[str, str] = {}
        dev_ret_for_corr: dict[str, pd.Series] = {}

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

        # Build candidates strictly from pre-OOS data
        for coh_tag, win_months in cohorts_spec:
            sub_fac = fac_dev_all.iloc[-win_months:] if win_months is not None else fac_dev_all
            sub_bm = bm_dev_all.iloc[-win_months:] if win_months is not None else bm_dev_all
            sub_bm_arr = sub_bm.to_numpy(dtype=np.float64)

            # Cohort control: equal-weighted mean of all available factors in this cohort window
            # (strictly causal benchmark control s_{0,g})
            avail_cols = [
                c
                for c in sub_fac.columns
                if int(sub_fac[c].notna().sum()) >= (36 if win_months is None else win_months)
                and int(fac_oos[c].notna().sum()) == 12
            ]
            if len(avail_cols) < 10:
                continue

            # Add synthetic fixed cohort control per cohort
            if design == "2A_natural_vintage":
                by_vint: dict[str, list[str]] = {}
                for col in avail_cols:
                    v_coh = _vintage_cohort(first_year_map[col])
                    by_vint.setdefault(v_coh, []).append(col)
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
                    _vintage_cohort(first_year_map[col])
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
                # Store trailing 36m common DEV returns for peer correlation estimation
                dev_ret_for_corr[cid] = fac_dev_all[col].iloc[-36:]

                # Record strictly post-selection OOS outcome for cross-sectional Simpson analysis
                r_oos = fac_oos[col].to_numpy(dtype=np.float64)
                bm_oos_arr = bm_oos.to_numpy(dtype=np.float64)
                oos_sr = _sharpe_ann(r_oos)
                oos_alpha_ann, oos_ir, _, _ = ols_factor_alpha(r_oos, bm_oos_arr)
                oos_hedged_alpha_ann = (
                    float(np.mean(r_oos - bm_oos_arr @ dev_betas) * 12.0)
                    if dev_betas is not None
                    else float("nan")
                )
                panel_records.append(
                    {
                        "year": yr,
                        "cohort": coh_name,
                        "factor": col,
                        "dev_sharpe": sr_dev,
                        "dev_ff6_ir": ir_dev,
                        "dev_r2": r2_dev,
                        "dev_bench_corr": bcorr_dev,
                        "oos_mean_ann": float(np.mean(r_oos) * 12.0),
                        "oos_sharpe": oos_sr,
                        "oos_ff6_alpha_ann": oos_alpha_ann,
                        "oos_ff6_ir": oos_ir,
                        "oos_hedged_alpha_ann": oos_hedged_alpha_ann,
                    }
                )

        # Strictly causal ex-ante adaptive gate decision BEFORE seeing year yr OOS outcomes
        use_norm_raw = _eval_causal_lagged_gate(
            hist_raw_s, hist_y, hist_g, min_obs=150, default_during_warmup=False
        )
        use_norm_res = _eval_causal_lagged_gate(
            hist_res_s, hist_y, hist_g, min_obs=150, default_during_warmup=False
        )
        causal_norm_active["causal_adaptive_raw"].append(int(use_norm_raw))
        causal_norm_active["causal_adaptive_res"].append(int(use_norm_res))

        # Pairwise correlation matrix on trailing 36m DEV returns (strictly pre-OOS!)
        dev_corr_df = pd.DataFrame(dev_ret_for_corr).corr(method="spearman").fillna(0.0)
        corr_lookup: dict[tuple[str, str], float] = {}
        cols_c = list(dev_corr_df.columns)
        mat_c = dev_corr_df.to_numpy(dtype=np.float64)
        for i, ci in enumerate(cols_c):
            for j, cj in enumerate(cols_c):
                corr_lookup[(ci, cj)] = float(mat_c[i, j])

        # Execute every frozen rule + causal extension at every K and simulate monthly returns
        for k in k_values:
            for rule in all_eval_rules:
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
                else:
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
                # Map selected candidate IDs to underlying factor weights (merging duplicates)
                new_w: dict[str, float] = {}
                for cid, wt in zip(sel_ids_t, sel_wts_t, strict=True):
                    fn = cid_to_factor[cid]
                    new_w[fn] = new_w.get(fn, 0.0) + float(wt)
                tot_w = sum(new_w.values())
                if tot_w > 0:
                    new_w = {fn: wt / tot_w for fn, wt in new_w.items()}

                # Exact one-way rebalancing turnover at start of year yr (paid in month 0 of yr)
                old_w = prev_weights[k][rule]
                all_keys = set(old_w) | set(new_w)
                rebal_to = 0.5 * sum(
                    abs(new_w.get(fn, 0.0) - old_w.get(fn, 0.0)) for fn in all_keys
                )
                prev_weights[k][rule] = new_w

                # Effective independent bets of selected portfolio on trailing 36m correlation
                sel_ids = list(sel_ids_t)
                r_sub = np.eye(len(sel_ids), dtype=np.float64)
                for i in range(len(sel_ids)):
                    for j in range(len(sel_ids)):
                        r_sub[i, j] = corr_lookup.get(
                            (sel_ids[i], sel_ids[j]), 1.0 if i == j else 0.0
                        )
                neff_val = effective_number_of_bets(
                    r_sub, weights=np.asarray(sel_wts_t, dtype=np.float64)
                )["n_eff_bets"]
                neff_history[k][rule].append(neff_val)

                # Track fraction of weight allocated to monthly-rebalanced signals
                known_w = sum(wt for fn, wt in new_w.items() if fn in monthly_map)
                if known_w > 1e-12:
                    m_share = (
                        sum(wt for fn, wt in new_w.items() if monthly_map.get(fn, False))
                        / known_w
                    )
                    monthly_rebal_history[k][rule].append(float(m_share))

                # Simulate 12 monthly OOS returns for year yr
                sel_factors = list(new_w.keys())
                sel_w_vec = np.asarray([new_w[fn] for fn in sel_factors], dtype=np.float64)
                ret_mat = fac_oos[sel_factors].to_numpy(dtype=np.float64)  # (12, len)
                monthly_r = ret_mat @ sel_w_vec

                for m_idx in range(12):
                    port_returns[k][rule].append(float(monthly_r[m_idx]))
                    port_turnovers[k][rule].append(float(rebal_to if m_idx == 0 else 0.0))

        # Update causal lagged history ONLY AFTER year yr OOS returns have been realized
        for rec in panel_records:
            if rec["year"] == yr and math.isfinite(rec["oos_ff6_alpha_ann"]):
                hist_raw_s.append(float(rec["dev_sharpe"]))
                hist_res_s.append(float(rec["dev_ff6_ir"]))
                hist_y.append(float(rec["oos_ff6_alpha_ann"]))
                hist_g.append(str(rec["cohort"]))

    return _finalize_block2_results(
        design=design,
        t0=t0,
        oos_years=oos_years,
        oos_months_all=oos_months_all,
        fac=fac,
        bm=bm,
        full_oos_fac=full_oos_fac,
        panel_records=panel_records,
        port_returns=port_returns,
        port_turnovers=port_turnovers,
        neff_history=neff_history,
        monthly_rebal_history=monthly_rebal_history,
        causal_norm_active=causal_norm_active,
        cohort_weight_history=None,
        pitch_share_by_year=None,
        k_values=k_values,
        n_boot=n_boot,
        seed=seed,
        last_summary=summaries[0] if summaries else None,
    )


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
    port_returns: dict[int, dict[str, list[float]]],
    port_turnovers: dict[int, dict[str, list[float]]],
    neff_history: dict[int, dict[str, list[float]]],
    monthly_rebal_history: dict[int, dict[str, list[float]]],
    causal_norm_active: dict[str, list[int]],
    cohort_weight_history: dict[int, dict[str, dict[str, list[float]]]] | None,
    pitch_share_by_year: dict[str, float] | None,
    k_values: tuple[int, ...],
    n_boot: int,
    seed: int,
    last_summary: CandidateSummary | None,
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
    selector_summaries: dict[str, Any] = {}

    # Empirical cross-sectional std of annualized Sharpe ratios across the factor zoo
    # (Bailey & Lopez de Prado 2014 Eq. 8) for conservative multi-trial DSR calibration
    fac_srs = [
        _sharpe_ann(full_oos_fac[c].to_numpy(dtype=np.float64))
        for c in full_oos_fac.columns
        if int(full_oos_fac[c].notna().sum()) >= 36
    ]
    fac_srs_clean = np.asarray([x for x in fac_srs if math.isfinite(x)], dtype=np.float64)
    t_months = max(len(oos_months_all), 12)
    null_sr_std_ann = math.sqrt(12.0 / float(max(t_months - 1, 1)))
    empirical_trial_sr_std = (
        max(float(np.std(fac_srs_clean, ddof=1)), null_sr_std_ann)
        if len(fac_srs_clean) >= 5
        else null_sr_std_ann
    )
    # Full search space: N_factors * N_rules * N_k_grid (conservative upper bound on trials)
    n_trials_strict = int(fac.shape[1]) * len(ALL_SELECTION_RULES) * max(len(k_values), 1)

    all_eval_rules = ALL_SELECTION_RULES + CAUSAL_EXTENSION_RULES
    oos_month_years = np.asarray([m.year for m in oos_months_all], dtype=np.int64)
    active_2c_mask = oos_month_years <= 2016

    for k in k_values:
        k_out: dict[str, Any] = {}
        series_map: dict[str, np.ndarray] = {}
        series_map_net200: dict[str, np.ndarray] = {}
        series_map_vm_net200: dict[str, np.ndarray] = {}
        series_map_vm_net100: dict[str, np.ndarray] = {}

        for rule in all_eval_rules:
            r_arr = np.asarray(port_returns[k][rule], dtype=np.float64)
            to_arr = np.asarray(port_turnovers[k][rule], dtype=np.float64)
            series_map[rule] = r_arr

            cost_sweep = {
                f"{int(bps)}bps": portfolio_metrics(
                    r_arr, turnover=to_arr, cost_bps=bps, periods_per_year=12
                )
                for bps in COST_BPS_GRID
            }
            # Net returns after 15 bps one-way meta-rebalancing turnover
            r_net15 = r_arr - to_arr * (15.0 / 10_000.0)
            # Raw (unscaled) all-in drag stress grid (kept for completeness)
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

            # Volatility-matched (10% annualized vol) risk-normalized implementation stress
            # Eliminates leverage mismatch when comparing low-vol 1/N against concentrated Top-K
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

            # Break-even annualized all-in borrow+impact drag (bps/yr) on top of 15 bps meta-cost
            ann_mean_net15 = float(np.mean(r_net15) * 12.0)
            ann_vol_net15 = float(np.std(r_net15, ddof=1) * math.sqrt(12.0))
            breakeven_drag_bps_yr = ann_mean_net15 * 10_000.0
            breakeven_drag_sr05_bps_yr = (ann_mean_net15 - 0.5 * ann_vol_net15) * 10_000.0
            breakeven_vm_drag_bps_yr = float(np.mean(r_vm_base) * 12.0 * 10_000.0)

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
            dsr_strict_net200 = impl_stress["200bps_yr"]["dsr_strict"]
            m_hist = monthly_rebal_history[k][rule]
            mean_monthly_share = float(np.mean(m_hist)) if m_hist else float("nan")

            entry: dict[str, Any] = {
                "n_months": int(len(r_arr)),
                "is_post_audit_causal_extension": rule in CAUSAL_EXTENSION_RULES,
                "gross": cost_sweep["0bps"],
                "cost_sweep": cost_sweep,
                "implementation_stress": impl_stress,
                "vol_matched_stress": vol_matched_stress,
                "breakeven_cost_bps": breakeven_bps,
                "breakeven_annual_drag_bps": breakeven_drag_bps_yr,
                "breakeven_annual_drag_sr05_bps": breakeven_drag_sr05_bps_yr,
                "breakeven_vol_matched_drag_bps": breakeven_vm_drag_bps_yr,
                "ff6_alpha_ann": ff6_alpha,
                "ff6_ir": ff6_ir,
                "ff6_r2": ff6_r2,
                "mean_n_eff_bets": float(np.mean(neff_history[k][rule])),
                "mean_monthly_rebal_signal_share": mean_monthly_share,
                "sharpe_block_bootstrap_ci": sr_ci,
                "dsr": dsr,
                "dsr_strict_net200": dsr_strict_net200,
                "dsr_strict_meta": {
                    "n_trials_strict": n_trials_strict,
                    "empirical_trial_sr_std_ann": empirical_trial_sr_std,
                },
            }
            if rule in CAUSAL_EXTENSION_RULES:
                entry["n_years_norm_active"] = int(sum(causal_norm_active[rule]))
                entry["n_years_total"] = int(len(causal_norm_active[rule]))
            if cohort_weight_history is not None:
                entry["mean_cohort_weights"] = {
                    coh: float(np.mean(vals))
                    for coh, vals in cohort_weight_history[k][rule].items()
                }
                if int(active_2c_mask.sum()) >= 24:
                    entry["active_overlap_2000_2016_sharpe"] = _sharpe_ann(
                        r_net15[active_2c_mask]
                    )
            k_out[rule] = entry

        k_out["_tests"] = {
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
            r_alpha = float(stats.spearmanr(sub["dev_ff6_ir"], sub["oos_ff6_alpha_ann"]).statistic)
            r_sr = float(stats.spearmanr(sub["dev_sharpe"], sub["oos_ff6_alpha_ann"]).statistic)
            r_ir_ir = float(stats.spearmanr(sub["dev_ff6_ir"], sub["oos_ff6_ir"]).statistic)
            r_sr_ir = float(stats.spearmanr(sub["dev_sharpe"], sub["oos_ff6_ir"]).statistic)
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
            sub_yrs = np.sort(sub["year"].unique())

            def _sr_minus_ir(ys: np.ndarray, df_sub: pd.DataFrame = sub) -> float:
                parts = [df_sub.loc[df_sub["year"] == int(y)] for y in ys]
                cat = pd.concat(parts, ignore_index=True)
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
                    "mean_r2": float(sub["dev_r2"].mean()) if "dev_r2" in sub else float("nan"),
                    "mean_bench_corr": float(np.mean(bc_arr[m])),
                    "mean_vif": float(np.mean(1.0 / np.clip(1.0 - bc_arr[m] ** 2, 1e-4, 1.0))),
                    "spearman_dev_ff6_ir_oos_alpha": r_alpha,
                    "spearman_dev_sharpe_oos_alpha": r_sr,
                    "spearman_dev_ff6_ir_oos_ir": r_ir_ir,
                    "spearman_dev_sharpe_oos_ir": r_sr_ir,
                    "spearman_dev_ff6_ir_oos_hedged_alpha": r_ir_hedged,
                    "spearman_dev_sharpe_oos_hedged_alpha": r_sr_hedged,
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
        }

    return {
        "design": design,
        "oos_year_start": oos_years[0],
        "oos_year_end": oos_years[-1],
        "n_oos_years": len(oos_years),
        "n_oos_months": len(oos_months_all),
        "n_factors_total": int(fac.shape[1]),
        "n_panel_observations": int(len(panel_df)),
        "cohort_summary": cohort_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
        "simpson_dev_ff6_ir_vs_oos_alpha": simpson_alpha,
        "simpson_dev_sharpe_vs_oos_alpha": simpson_sharpe_to_alpha,
        "simpson_dev_sharpe_vs_oos_ret": simpson_sharpe_to_ret,
        "bootstrap_ci_simpson_alpha_within_minus_pooled": ci_simpson_alpha,
        "bootstrap_ci_simpson_sharpe_within_minus_pooled": ci_simpson_sharpe,
        "proposition2_ff6_r2_tertiles": prop2_tertiles,
        "cscv_pbo": pbo_res,
        "selector_results": selector_summaries,
        "monthly_returns": {
            f"K={k}": {
                rule: [round(x, 6) for x in port_returns[k][rule]]
                for rule in (
                    "equal_all",
                    "naive_pooled_bmc",
                    "naive_pooled_corr",
                    "cohort_zscore_corr",
                    "ablation_use_bmc",
                    "proposed_full",
                    "causal_adaptive_raw",
                    "causal_adaptive_res",
                )
            }
            for k in k_values
        },
        "pitch_share_by_year": pitch_share_by_year,
        "oos_months": [m.strftime("%Y-%m-%d") for m in oos_months_all],
        "summary_meta": asdict(last_summary) if last_summary is not None else None,
    }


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
) -> dict[str, Any]:
    """Design 2C: McLean-Pontiff In-Sample Pitch vs Live Post-Publication Track Record.

    At each annual rebalance year ``t``, pools two strictly causal cohorts using public
    ``SignalDoc.csv`` publication dates (``SampleEndYear``, ``Year``):
    - ``new_pitch_insample``: factors published within ``[t-4, t]`` evaluated strictly on
      their pre-publication in-sample window (``year <= SampleEndYear`` and ``< t``),
      using ``pitch_factors_df`` (e.g., ``original_paper``) if provided else ``exec_factors_df``.
    - ``postpub_live``: established factors published ``<= t-5`` evaluated strictly on
      their post-sample live institutional track record (``SampleEndYear < year < t``)
      in ``exec_factors_df``.

    All selected portfolios are executed identically in the institutional liquid universe
    ``exec_factors_df`` during OOS year ``t``.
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

    all_eval_rules = ALL_SELECTION_RULES + CAUSAL_EXTENSION_RULES
    monthly_map = _monthly_rebal_signal_map(signal_doc)

    panel_records: list[dict[str, Any]] = []
    port_returns: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    port_turnovers: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    prev_weights: dict[int, dict[str, dict[str, float]]] = {
        k: {rule: {} for rule in all_eval_rules} for k in k_values
    }
    neff_history: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    monthly_rebal_history: dict[int, dict[str, list[float]]] = {
        k: {rule: [] for rule in all_eval_rules} for k in k_values
    }
    causal_norm_active: dict[str, list[int]] = {rule: [] for rule in CAUSAL_EXTENSION_RULES}
    hist_raw_s: list[float] = []
    hist_res_s: list[float] = []
    hist_y: list[float] = []
    hist_g: list[str] = []
    pitch_share_by_year: dict[str, float] = {}
    cohort_weight_history: dict[int, dict[str, dict[str, list[float]]]] = {
        k: {
            rule: {"new_pitch_insample": [], "postpub_live": []}
            for rule in all_eval_rules
        }
        for k in k_values
    }
    oos_months_all: list[pd.Timestamp] = []
    valid_oos_years: list[int] = []
    last_summary: CandidateSummary | None = None

    for yr in oos_years:
        oos_mask = common_idx.year == yr
        fac_oos = fac.loc[oos_mask]
        bm_oos_arr = bm.loc[oos_mask].to_numpy(dtype=np.float64)

        summaries: list[CandidateSummary] = []
        cid_to_factor: dict[str, str] = {}
        cid_to_cohort: dict[str, str] = {}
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
            r_oos = fac_oos[col].to_numpy(dtype=np.float64)
            if not bool(np.isfinite(r_oos).all()):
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
            dev_ret_for_corr[cid] = fac.loc[common_idx.year < yr, col].iloc[-36:]
            bc_clean = bcorr_dev if math.isfinite(bcorr_dev) else 0.0
            coh_stats[coh_name].append((sr_dev, ir_dev, bc_clean))

            oos_sr = _sharpe_ann(r_oos)
            oos_alpha_ann, oos_ir, _, _ = ols_factor_alpha(r_oos, bm_oos_arr)
            oos_hedged_alpha_ann = (
                float(np.mean(r_oos - bm_oos_arr @ dev_betas) * 12.0)
                if dev_betas is not None
                else float("nan")
            )
            if math.isfinite(oos_alpha_ann):
                panel_records.append(
                    {
                        "year": yr,
                        "cohort": coh_name,
                        "factor": col,
                        "dev_sharpe": sr_dev,
                        "dev_ff6_ir": ir_dev,
                        "dev_r2": r2_dev,
                        "dev_bench_corr": bcorr_dev if math.isfinite(bcorr_dev) else 0.0,
                        "oos_mean_ann": float(np.mean(r_oos) * 12.0),
                        "oos_sharpe": oos_sr,
                        "oos_ff6_alpha_ann": oos_alpha_ann,
                        "oos_ff6_ir": oos_ir,
                        "oos_hedged_alpha_ann": oos_hedged_alpha_ann,
                    }
                )

        if len(summaries) < max(k_values) + 5:
            continue

        n_pitch_yr = len(coh_stats["new_pitch_insample"])
        n_live_yr = len(coh_stats["postpub_live"])
        pitch_share_by_year[str(yr)] = float(n_pitch_yr / max(n_pitch_yr + n_live_yr, 1))
        both_large = n_pitch_yr >= 15 and n_live_yr >= 15

        # Strictly causal ex-ante gate: require >=15 factors per cohort (avoids tiny-cohort
        # z-score amplification in 2018-2020) and lagged C_B < C_B* (warm-up default True under
        # observable pitch-vs-live protocol mismatch)
        if not both_large:
            use_norm_raw = False
            use_norm_res = False
        else:
            use_norm_raw = _eval_causal_lagged_gate(
                hist_raw_s, hist_y, hist_g, min_obs=150, default_during_warmup=True
            )
            use_norm_res = _eval_causal_lagged_gate(
                hist_res_s, hist_y, hist_g, min_obs=150, default_during_warmup=True
            )
        causal_norm_active["causal_adaptive_raw"].append(int(use_norm_raw))
        causal_norm_active["causal_adaptive_res"].append(int(use_norm_res))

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

        dev_corr_df = pd.DataFrame(dev_ret_for_corr).corr(method="spearman").fillna(0.0)
        corr_lookup: dict[tuple[str, str], float] = {}
        cols_c = list(dev_corr_df.columns)
        mat_c = dev_corr_df.to_numpy(dtype=np.float64)
        for i, ci in enumerate(cols_c):
            for j, cj in enumerate(cols_c):
                corr_lookup[(ci, cj)] = float(mat_c[i, j])

        for k in k_values:
            for rule in all_eval_rules:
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
                else:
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
                new_w: dict[str, float] = {}
                coh_w = {"new_pitch_insample": 0.0, "postpub_live": 0.0}
                for cid, wt in zip(sel_ids_t, sel_wts_t, strict=True):
                    fn = cid_to_factor[cid]
                    new_w[fn] = new_w.get(fn, 0.0) + float(wt)
                    coh_w[cid_to_cohort[cid]] += float(wt)
                tot_w = sum(new_w.values())
                if tot_w > 0:
                    new_w = {fn: wt / tot_w for fn, wt in new_w.items()}
                for cname in coh_w:
                    cohort_weight_history[k][rule][cname].append(coh_w[cname])

                old_w = prev_weights[k][rule]
                all_keys = set(old_w) | set(new_w)
                rebal_to = 0.5 * sum(
                    abs(new_w.get(fn, 0.0) - old_w.get(fn, 0.0)) for fn in all_keys
                )
                prev_weights[k][rule] = new_w

                sel_ids = list(sel_ids_t)
                r_sub = np.eye(len(sel_ids), dtype=np.float64)
                for i in range(len(sel_ids)):
                    for j in range(len(sel_ids)):
                        r_sub[i, j] = corr_lookup.get(
                            (sel_ids[i], sel_ids[j]), 1.0 if i == j else 0.0
                        )
                neff_history[k][rule].append(
                    effective_number_of_bets(
                        r_sub, weights=np.asarray(sel_wts_t, dtype=np.float64)
                    )["n_eff_bets"]
                )

                known_w = sum(wt for fn, wt in new_w.items() if fn in monthly_map)
                if known_w > 1e-12:
                    m_share = (
                        sum(wt for fn, wt in new_w.items() if monthly_map.get(fn, False))
                        / known_w
                    )
                    monthly_rebal_history[k][rule].append(float(m_share))

                sel_factors = list(new_w.keys())
                sel_w_vec = np.asarray([new_w[fn] for fn in sel_factors], dtype=np.float64)
                monthly_r = fac_oos[sel_factors].to_numpy(dtype=np.float64) @ sel_w_vec
                for m_idx in range(12):
                    port_returns[k][rule].append(float(monthly_r[m_idx]))
                    port_turnovers[k][rule].append(float(rebal_to if m_idx == 0 else 0.0))

        # Update causal lagged history ONLY AFTER year yr completes and only when both cohorts exist
        if both_large:
            for rec in panel_records:
                if rec["year"] == yr and math.isfinite(rec["oos_ff6_alpha_ann"]):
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
        port_returns=port_returns,
        port_turnovers=port_turnovers,
        neff_history=neff_history,
        monthly_rebal_history=monthly_rebal_history,
        causal_norm_active=causal_norm_active,
        cohort_weight_history=cohort_weight_history,
        pitch_share_by_year=pitch_share_by_year,
        k_values=k_values,
        n_boot=n_boot,
        seed=seed,
        last_summary=last_summary,
    )
