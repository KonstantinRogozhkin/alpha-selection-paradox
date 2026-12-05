"""Public cross-sectional scoring and portfolio performance metrics.

All scoring formulas implement the public open-source Numerai v6 specifications
(verified against ``numerai-tools`` in ``tests/test_metrics.py``) plus standard
portfolio risk/return metrics for real-market economic replication.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def tie_kept_rank(values: np.ndarray) -> np.ndarray:
    """Return tie-averaged percentile ranks strictly inside (0, 1)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()
    ranks = stats.rankdata(arr, method="average")
    return (ranks - 0.5) / float(n)


def gaussianize(values: np.ndarray) -> np.ndarray:
    """Map values via tie-kept percentile ranks to standard normal quantiles.

    Matches ``numerai_tools.scoring.gaussian(tie_kept_rank(...))`` exactly.
    """
    return np.asarray(stats.norm.ppf(tie_kept_rank(values)), dtype=np.float64)


def numerai_corr(preds: np.ndarray, targets: np.ndarray) -> float:
    """Official public Numerai v6 tail-weighted correlation (``numerai_corr``)."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    p = p[mask]
    y = y[mask]
    gauss_p = stats.norm.ppf(tie_kept_rank(p))
    y_centered = y - float(np.mean(y))
    p15 = np.sign(gauss_p) * (np.abs(gauss_p) ** 1.5)
    y15 = np.sign(y_centered) * (np.abs(y_centered) ** 1.5)
    p_std = float(np.std(p15))
    y_std = float(np.std(y15))
    if p_std == 0.0 or y_std == 0.0:
        return 0.0
    return float(np.corrcoef(p15, y15)[0, 1])


def correlation_contribution(
    preds: np.ndarray,
    benchmark: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Official public Numerai Benchmark/Meta Model Contribution (``correlation_contribution``).

    Matches ``numerai_tools.scoring.correlation_contribution``:
    1. Gaussianize tie-kept ranks of predictions and benchmark (zero mean, unit std).
    2. Orthogonalize predictions with respect to benchmark.
    3. Center targets (scaled to zero mean; if targets lie in ``[0, 1]`` Numerai's
       standard ``4 * (y - 0.5)`` scaling is equivalent up to constant factor 4 —
       note: ``numerai_tools`` uses raw ``live_targets - mean`` or ``[-2, 2]``;
       ``tests/test_metrics.py`` enforces exact parity with ``numerai_tools``).
    """
    p = np.asarray(preds, dtype=np.float64)
    m = np.asarray(benchmark, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(m) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return float("nan")
    p_g = gaussianize(p[mask])
    m_g = gaussianize(m[mask])
    denom = float(np.dot(m_g, m_g))
    if denom == 0.0:
        return 0.0
    neutral_p = p_g - (float(np.dot(m_g, p_g)) / denom) * m_g
    # Match numerai_tools.scoring.contribution_scores: targets in [0, 1] scale to [-2, 2]
    y_vals = y[mask]
    if float(np.min(y_vals)) >= 0.0 and float(np.max(y_vals)) <= 1.0:
        y_vals = y_vals * 4.0
    y_centered = y_vals - float(np.mean(y_vals))
    return float(np.dot(y_centered, neutral_p) / float(n))


def per_era_scores(
    preds_df: pd.DataFrame,
    targets: pd.Series,
    benchmark: pd.Series,
    dates: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Compute per-era CORR, BMC, and Spearman prediction-benchmark correlation.

    Parameters
    ----------
    preds_df : pd.DataFrame
        Candidate predictions indexed identically to ``targets``, ``benchmark``, ``dates``.
    targets, benchmark, dates : pd.Series
        Aligned target values, benchmark predictions, and era/date identifiers.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys ``"corr"``, ``"bmc"``, ``"bench_corr"`` — each DataFrame indexed by sorted
        unique dates with columns equal to ``preds_df.columns``.
    """
    cols = list(preds_df.columns)
    unique_dates = sorted(pd.unique(dates))
    corr_rows: list[list[float]] = []
    bmc_rows: list[list[float]] = []
    bcorr_rows: list[list[float]] = []

    date_arr = dates.to_numpy()
    target_arr = targets.to_numpy(dtype=np.float64)
    bench_arr = benchmark.to_numpy(dtype=np.float64)
    pred_mat = preds_df.to_numpy(dtype=np.float64)

    # Pre-group row indices by date in O(N)
    grouped_idx: dict[object, list[int]] = {d: [] for d in unique_dates}
    for idx, d in enumerate(date_arr):
        grouped_idx[d].append(idx)

    for d in unique_dates:
        ix = np.asarray(grouped_idx[d], dtype=np.int64)
        y = target_arr[ix]
        m = bench_arr[ix]
        valid_ym = np.isfinite(y) & np.isfinite(m)
        if int(valid_ym.sum()) < 3:
            nan_row = [float("nan")] * len(cols)
            corr_rows.append(nan_row)
            bmc_rows.append(nan_row)
            bcorr_rows.append(nan_row)
            continue

        y_v = y[valid_ym]
        m_v = m[valid_ym]
        p_block = pred_mat[ix][valid_ym]
        n = y_v.shape[0]

        # Precompute era-level target and benchmark transforms once across all models
        y_c = y_v - float(np.mean(y_v))
        y15 = np.sign(y_c) * (np.abs(y_c) ** 1.5)
        y15_c = y15 - float(np.mean(y15))
        y15_norm = float(np.linalg.norm(y15_c))

        y_bmc = y_v * 4.0 if (float(np.min(y_v)) >= 0.0 and float(np.max(y_v)) <= 1.0) else y_v
        y_bmc_c = y_bmc - float(np.mean(y_bmc))

        m_rank = tie_kept_rank(m_v)
        m_g = gaussianize(m_v)
        m_dot = float(np.dot(m_g, m_g))
        m_rank_c = m_rank - float(np.mean(m_rank))
        m_rank_norm = float(np.linalg.norm(m_rank_c))

        c_row: list[float] = []
        b_row: list[float] = []
        bc_row: list[float] = []

        for j in range(len(cols)):
            pj = p_block[:, j]
            if not np.all(np.isfinite(pj)):
                c_row.append(numerai_corr(pj, y_v))
                b_row.append(correlation_contribution(pj, m_v, y_v))
                mask_j = np.isfinite(pj)
                if int(mask_j.sum()) >= 3:
                    bc_row.append(float(stats.spearmanr(pj[mask_j], m_v[mask_j]).statistic))
                else:
                    bc_row.append(float("nan"))
                continue

            u_j = tie_kept_rank(pj)
            z_j = np.asarray(stats.norm.ppf(u_j), dtype=np.float64)
            # CORR
            p15 = np.sign(z_j) * (np.abs(z_j) ** 1.5)
            p15_c = p15 - float(np.mean(p15))
            p15_norm = float(np.linalg.norm(p15_c))
            if p15_norm == 0.0 or y15_norm == 0.0:
                c_row.append(0.0)
            else:
                c_row.append(float(np.dot(p15_c, y15_c) / (p15_norm * y15_norm)))

            # BMC (exact parity with numerai_tools.scoring.correlation_contribution)
            neutral_p = z_j - (float(np.dot(m_g, z_j)) / m_dot) * m_g if m_dot > 0.0 else z_j
            b_row.append(float(np.dot(y_bmc_c, neutral_p) / float(n)))

            # Spearman(pred, benchmark)
            u_c = u_j - float(np.mean(u_j))
            u_norm = float(np.linalg.norm(u_c))
            if u_norm == 0.0 or m_rank_norm == 0.0:
                bc_row.append(0.0)
            else:
                bc_row.append(float(np.dot(u_c, m_rank_c) / (u_norm * m_rank_norm)))

        corr_rows.append(c_row)
        bmc_rows.append(b_row)
        bcorr_rows.append(bc_row)

    idx_dates = pd.Index(unique_dates, name="date")
    return {
        "corr": pd.DataFrame(corr_rows, index=idx_dates, columns=cols),
        "bmc": pd.DataFrame(bmc_rows, index=idx_dates, columns=cols),
        "bench_corr": pd.DataFrame(bcorr_rows, index=idx_dates, columns=cols),
    }


def rank_blend(
    preds_df: pd.DataFrame,
    dates: pd.Series,
    weights: np.ndarray | None = None,
) -> pd.Series:
    """Construct a per-era percentile-rank weighted ensemble prediction."""
    n_models = preds_df.shape[1]
    if n_models == 0:
        raise ValueError("Cannot blend zero models.")
    if weights is None:
        w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n_models,) or np.sum(w) <= 0:
            raise ValueError("Weights must be positive and match column count.")
        w = w / float(np.sum(w))

    out = np.empty(len(preds_df), dtype=np.float64)
    date_arr = dates.to_numpy()
    mat = preds_df.to_numpy(dtype=np.float64)

    grouped_idx: dict[object, list[int]] = {}
    for idx, d in enumerate(date_arr):
        grouped_idx.setdefault(d, []).append(idx)

    for ix_list in grouped_idx.values():
        ix = np.asarray(ix_list, dtype=np.int64)
        block = mat[ix]
        blended = np.zeros(len(ix), dtype=np.float64)
        for j in range(n_models):
            blended += w[j] * tie_kept_rank(block[:, j])
        out[ix] = blended

    return pd.Series(out, index=preds_df.index, name="blend")


def effective_number_of_bets(
    corr_matrix: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute effective independent bets ``1 / (w^T R w)`` and spectral participation ratio."""
    r = np.asarray(corr_matrix, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != r.shape[1] or r.shape[0] == 0:
        raise ValueError("corr_matrix must be a non-empty square matrix.")
    k = r.shape[0]
    r_sym = 0.5 * (r + r.T)
    np.fill_diagonal(r_sym, 1.0)
    r_sym = np.nan_to_num(r_sym, nan=0.0)

    if weights is None:
        w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(np.sum(w))

    quad = float(w @ r_sym @ w)
    n_eff = float(1.0 / quad) if quad > 1e-12 else float(k)

    eigvals = np.linalg.eigvalsh(r_sym)
    eigvals = np.clip(eigvals, 0.0, None)
    eig_sum = float(np.sum(eigvals))
    eig_sq = float(np.sum(eigvals**2))
    n_eig = float((eig_sum**2) / eig_sq) if eig_sq > 1e-12 else 0.0

    off_diag = r_sym[~np.eye(k, dtype=bool)]
    mean_off = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0
    max_off = float(np.max(off_diag)) if off_diag.size > 0 else 0.0

    return {
        "n_nominal": float(k),
        "n_eff_bets": n_eff,
        "n_eig_participation": n_eig,
        "mean_pairwise_corr": mean_off,
        "max_pairwise_corr": max_off,
    }


def portfolio_metrics(
    returns: np.ndarray,
    turnover: np.ndarray | None = None,
    cost_bps: float = 0.0,
    periods_per_year: int = 12,
) -> dict[str, float]:
    """Compute gross and net return/risk diagnostics for an investable strategy series."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = r.shape[0]
    if t_len < 2:
        return {
            "n_periods": float(t_len),
            "cagr": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "mean_turnover": float("nan"),
        }

    if turnover is not None:
        to = np.asarray(turnover, dtype=np.float64)[:t_len]
        net_r = r - (cost_bps / 10_000.0) * to
        mean_to = float(np.mean(to))
    else:
        net_r = r
        mean_to = 0.0

    wealth = np.cumprod(1.0 + net_r)
    years = t_len / float(periods_per_year)
    cagr = float(wealth[-1] ** (1.0 / years) - 1.0) if wealth[-1] > 0 and years > 0 else -1.0
    mean_r = float(np.mean(net_r))
    std_r = float(np.std(net_r, ddof=1))
    ann_vol = std_r * math.sqrt(periods_per_year)
    sharpe = (mean_r / std_r) * math.sqrt(periods_per_year) if std_r > 0 else 0.0

    downside = net_r[net_r < 0.0]
    down_std = float(np.sqrt(np.mean(downside**2))) if downside.size > 0 else 0.0
    sortino = (mean_r / down_std) * math.sqrt(periods_per_year) if down_std > 0 else 0.0

    running_max = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    drawdowns = wealth / running_max - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = cagr / abs(max_dd) if max_dd < -1e-12 else float("nan")

    return {
        "n_periods": float(t_len),
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "mean_turnover": mean_to,
        "ann_turnover": mean_to * float(periods_per_year),
        "cost_bps": float(cost_bps),
    }
