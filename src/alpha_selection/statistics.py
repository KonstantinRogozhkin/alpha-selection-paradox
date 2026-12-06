"""Statistical inference for cross-sectional alpha selection.

Implements:
- Exact Law of Total Covariance decomposition for Simpson's paradox (Proposition 1).
- Exact Optimal Continuous Adaptive Cohort Shrinkage (Proposition 3).
- Politis-Romano (1994) stationary time-block bootstrap for cross-sectionally and
  serially dependent performance series.
- Ledoit-Wolf (2008) HAC-robust test for difference in Sharpe ratios.
- Lo (2002) autocorrelation-adjusted Sharpe ratio via Newey-West long-run variance.
- Effective number of independent trials (spectral participation ratio) and
  Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014; Lopez de Prado & Lewis, 2019).
- Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting
  (Bailey et al., 2017).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
from scipy import stats


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def adaptive_cohort_shrinkage_scores(
    scores: np.ndarray,
    cohorts: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Compute Proposition 3 continuously shrunk cohort scores.

    For finite observations with grand mean ``mu_S`` and cohort means ``mu_{S,g}``:

        S^(lam)_i = (S_i - mu_{S,g(i)}) + lam * (mu_{S,g(i)} - mu_S)

    Special cases:
    - ``lam = 0.0`` recovers exact within-cohort centering ``S_i - mu_{S,g(i)}``.
    - ``lam = 1.0`` recovers grand-mean-centered pooled scores ``S_i - mu_S``.
    """
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(cohorts)
    if s.shape != g.shape or s.ndim != 1:
        raise ValueError("scores and cohorts must be 1D arrays of identical length.")
    if not math.isfinite(lam):
        raise ValueError("lam must be finite.")

    out = np.full_like(s, np.nan, dtype=np.float64)
    mask = np.isfinite(s)
    if not np.any(mask):
        return out

    mu_s = float(np.mean(s[mask]))
    for grp in np.unique(g[mask]):
        idx = mask & (g == grp)
        mu_g = float(np.mean(s[idx]))
        out[idx] = (s[idx] - mu_g) + float(lam) * (mu_g - mu_s)
    return out


def hierarchical_empirical_bayes_scores(
    scores: np.ndarray,
    cohorts: np.ndarray,
    *,
    obs_counts: np.ndarray | None = None,
    period_scale: float = 12.0,
) -> np.ndarray:
    """James-Stein / Hierarchical Empirical-Bayes variance-component shrinkage baseline.

    Inspired by Jensen, Kelly & Pedersen (2023), using strictly pre-rebalance DEV scores
    ``S`` grouped by cohorts ``g`` (zero OOS outcome supervision):

    1. Between-cohort shrinkage of cohort mean ``mu_{S,g}`` toward grand mean ``mu_S``:
       ``B_g = tau_B^2 / (tau_B^2 + tau_W^2 / n_g)`` and
       ``mu_hat_g^{EB} = mu_S + B_g * (mu_{S,g} - mu_S)``.
    2. Within-cohort candidate shrinkage toward ``mu_hat_g^{EB}``:
       - When ``obs_counts`` (``T_i``, e.g. DEV months) is provided, uses exact sampling
         error variance ``sigma_{err,i}^2 = period_scale / T_i`` (e.g. ``12 / T_i`` for
         annualized Sharpe / FF6 IR) and positive-part cohort signal variance
         ``tau_g^2 = max(v_g - mean(sigma_{err,g}^2), 0.05 * max(v_g, 1e-6))``, giving
         reliability ``w_i = tau_g^2 / (tau_g^2 + sigma_{err,i}^2)``.
       - When ``obs_counts`` is ``None``, falls back to excess-dispersion shrinkage
         ``w_g = V_{S,W} / max(v_g, V_{S,W})``.
    """
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(cohorts)
    if s.shape != g.shape or s.ndim != 1:
        raise ValueError("scores and cohorts must be 1D arrays of identical length.")
    t_arr: np.ndarray | None = None
    if obs_counts is not None:
        t_arr = np.asarray(obs_counts, dtype=np.float64)
        if t_arr.shape != s.shape:
            raise ValueError("obs_counts must match scores shape.")

    out = np.full_like(s, np.nan, dtype=np.float64)
    mask = np.isfinite(s)
    n_tot = int(np.sum(mask))
    if n_tot == 0:
        return out

    mu_s = float(np.mean(s[mask]))
    unique_g = np.unique(g[mask])
    n_cohorts = int(unique_g.size)
    cohort_info: list[tuple[np.ndarray, int, float, float]] = []
    v_sw = 0.0
    v_sb = 0.0
    for grp in unique_g:
        idx = mask & (g == grp)
        sg = s[idx]
        ng = int(sg.size)
        pg = ng / float(n_tot)
        mu_g = float(np.mean(sg))
        var_g = float(np.mean((sg - mu_g) ** 2))
        v_sw += pg * var_g
        v_sb += pg * ((mu_g - mu_s) ** 2)
        cohort_info.append((idx, ng, mu_g, var_g))

    if t_arr is not None:
        tau_b_sq = max(v_sb - (float(max(n_cohorts - 1, 0)) / float(n_tot)) * v_sw, 0.0)
        for idx, ng, mu_g, var_g in cohort_info:
            denom_b = tau_b_sq + (v_sw / float(ng))
            b_g = (tau_b_sq / denom_b) if denom_b > 1e-18 else 0.0
            mu_eb = mu_s + b_g * (mu_g - mu_s)
            t_g = np.maximum(np.nan_to_num(t_arr[idx], nan=36.0), 12.0)
            err_var = float(period_scale) / t_g
            mean_err = float(np.mean(err_var))
            tau_g_sq = max(var_g - mean_err, 0.05 * max(var_g, 1e-6))
            rel = tau_g_sq / (tau_g_sq + err_var)
            out[idx] = mu_eb + rel * (s[idx] - mu_eb)
        return out

    for idx, ng, mu_g, var_g in cohort_info:
        denom_b = v_sb + v_sw / float(ng)
        b_g = (v_sb / denom_b) if denom_b > 1e-18 else 0.0
        mu_eb = mu_s + b_g * (mu_g - mu_s)
        w_g = (v_sw / max(var_g, v_sw)) if (v_sw > 1e-18 and var_g > 1e-18) else 1.0
        out[idx] = mu_eb + w_g * (s[idx] - mu_g)
    return out


def simpson_covariance_decomposition(
    scores: np.ndarray,
    outcomes: np.ndarray,
    cohorts: np.ndarray,
) -> dict[str, object]:
    """Exact Law of Total Covariance decomposition across cohorts (Proposition 1).

    Verifies ``Cov(s, y) = E_g[Cov(s, y | g)] + Cov_g(E[s | g], E[y | g])`` using
    population covariance (``ddof=0``) so the identity holds exactly to machine precision.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    g = np.asarray(cohorts)
    mask = np.isfinite(s) & np.isfinite(y)
    s, y, g = s[mask], y[mask], g[mask]
    n = len(s)
    if n < 3:
        raise ValueError("At least 3 finite observations are required.")

    mu_s = float(np.mean(s))
    mu_y = float(np.mean(y))
    total_cov = float(np.mean((s - mu_s) * (y - mu_y)))

    unique_g = sorted(np.unique(g).tolist())
    within_cov = 0.0
    between_cov = 0.0
    within_score_var = 0.0
    between_score_var = 0.0
    per_cohort: dict[str, dict[str, float]] = {}
    weighted_within_spearman = 0.0
    weight_sum = 0.0
    s_centered = np.empty_like(s)

    for grp in unique_g:
        idx = g == grp
        sg = s[idx]
        yg = y[idx]
        ng = len(sg)
        pg = ng / float(n)
        ms_g = float(np.mean(sg))
        my_g = float(np.mean(yg))
        s_centered[idx] = sg - ms_g
        cov_g = float(np.mean((sg - ms_g) * (yg - my_g)))
        var_sg = float(np.mean((sg - ms_g) ** 2))
        within_cov += pg * cov_g
        between_cov += pg * (ms_g - mu_s) * (my_g - mu_y)
        within_score_var += pg * var_sg
        between_score_var += pg * ((ms_g - mu_s) ** 2)

        rho_g = _safe_spearman(sg, yg)
        r_g = _safe_pearson(sg, yg)
        if math.isfinite(rho_g):
            weighted_within_spearman += ng * rho_g
            weight_sum += ng

        per_cohort[str(grp)] = {
            "n": float(ng),
            "mean_score": ms_g,
            "mean_outcome": my_g,
            "score_var": var_sg,
            "cov": cov_g,
            "pearson_r": r_g,
            "spearman_rho": rho_g,
        }

    total_score_var = float(np.mean((s - mu_s) ** 2))
    score_var_ratio = (
        between_score_var / within_score_var if within_score_var > 1e-18 else float("nan")
    )
    # Exact Proposition 1 correlation-attenuation threshold (valid strictly when C_W > 0):
    # Corr(S - mu_{S,g}, Y) > Corr(S, Y)  iff  C_B < C_W * (sqrt(1 + V_{S,B} / V_{S,W}) - 1)
    cb_attenuation_threshold = (
        within_cov * (math.sqrt(1.0 + score_var_ratio) - 1.0)
        if within_cov > 0.0 and within_score_var > 1e-18 and math.isfinite(score_var_ratio)
        else float("nan")
    )

    # Exact Proposition 3 optimal continuous cohort shrinkage weight in [0, 1]:
    # argmax_{lam in [0, 1]} Corr((S - mu_{S,g}) + lam * (mu_{S,g} - mu_S), Y)
    lambda_star = (
        float(
            np.clip(
                (between_cov * within_score_var) / (within_cov * between_score_var),
                0.0,
                1.0,
            )
        )
        if within_cov > 0.0 and between_score_var > 1e-18
        else float("nan")
    )
    shrinkage_optimal_r = (
        _safe_pearson(adaptive_cohort_shrinkage_scores(s, g, lambda_star), y)
        if math.isfinite(lambda_star)
        else float("nan")
    )

    pooled_r = _safe_pearson(s, y)
    cohort_centered_r = _safe_pearson(s_centered, y)
    pooled_rho = _safe_spearman(s, y)
    avg_within_rho = weighted_within_spearman / weight_sum if weight_sum > 0 else float("nan")
    sign_reversal = bool(math.isfinite(pooled_r) and total_cov < 0.0 and within_cov > 0.0)
    variance_attenuation = bool(
        math.isfinite(cb_attenuation_threshold)
        and within_cov > 0.0
        and between_cov < cb_attenuation_threshold
    )

    return {
        "n": int(n),
        "n_cohorts": len(unique_g),
        "total_cov": total_cov,
        "within_cov": within_cov,
        "between_cov": between_cov,
        "identity_error": abs(total_cov - (within_cov + between_cov)),
        "total_score_var": total_score_var,
        "within_score_var": within_score_var,
        "between_score_var": between_score_var,
        "score_var_identity_error": abs(total_score_var - (within_score_var + between_score_var)),
        "score_var_ratio": score_var_ratio,
        "cb_attenuation_threshold": cb_attenuation_threshold,
        "variance_attenuation": variance_attenuation,
        "lambda_star": lambda_star,
        "shrinkage_optimal_pearson_r": shrinkage_optimal_r,
        "pooled_pearson_r": pooled_r,
        "cohort_centered_pearson_r": cohort_centered_r,
        "pooled_spearman_rho": pooled_rho,
        "weighted_within_spearman_rho": avg_within_rho,
        "within_minus_pooled_spearman": (
            avg_within_rho - pooled_rho
            if math.isfinite(avg_within_rho) and math.isfinite(pooled_rho)
            else float("nan")
        ),
        "sign_reversal": sign_reversal,
        "cohorts": per_cohort,
    }


def optimal_cohort_shrinkage_lambda(
    scores: np.ndarray,
    outcomes: np.ndarray,
    cohorts: np.ndarray,
) -> dict[str, float]:
    """Exact optimal continuous cohort-mean shrinkage ``lambda*`` (Proposition 3).

    Maximizes ``Corr(S^(lambda), Y)`` over ``lambda in [0, 1]`` where
    ``S^(lambda) = (S - mu_{S,g}) + lambda * (mu_{S,g} - mu_S)``.
    Closed-form optimum:
    ``lambda* = clip((C_B * V_{S,W}) / (C_W * V_{S,B}), 0, 1)`` when ``C_W > 0, V_{S,B} > 0``;
    otherwise ``0.0`` when ``C_B <= 0`` and ``1.0`` when ``C_W <= 0, C_B > 0``.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    g = np.asarray(cohorts)
    mask = np.isfinite(s) & np.isfinite(y)
    s, y, g = s[mask], y[mask], g[mask]
    if len(s) < 3:
        raise ValueError("At least 3 finite observations are required.")

    dec = simpson_covariance_decomposition(s, y, g)
    cw = float(dec["within_cov"])  # type: ignore[arg-type]
    cb = float(dec["between_cov"])  # type: ignore[arg-type]
    v_sw = float(dec["within_score_var"])  # type: ignore[arg-type]
    v_sb = float(dec["between_score_var"])  # type: ignore[arg-type]
    pooled_r = float(dec["pooled_pearson_r"])  # type: ignore[arg-type]
    centered_r = float(dec["cohort_centered_pearson_r"])  # type: ignore[arg-type]

    if cw > 0.0 and v_sb > 1e-18:
        raw_lambda = (cb * v_sw) / (cw * v_sb)
        lambda_star = float(np.clip(raw_lambda, 0.0, 1.0))
    elif cb <= 0.0:
        raw_lambda = float("nan")
        lambda_star = 0.0
    elif cw <= 0.0 and cb > 0.0:
        raw_lambda = float("nan")
        lambda_star = 1.0
    else:
        raw_lambda = float("nan")
        lambda_star = 0.0

    mu_s = float(np.mean(s))
    mu_sg = np.empty_like(s)
    for grp in np.unique(g):
        idx = g == grp
        mu_sg[idx] = float(np.mean(s[idx]))

    s_shrunk = (s - mu_sg) + lambda_star * (mu_sg - mu_s)
    shrunk_r = _safe_pearson(s_shrunk, y)
    shrunk_rho = _safe_spearman(s_shrunk, y)
    best_endpoint = (
        max(pooled_r, centered_r)
        if math.isfinite(pooled_r) and math.isfinite(centered_r)
        else float("nan")
    )

    return {
        "lambda_star": lambda_star,
        "lambda_unconstrained": raw_lambda,
        "within_cov": cw,
        "between_cov": cb,
        "within_score_var": v_sw,
        "between_score_var": v_sb,
        "pooled_pearson_r": pooled_r,
        "cohort_centered_pearson_r": centered_r,
        "shrunk_pearson_r": shrunk_r,
        "shrunk_spearman_rho": shrunk_rho,
        "gain_over_best_endpoint": (
            shrunk_r - best_endpoint
            if math.isfinite(shrunk_r) and math.isfinite(best_endpoint)
            else float("nan")
        ),
    }


def _pairwise_corr_matrix(mat: np.ndarray, *, min_periods: int = 6) -> np.ndarray:
    """Compute pairwise Pearson correlation matrix for ``(T, N)`` observations with NaNs."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("Input matrix must be 2D with at least one column.")

    # Filter out columns without variance or sufficient finite observations
    valid_cols: list[int] = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        fin = col[np.isfinite(col)]
        if fin.size >= min_periods and float(np.std(fin, ddof=1)) > 1e-12:
            valid_cols.append(j)
    if not valid_cols:
        raise ValueError("No valid non-constant columns with sufficient finite observations.")

    sub = arr[:, valid_cols]
    k = sub.shape[1]
    if k == 1:
        return np.ones((1, 1), dtype=np.float64)

    if bool(np.all(np.isfinite(sub))):
        r = np.corrcoef(sub, rowvar=False)
        return np.atleast_2d(np.asarray(r, dtype=np.float64))

    fin_mask = np.isfinite(sub)
    complete_idx = np.where(np.all(fin_mask, axis=0))[0]
    incomplete_idx = np.where(~np.all(fin_mask, axis=0))[0]

    r = np.eye(k, dtype=np.float64)
    if complete_idx.size >= 2:
        r_comp = np.corrcoef(sub[:, complete_idx], rowvar=False)
        r[np.ix_(complete_idx, complete_idx)] = r_comp

    for i in incomplete_idx:
        xi = sub[:, i]
        mi = fin_mask[:, i]
        for j in range(k):
            if j == i:
                continue
            overlap = mi & fin_mask[:, j]
            if int(overlap.sum()) < min_periods:
                val = 0.0
            else:
                xo = xi[overlap]
                yo = sub[overlap, j]
                sx = float(np.std(xo))
                sy = float(np.std(yo))
                val = float(np.corrcoef(xo, yo)[0, 1]) if sx > 1e-12 and sy > 1e-12 else 0.0
            r[i, j] = val
            r[j, i] = val
    return r


def _looks_like_corr_matrix(arr: np.ndarray) -> bool:
    """Return True if ``arr`` is a square symmetric matrix with unit diagonal in [-1, 1]."""
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        return False
    diag = np.diag(arr)
    if not np.all(np.isfinite(diag)) or not np.allclose(diag, 1.0, atol=1e-6):
        return False
    fin = arr[np.isfinite(arr)]
    if fin.size == 0 or float(np.max(np.abs(fin))) > 1.0 + 1e-6:
        return False
    return bool(np.allclose(arr, arr.T, atol=1e-6, equal_nan=True))


def effective_independent_trials(
    corr_or_returns: np.ndarray,
    *,
    is_corr_matrix: bool | None = None,
    min_periods: int = 6,
) -> dict[str, float]:
    """Effective number of independent trials via spectral participation ratio.

    Computes ``N_eff,trials = (sum_k lambda_k)^2 / (sum_k lambda_k^2)`` from the
    eigenvalues of the correlation matrix of trial return/signal series, providing a
    correlation-adjusted trial count for honest Deflated Sharpe Ratio inference
    (Bailey & Lopez de Prado, 2014; Lopez de Prado & Lewis, 2019).
    """
    arr = np.asarray(corr_or_returns, dtype=np.float64)
    treat_as_corr = _looks_like_corr_matrix(arr) if is_corr_matrix is None else is_corr_matrix
    if treat_as_corr:
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
            raise ValueError("Correlation matrix must be a non-empty square 2D array.")
        r = arr.copy()
    else:
        r = _pairwise_corr_matrix(arr, min_periods=min_periods)

    k = r.shape[0]
    r_sym = 0.5 * (r + r.T)
    r_sym = np.nan_to_num(r_sym, nan=0.0)
    np.fill_diagonal(r_sym, 1.0)

    eigvals = np.linalg.eigvalsh(r_sym)
    eigvals = np.clip(eigvals, 0.0, None)
    eig_sum = float(np.sum(eigvals))
    if eig_sum <= 1e-18:
        n_eff = 1.0
        top_share = 1.0
    else:
        # Preserve exact trace = k after clipping any numerical negative eigenvalues
        eigvals_norm = eigvals * (float(k) / eig_sum)
        eig_sq = float(np.sum(eigvals_norm**2))
        n_eff = float((float(k) ** 2) / eig_sq) if eig_sq > 1e-18 else float(k)
        n_eff = float(np.clip(n_eff, 1.0, float(k)))
        top_share = float(np.max(eigvals_norm) / float(k))

    off_diag = r_sym[~np.eye(k, dtype=bool)]
    mean_off = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0
    mean_abs_off = float(np.mean(np.abs(off_diag))) if off_diag.size > 0 else 0.0

    return {
        "n_nominal_trials": float(k),
        "n_eff_trials": n_eff,
        "n_eff_trials_int": float(max(1, int(round(n_eff)))),
        "mean_offdiag_corr": mean_off,
        "mean_abs_offdiag_corr": mean_abs_off,
        "top_eigenvalue_share": top_share,
    }


def lo_autocorr_adjusted_sharpe(
    returns: np.ndarray,
    *,
    periods_per_year: int = 12,
    lags: int | None = None,
) -> dict[str, float]:
    """Lo (2002) autocorrelation-adjusted annualized Sharpe via Newey-West LRV.

    Uses the Bartlett-kernel Newey-West long-run variance estimator ``omega_NW^2`` with
    configurable ``lags``. When ``lags == periods_per_year - 1`` (e.g. ``lags=11`` for
    monthly data), the Bartlett weights ``1 - k / q`` match Lo (2002) Eq. (14) exactly.
    When ``lags == 0``, the estimate reduces identically to the standard i.i.d. Sharpe.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = int(r.size)
    if t_len < 6:
        return {
            "n": float(t_len),
            "lags": float("nan"),
            "iid_sharpe": float("nan"),
            "lo_sharpe": float("nan"),
            "ann_vol_iid": float("nan"),
            "ann_vol_lo": float("nan"),
            "lrv_variance_ratio": float("nan"),
            "rho_1": float("nan"),
        }

    mu = float(np.mean(r))
    sd_iid = float(np.std(r, ddof=1))
    scale = math.sqrt(float(periods_per_year))
    ann_vol_iid = sd_iid * scale
    iid_sr = (mu / sd_iid) * scale if sd_iid > 1e-15 else 0.0

    if lags is None:
        lags_used = max(1, int(round(4.0 * (t_len / 100.0) ** (2.0 / 9.0))))
    else:
        if lags < 0:
            raise ValueError("lags must be >= 0.")
        lags_used = int(lags)
    lags_used = min(lags_used, t_len - 1)

    rc = r - mu
    gamma0 = float(np.mean(rc**2))
    if gamma0 <= 1e-18:
        return {
            "n": float(t_len),
            "lags": float(lags_used),
            "iid_sharpe": 0.0,
            "lo_sharpe": 0.0,
            "ann_vol_iid": 0.0,
            "ann_vol_lo": 0.0,
            "lrv_variance_ratio": 1.0,
            "rho_1": 0.0,
        }

    if lags_used == 0:
        lrv_ratio = 1.0
    else:
        psi = float(_newey_west_cov(r[:, None], lags=lags_used)[0, 0])
        lrv_ratio = max(psi / gamma0, 1e-12)

    ann_vol_lo = ann_vol_iid * math.sqrt(lrv_ratio)
    lo_sr = iid_sr / math.sqrt(lrv_ratio) if ann_vol_lo > 1e-15 else 0.0

    # Sample lag-1 autocorrelation
    if t_len >= 3 and float(np.std(rc[:-1])) > 1e-15 and float(np.std(rc[1:])) > 1e-15:
        rho_1 = float(np.corrcoef(rc[:-1], rc[1:])[0, 1])
    else:
        rho_1 = 0.0

    return {
        "n": float(t_len),
        "lags": float(lags_used),
        "iid_sharpe": iid_sr,
        "lo_sharpe": lo_sr,
        "ann_vol_iid": ann_vol_iid,
        "ann_vol_lo": ann_vol_lo,
        "lrv_variance_ratio": lrv_ratio,
        "rho_1": rho_1,
    }


def lo_autocorr_sharpe(
    returns: np.ndarray,
    *,
    periods_per_year: int = 12,
    max_lag: int | None = None,
) -> dict[str, float]:
    """Alias for ``lo_autocorr_adjusted_sharpe`` with ``max_lag`` parameter."""
    return lo_autocorr_adjusted_sharpe(
        returns, periods_per_year=periods_per_year, lags=max_lag
    )


def meucci_pca_enb(
    cov_matrix: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Meucci (2009) PCA volatility-weighted Effective Number of Bets (ENB).

    Decomposes ``Sigma = V diag(lambda) V^T`` and computes variance-contribution shares
    ``p_k = (v_k^T w)^2 * lambda_k / (w^T Sigma w)`` and exponential Shannon entropy
    ``ENB = exp(-sum_k p_k ln p_k)`` clamped to ``[1.0, K]``.
    """
    cov = np.asarray(cov_matrix, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError("cov_matrix must be a non-empty square matrix.")
    k = cov.shape[0]
    if k == 1:
        return 1.0
    cov_sym = 0.5 * (cov + cov.T)
    cov_sym = np.nan_to_num(cov_sym, nan=0.0)

    if weights is None:
        w = np.full(k, 1.0 / float(k), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (k,):
            raise ValueError("weights length must match cov_matrix dimension.")
        if float(np.sum(np.abs(w))) <= 1e-18:
            return 1.0

    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals = np.clip(eigvals, 0.0, None)
    contrib = ((eigvecs.T @ w) ** 2) * eigvals
    tot_var = float(np.sum(contrib))
    if tot_var <= 1e-18:
        return 1.0
    p = contrib / tot_var
    p_pos = p[p > 1e-15]
    entropy = -float(np.sum(p_pos * np.log(p_pos)))
    return float(np.clip(math.exp(entropy), 1.0, float(k)))


def stationary_block_bootstrap_indices(
    n: int,
    mean_block_len: float = 6.0,
    n_boot: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """Generate Politis-Romano (1994) stationary block bootstrap index matrix ``(n_boot, n)``.

    Block lengths follow a geometric distribution with parameter ``p = 1 / mean_block_len``
    and circular wrap-around at index ``n``.
    """
    if n < 2:
        raise ValueError("Series length n must be >= 2.")
    if mean_block_len < 1.0:
        raise ValueError("mean_block_len must be >= 1.0.")

    rng = np.random.default_rng(seed)
    p_new = 1.0 / float(mean_block_len)
    indices = np.empty((n_boot, n), dtype=np.int64)

    starts = rng.integers(0, n, size=(n_boot, n))
    draws = rng.random(size=(n_boot, n))

    indices[:, 0] = starts[:, 0]
    for t in range(1, n):
        start_new = draws[:, t] < p_new
        indices[:, t] = np.where(start_new, starts[:, t], (indices[:, t - 1] + 1) % n)
    return indices


def time_block_bootstrap_ci(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    mean_block_len: float = 6.0,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary time-block bootstrap confidence interval along axis 0 (time periods)."""
    arr = np.asarray(data, dtype=np.float64)
    t_len = arr.shape[0]
    point = float(stat_fn(arr))
    if t_len < 4:
        return {
            "point": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "p_value_gt_zero": float("nan"),
            "n_boot_valid": 0.0,
        }

    idx_mat = stationary_block_bootstrap_indices(
        n=t_len, mean_block_len=mean_block_len, n_boot=n_boot, seed=seed
    )
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        vals[b] = float(stat_fn(arr[idx_mat[b]]))
    valid = vals[np.isfinite(vals)]
    if valid.size < 20:
        return {
            "point": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "p_value_gt_zero": float("nan"),
            "n_boot_valid": float(valid.size),
        }

    lo = float(np.percentile(valid, 100.0 * alpha / 2.0))
    hi = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(valid, ddof=1))
    # One-sided bootstrap p-value P(boot_stat <= 0) for testing H1: stat > 0
    p_gt_zero = float(np.mean(valid <= 0.0))
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "se": se,
        "p_value_gt_zero": p_gt_zero,
        "n_boot_valid": float(valid.size),
    }


def _newey_west_cov(y: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Bartlett-kernel HAC long-run covariance matrix for ``(T, d)`` centered observations."""
    t_len, _ = y.shape
    yc = y - np.mean(y, axis=0, keepdims=True)
    if lags is None:
        lags = max(1, int(round(4.0 * (t_len / 100.0) ** (2.0 / 9.0))))
    lags = min(lags, t_len - 1)
    psi = (yc.T @ yc) / float(t_len)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / float(lags + 1)
        gamma = (yc[lag:].T @ yc[:-lag]) / float(t_len)
        psi = psi + weight * (gamma + gamma.T)
    return psi


def ledoit_wolf_sharpe_test(
    r1: np.ndarray,
    r2: np.ndarray,
    *,
    periods_per_year: int = 52,
    lags: int | None = None,
) -> dict[str, float]:
    """Ledoit-Wolf (2008) HAC-robust test of ``H0: SR(r1) == SR(r2)``."""
    a = np.asarray(r1, dtype=np.float64)
    b = np.asarray(r2, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    t_len = len(a)
    if t_len < 6:
        return {
            "n": float(t_len),
            "sr1": float("nan"),
            "sr2": float("nan"),
            "delta_sr": float("nan"),
            "se": float("nan"),
            "z_stat": float("nan"),
            "p_value": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }

    mu1, mu2 = float(np.mean(a)), float(np.mean(b))
    g1, g2 = float(np.mean(a**2)), float(np.mean(b**2))
    v1 = max(g1 - mu1**2, 1e-18)
    v2 = max(g2 - mu2**2, 1e-18)

    scale = math.sqrt(float(periods_per_year))
    sr1_raw = mu1 / math.sqrt(v1)
    sr2_raw = mu2 / math.sqrt(v2)
    diff_raw = sr1_raw - sr2_raw

    # Delta-method gradient of f(mu1, mu2, g1, g2) = mu1/sqrt(g1 - mu1^2) - mu2/sqrt(g2 - mu2^2)
    grad = np.array(
        [
            g1 / (v1**1.5),
            -g2 / (v2**1.5),
            -0.5 * mu1 / (v1**1.5),
            0.5 * mu2 / (v2**1.5),
        ],
        dtype=np.float64,
    )
    z_mat = np.column_stack([a, b, a**2, b**2])
    psi = _newey_west_cov(z_mat, lags=lags)
    var_raw = max(float(grad @ psi @ grad) / float(t_len), 0.0)
    se_ann = math.sqrt(var_raw) * scale
    diff_ann = diff_raw * scale

    if se_ann <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff_ann / se_ann
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    return {
        "n": float(t_len),
        "sr1": sr1_raw * scale,
        "sr2": sr2_raw * scale,
        "delta_sr": diff_ann,
        "se": se_ann,
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_low": diff_ann - 1.96 * se_ann,
        "ci_high": diff_ann + 1.96 * se_ann,
    }


def deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int | float,
    periods_per_year: int = 52,
    trial_sr_std: float | None = None,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Computes ``P(SR* > SR_0)`` adjusted for non-normality (skewness & kurtosis) and
    selection bias across ``n_trials`` independent or effective trials.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 6 or float(np.std(r, ddof=1)) <= 1e-15:
        return {
            "n": float(t_len),
            "observed_sr": float("nan"),
            "sr_benchmark": float("nan"),
            "dsr": float("nan"),
        }

    sr_per_period = float(np.mean(r) / np.std(r, ddof=1))
    sr_ann = sr_per_period * math.sqrt(float(periods_per_year))
    skew = float(stats.skew(r, bias=False))
    # Pearson kurtosis (normal == 3.0)
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    n_eff = max(float(n_trials), 1.0)
    if n_eff <= 1.0 + 1e-12:
        sr0_per_period = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
        expected_max_z = max((1.0 - euler_gamma) * z1 + euler_gamma * z2, 0.0)
        # Default std of per-period SR under null ~ 1/sqrt(T-1) if trial variance is not provided
        sigma_sr = (
            float(trial_sr_std) / math.sqrt(float(periods_per_year))
            if trial_sr_std is not None
            else 1.0 / math.sqrt(float(t_len - 1))
        )
        sr0_per_period = sigma_sr * expected_max_z

    denom_inner = max(
        1.0 - skew * sr_per_period + ((kurt - 1.0) / 4.0) * (sr_per_period**2),
        1e-12,
    )
    z_dsr = ((sr_per_period - sr0_per_period) * math.sqrt(float(t_len - 1))) / math.sqrt(
        denom_inner
    )
    dsr_prob = float(stats.norm.cdf(z_dsr))

    return {
        "n": float(t_len),
        "n_trials": float(n_eff),
        "observed_sr": sr_ann,
        "sr_benchmark": sr0_per_period * math.sqrt(float(periods_per_year)),
        "skewness": skew,
        "kurtosis": kurt,
        "z_stat": z_dsr,
        "dsr": dsr_prob,
    }


def cscv_pbo(
    performance_matrix: np.ndarray,
    *,
    n_splits: int = 12,
    purge_gap: int = 0,
    max_combinations: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting.

    Parameters
    ----------
    performance_matrix : np.ndarray
        Matrix of shape ``(T, M)`` where entry ``(t, m)`` is period-``t`` score/return
        of candidate model ``m``.
    n_splits : int
        Even number ``S`` of equal-length chronological blocks (default 12 -> 924 pairs).
    purge_gap : int
        Number of boundary rows dropped from IS blocks immediately adjacent to OOS blocks
        (default 0 preserves standard unpurged CSCV).
    """
    mat = np.asarray(performance_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("performance_matrix must be 2D with at least 2 models.")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 4.")
    if purge_gap < 0:
        raise ValueError("purge_gap must be >= 0.")

    t_len, n_models = mat.shape
    block_size = t_len // n_splits
    if block_size < 2 or block_size - 2 * purge_gap < 1:
        raise ValueError(
            f"Not enough periods ({t_len}) for {n_splits} splits with purge_gap={purge_gap}."
        )

    trimmed = mat[: block_size * n_splits]
    blocks = trimmed.reshape(n_splits, block_size, n_models)

    half = n_splits // 2
    all_combos = list(itertools.combinations(range(n_splits), half))
    if len(all_combos) > max_combinations:
        rng = np.random.default_rng(seed)
        chosen_ix = rng.choice(len(all_combos), size=max_combinations, replace=False)
        combos = [all_combos[int(i)] for i in chosen_ix]
    else:
        combos = all_combos

    logits: list[float] = []
    oos_rel_ranks: list[float] = []
    all_idx = set(range(n_splits))

    for is_blocks in combos:
        is_set = set(is_blocks)
        oos_set = all_idx - is_set
        oos_blocks = sorted(oos_set)
        if purge_gap > 0:
            is_parts: list[np.ndarray] = []
            for b in is_blocks:
                start = purge_gap if (b - 1) in oos_set else 0
                end = block_size - purge_gap if (b + 1) in oos_set else block_size
                is_parts.append(blocks[b, start:end, :])
            is_mat = np.concatenate(is_parts, axis=0)
        else:
            is_mat = blocks[list(is_blocks)].reshape(-1, n_models)
        oos_mat = blocks[oos_blocks].reshape(-1, n_models)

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
        "n_splits": float(n_splits),
        "purge_gap": float(purge_gap),
        "n_combinations": float(len(combos)),
        "pbo": float(np.mean(logits_arr < 0.0)),
        "median_logit": float(np.median(logits_arr)),
        "mean_oos_relative_rank": float(np.mean(oos_rel_ranks)),
    }


def purged_cscv_pbo(
    performance_matrix: np.ndarray,
    *,
    n_splits: int = 12,
    purge_gap: int = 0,
    max_combinations: int = 924,
    seed: int = 42,
) -> dict[str, float]:
    """Purged CSCV-PBO wrapper dropping ``purge_gap`` boundary rows between IS and OOS."""
    return cscv_pbo(
        performance_matrix,
        n_splits=n_splits,
        purge_gap=purge_gap,
        max_combinations=max_combinations,
        seed=seed,
    )
