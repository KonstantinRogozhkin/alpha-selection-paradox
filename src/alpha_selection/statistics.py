"""Statistical inference for cross-sectional alpha selection.

Implements:
- Exact Law of Total Covariance decomposition for Simpson's paradox (Proposition 1).
- Politis-Romano (1994) stationary time-block bootstrap for cross-sectionally and
  serially dependent performance series.
- Ledoit-Wolf (2008) HAC-robust test for difference in Sharpe ratios.
- Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).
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
    # Exact Proposition 1 correlation-attenuation threshold:
    # Corr(S - mu_{S,g}, Y) > Corr(S, Y)  iff  C_B < C_W * (sqrt(1 + V_{S,B} / V_{S,W}) - 1)
    cb_attenuation_threshold = (
        within_cov * (math.sqrt(1.0 + score_var_ratio) - 1.0)
        if math.isfinite(score_var_ratio)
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
    # Two-sided bootstrap p-value around 0 via centered distribution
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
    n_trials: int,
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

    n_eff = max(int(n_trials), 1)
    if n_eff <= 1:
        sr0_per_period = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
        expected_max_z = (1.0 - euler_gamma) * z1 + euler_gamma * z2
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
    """
    mat = np.asarray(performance_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("performance_matrix must be 2D with at least 2 models.")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 4.")

    t_len, n_models = mat.shape
    block_size = t_len // n_splits
    if block_size < 2:
        raise ValueError(f"Not enough periods ({t_len}) for {n_splits} splits.")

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
        oos_blocks = sorted(all_idx - set(is_blocks))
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
        "n_combinations": float(len(combos)),
        "pbo": float(np.mean(logits_arr < 0.0)),
        "median_logit": float(np.median(logits_arr)),
        "mean_oos_relative_rank": float(np.mean(oos_rel_ranks)),
    }
