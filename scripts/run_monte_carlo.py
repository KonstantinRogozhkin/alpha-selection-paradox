#!/usr/bin/env python3
"""10,000-trial vectorized Monte Carlo validation suite for Propositions 1, 2, and 3.

Validates:
- MC1 (Proposition 1): Exact hurdle C_B*, pure variance attenuation at C_B = 0,
  location centering vs. variance-rescaled z-scoring under heterogeneous within-cohort
  dispersion (sigma_A = 1.0, sigma_B = 3.0), Top-K divergence rate, and exact 6-point
  deterministic counterexample.
- MC2 (Proposition 2, Part 1): Identical sqrt(1 - rho^2) relative SNR scaling across
  partial slope (alpha_perp), unnormalized BMC, and partial correlation r_{y, s_perp}
  for rho in {0.10, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98}, plus cross-candidate
  heterogeneous-rho ranking simulation (winner's curse vs. shrinkage vs. stabilization).
- MC3 (Proposition 2, Part 2): Time-series multi-factor IR_FF6 invariance of asymptotic
  SD across R^2 in {0.10, 0.40, 0.70, 0.90} at fixed IR, (1 - R^2)^(-1/2) IR growth at
  fixed absolute alpha, and reproduction of the Block 2 Table 6 T3 dip via 5-dof OOS OLS
  noise and residual-volatility target mismatch.
- MC4 (Proposition 3): Continuous adaptive cohort shrinkage lambda* = clip(C_B V_SW /
  (C_W V_SB), 0, 1) vs. endpoints (lambda=0, lambda=1), finite-sample causal damped
  lambda, binary gate, buffered binary gate, and Hierarchical Empirical-Bayes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SEED = 20261205
DEFAULT_TRIALS = 10_000


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to strict RFC 8259 JSON."""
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


def _row_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson correlation for 2D arrays of shape (B, N)."""
    xc = x - np.mean(x, axis=1, keepdims=True)
    yc = y - np.mean(y, axis=1, keepdims=True)
    num = np.sum(xc * yc, axis=1)
    den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    return np.where(den > 1e-15, num / den, 0.0)


def _row_ranks(x: np.ndarray) -> np.ndarray:
    """Vectorized row-wise ranks (tie-free continuous draws) for 2D arrays (B, N)."""
    order = np.argsort(x, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(x.shape[0])[:, None]
    ranks[rows, order] = np.arange(x.shape[1], dtype=np.float64)
    return ranks


def _row_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Spearman rank correlation for continuous 2D arrays (B, N)."""
    return _row_pearson(_row_ranks(x), _row_ranks(y))


def _row_topk_mean(scores: np.ndarray, outcomes: np.ndarray, k: int) -> np.ndarray:
    """Vectorized mean outcome of the Top-K highest-scoring items per row."""
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    picked = np.take_along_axis(outcomes, idx, axis=1)
    return np.mean(picked, axis=1)


def verify_six_point_counterexample() -> dict[str, Any]:
    """Exact deterministic 6-point counterexample for Proposition 1 & Top-K divergence.

    Cohort A: S_A = [10, 11, 12], Y_A = [-3, 0, 3]  (smaller score dispersion, larger outcome scale)
    Cohort B: S_B = [0, 3, 6],    Y_B = [-1, 0, 1]  (3x larger score dispersion, smaller outcome)
    """
    s_a = np.array([10.0, 11.0, 12.0], dtype=np.float64)
    y_a = np.array([-3.0, 0.0, 3.0], dtype=np.float64)
    s_b = np.array([0.0, 3.0, 6.0], dtype=np.float64)
    y_b = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

    s = np.concatenate([s_a, s_b])
    y = np.concatenate([y_a, y_b])
    s_centered = np.concatenate([s_a - np.mean(s_a), s_b - np.mean(s_b)])
    s_zscore = np.concatenate(
        [
            (s_a - np.mean(s_a)) / np.std(s_a, ddof=0),
            (s_b - np.mean(s_b)) / np.std(s_b, ddof=0),
        ]
    )

    r_pooled = float(np.corrcoef(s, y)[0, 1])
    r_centered = float(np.corrcoef(s_centered, y)[0, 1])
    r_zscore = float(np.corrcoef(s_zscore, y)[0, 1])

    # Population covariance / variance decomposition
    mu_s, mu_y = float(np.mean(s)), float(np.mean(y))
    cw = 0.5 * (
        float(np.mean((s_a - np.mean(s_a)) * (y_a - np.mean(y_a))))
        + float(np.mean((s_b - np.mean(s_b)) * (y_b - np.mean(y_b))))
    )
    cb = 0.5 * (
        (float(np.mean(s_a)) - mu_s) * (float(np.mean(y_a)) - mu_y)
        + (float(np.mean(s_b)) - mu_s) * (float(np.mean(y_b)) - mu_y)
    )
    vsw = 0.5 * (float(np.var(s_a, ddof=0)) + float(np.var(s_b, ddof=0)))
    vsb = 0.5 * ((float(np.mean(s_a)) - mu_s) ** 2 + (float(np.mean(s_b)) - mu_s) ** 2)
    cb_star = cw * (math.sqrt(1.0 + vsb / vsw) - 1.0)

    # Top-1 (averaging exact ties) and Top-2 outcomes
    def _top_k_tie_avg(score_vec: np.ndarray, k: int) -> float:
        uniq = np.sort(np.unique(score_vec))[::-1]
        picked_sum = 0.0
        picked_n = 0
        for val in uniq:
            mask = np.isclose(score_vec, val, atol=1e-12)
            cnt = int(mask.sum())
            need = k - picked_n
            if cnt <= need:
                picked_sum += float(np.sum(y[mask]))
                picked_n += cnt
            else:
                picked_sum += need * float(np.mean(y[mask]))
                picked_n += need
            if picked_n >= k:
                break
        return picked_sum / float(k)

    top1_pooled = _top_k_tie_avg(s, 1)
    top1_centered = _top_k_tie_avg(s_centered, 1)
    top1_zscore = _top_k_tie_avg(s_zscore, 1)
    top2_pooled = _top_k_tie_avg(s, 2)
    top2_centered = _top_k_tie_avg(s_centered, 2)
    top2_zscore = _top_k_tie_avg(s_zscore, 2)

    return {
        "cohort_a": {"S": s_a.tolist(), "Y": y_a.tolist()},
        "cohort_b": {"S": s_b.tolist(), "Y": y_b.tolist()},
        "within_cov_cw": cw,
        "between_cov_cb": cb,
        "within_score_var_vsw": vsw,
        "between_score_var_vsb": vsb,
        "cb_star": cb_star,
        "pearson_r_pooled": r_pooled,
        "pearson_r_centered": r_centered,
        "pearson_r_zscore": r_zscore,
        "pearson_r_pooled_exact": 12.0 / math.sqrt(2320.0),
        "pearson_r_centered_exact": 0.6,
        "pearson_r_zscore_exact": 2.0 / math.sqrt(5.0),
        "top1_outcome_pooled": top1_pooled,
        "top1_outcome_centered": top1_centered,
        "top1_outcome_zscore_tie_avg": top1_zscore,
        "top2_outcome_pooled": top2_pooled,
        "top2_outcome_centered": top2_centered,
        "top2_outcome_zscore": top2_zscore,
        "higher_global_r_picks_worse_top1": bool(
            r_centered > r_pooled and top1_centered < top1_pooled
        ),
        "zscore_dominates_centered_on_both_r_and_top1": bool(
            r_zscore > r_centered and top1_zscore > top1_centered
        ),
    }


def run_mc1_proposition1(
    *,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """MC1: Exact hurdle C_B*, C_B = 0 attenuation, centering vs. z-score, Top-K counterexample."""
    rng = np.random.default_rng(seed)

    # Part 1A: Exact hurdle C_B* across regimes (V_SB / V_SW = 1.0 => C_B* / C_W = sqrt(2) - 1)
    n_cohorts = 3
    n_per_cohort = 40
    n_total = n_cohorts * n_per_cohort
    v_sw = 1.0
    v_sb = 1.0
    v_yw = 1.0
    v_yb = 1.0
    v_y = v_yw + v_yb
    r_w = 0.40
    c_w = r_w * math.sqrt(v_sw * v_yw)
    cb_star_ratio = math.sqrt(1.0 + v_sb / v_sw) - 1.0
    cb_star = c_w * cb_star_ratio

    # Exact population cohort means with Var(mu_s) = V_SB = 1.0 and Cov(mu_s, u_perp) = 0
    mu_s_vec = np.array([-math.sqrt(1.5), 0.0, math.sqrt(1.5)], dtype=np.float64)
    u_perp = np.array(
        [1.0 / math.sqrt(2.0), -math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.float64
    )

    ratios_main = (-2.0, -0.5, 0.0, 0.25, 1.0)
    ratios_all = (*ratios_main, cb_star_ratio)
    regime_results: list[dict[str, Any]] = []
    boundary_result: dict[str, Any] = {}

    for ratio in ratios_all:
        c_b = ratio * c_w
        rem_yb = max(v_yb - (c_b**2) / v_sb, 0.0)
        # Randomize sign of orthogonal cohort effect u_perp across trials so Top-K
        # outcomes have zero spurious cohort-index asymmetry at C_B = 0 while keeping
        # exact Cov(mu_S, mu_Y) = C_B and Var(mu_Y) = V_YB in every trial.
        u_sign = rng.choice(np.array([-1.0, 1.0]), size=(n_trials, 1))
        mu_y_mat = (c_b / v_sb) * mu_s_vec[None, :] + math.sqrt(rem_yb) * (u_sign * u_perp[None, :])

        eps_s = rng.standard_normal((n_trials, n_cohorts, n_per_cohort))
        eps_z = rng.standard_normal((n_trials, n_cohorts, n_per_cohort))
        eps_y = r_w * eps_s + math.sqrt(1.0 - r_w**2) * eps_z

        s_3d = mu_s_vec[None, :, None] + eps_s
        y_3d = mu_y_mat[:, :, None] + eps_y
        s_cent_3d = s_3d - np.mean(s_3d, axis=2, keepdims=True)

        s_flat = s_3d.reshape(n_trials, n_total)
        y_flat = y_3d.reshape(n_trials, n_total)
        sc_flat = s_cent_3d.reshape(n_trials, n_total)

        r_pool = _row_pearson(s_flat, y_flat)
        r_cent = _row_pearson(sc_flat, y_flat)
        rho_pool = _row_spearman(s_flat, y_flat)
        rho_cent = _row_spearman(sc_flat, y_flat)

        top5_pool = _row_topk_mean(s_flat, y_flat, 5)
        top5_cent = _row_topk_mean(sc_flat, y_flat, 5)
        top10_pool = _row_topk_mean(s_flat, y_flat, 10)
        top10_cent = _row_topk_mean(sc_flat, y_flat, 10)

        r_pool_th = (c_w + c_b) / math.sqrt((v_sw + v_sb) * v_y)
        r_cent_th = c_w / math.sqrt(v_sw * v_y)

        # Sample empirical C_W and C_B averaged over trials
        cohort_ms = np.mean(s_3d, axis=2)  # (B, G)
        cohort_my = np.mean(y_3d, axis=2)
        grand_ms = np.mean(cohort_ms, axis=1, keepdims=True)
        grand_my = np.mean(cohort_my, axis=1, keepdims=True)
        emp_cb = np.mean((cohort_ms - grand_ms) * (cohort_my - grand_my), axis=1)
        emp_cw = np.mean(
            (s_3d - cohort_ms[:, :, None]) * (y_3d - cohort_my[:, :, None]), axis=(1, 2)
        )

        entry = {
            "cb_over_cw": float(ratio),
            "is_hurdle_boundary": bool(abs(ratio - cb_star_ratio) < 1e-9),
            "below_cb_star": bool(c_b < cb_star - 1e-12),
            "true_cw": float(c_w),
            "true_cb": float(c_b),
            "true_cb_star": float(cb_star),
            "empirical_mean_cw": float(np.mean(emp_cw)),
            "empirical_mean_cb": float(np.mean(emp_cb)),
            "theory_pearson_pooled": float(r_pool_th),
            "theory_pearson_centered": float(r_cent_th),
            "mean_pearson_pooled": float(np.mean(r_pool)),
            "mean_pearson_centered": float(np.mean(r_cent)),
            "mean_pearson_gain_centered_minus_pooled": float(np.mean(r_cent - r_pool)),
            "sd_pearson_pooled": float(np.std(r_pool, ddof=1)),
            "sd_pearson_centered": float(np.std(r_cent, ddof=1)),
            "centering_beats_pooling_pearson_rate": float(np.mean(r_cent > r_pool)),
            "sign_reversal_rate": float(np.mean((r_pool < 0.0) & (r_cent > 0.0))),
            "mean_spearman_pooled": float(np.mean(rho_pool)),
            "mean_spearman_centered": float(np.mean(rho_cent)),
            "centering_beats_pooling_spearman_rate": float(np.mean(rho_cent > rho_pool)),
            "mean_top5_y_pooled": float(np.mean(top5_pool)),
            "mean_top5_y_centered": float(np.mean(top5_cent)),
            "centering_beats_pooling_top5_rate": float(np.mean(top5_cent > top5_pool)),
            "mean_top10_y_pooled": float(np.mean(top10_pool)),
            "mean_top10_y_centered": float(np.mean(top10_cent)),
            "centering_beats_pooling_top10_rate": float(np.mean(top10_cent > top10_pool)),
        }
        if abs(ratio - cb_star_ratio) < 1e-9:
            boundary_result = entry
        else:
            regime_results.append(entry)

    # Part 1B: Location centering vs. z-scoring under heterogeneous within-cohort dispersion
    # (sigma_A = 1.0, sigma_B = 3.0) + Top-K divergence measurement
    n_g_disp = 50
    n_tot_disp = 2 * n_g_disp
    dispersion_scenarios: dict[str, dict[str, Any]] = {}

    for scen_name, sigma_ya, sigma_yb, mu_sa, mu_sb in (
        ("heteroskedastic_inverted_outcome", 2.0, 0.7, 3.0, 0.0),
        ("homoskedastic_equal_outcome", 1.0, 1.0, 3.0, 0.0),
    ):
        sigma_sa, sigma_sb = 1.0, 3.0
        rw_disp = 0.50

        za1 = rng.standard_normal((n_trials, n_g_disp))
        za2 = rng.standard_normal((n_trials, n_g_disp))
        sa = mu_sa + sigma_sa * za1
        ya = sigma_ya * (rw_disp * za1 + math.sqrt(1.0 - rw_disp**2) * za2)

        zb1 = rng.standard_normal((n_trials, n_g_disp))
        zb2 = rng.standard_normal((n_trials, n_g_disp))
        sb = mu_sb + sigma_sb * zb1
        yb = sigma_yb * (rw_disp * zb1 + math.sqrt(1.0 - rw_disp**2) * zb2)

        s_pool = np.concatenate([sa, sb], axis=1)
        y_all = np.concatenate([ya, yb], axis=1)
        is_cohort_b = np.concatenate(
            [np.zeros((n_trials, n_g_disp)), np.ones((n_trials, n_g_disp))], axis=1
        )

        sa_c = sa - np.mean(sa, axis=1, keepdims=True)
        sb_c = sb - np.mean(sb, axis=1, keepdims=True)
        s_cent = np.concatenate([sa_c, sb_c], axis=1)

        sa_z = sa_c / np.std(sa, axis=1, ddof=0, keepdims=True)
        sb_z = sb_c / np.std(sb, axis=1, ddof=0, keepdims=True)
        s_z = np.concatenate([sa_z, sb_z], axis=1)

        rp = _row_pearson(s_pool, y_all)
        rc = _row_pearson(s_cent, y_all)
        rz = _row_pearson(s_z, y_all)

        rhop = _row_spearman(s_pool, y_all)
        rhoc = _row_spearman(s_cent, y_all)
        rhoz = _row_spearman(s_z, y_all)

        top1_p = _row_topk_mean(s_pool, y_all, 1)
        top1_c = _row_topk_mean(s_cent, y_all, 1)
        top1_z = _row_topk_mean(s_z, y_all, 1)

        top5_p = _row_topk_mean(s_pool, y_all, 5)
        top5_c = _row_topk_mean(s_cent, y_all, 5)
        top5_z = _row_topk_mean(s_z, y_all, 5)

        top10_p = _row_topk_mean(s_pool, y_all, 10)
        top10_c = _row_topk_mean(s_cent, y_all, 10)
        top10_z = _row_topk_mean(s_z, y_all, 10)

        b_share_top5_p = float(np.mean(_row_topk_mean(s_pool, is_cohort_b, 5)))
        b_share_top5_c = float(np.mean(_row_topk_mean(s_cent, is_cohort_b, 5)))
        b_share_top5_z = float(np.mean(_row_topk_mean(s_z, is_cohort_b, 5)))

        cent_higher_r = rc > rp
        z_higher_r_vs_p = rz > rp
        z_higher_r_vs_c = rz > rc

        dispersion_scenarios[scen_name] = {
            "n_per_cohort": n_g_disp,
            "n_total": n_tot_disp,
            "sigma_s_a": sigma_sa,
            "sigma_s_b": sigma_sb,
            "sigma_y_a": sigma_ya,
            "sigma_y_b": sigma_yb,
            "mu_s_a": mu_sa,
            "mu_s_b": mu_sb,
            "within_corr_rw": rw_disp,
            "true_cb": 0.0,
            "mean_pearson_pooled": float(np.mean(rp)),
            "mean_pearson_centered": float(np.mean(rc)),
            "mean_pearson_zscore": float(np.mean(rz)),
            "mean_spearman_pooled": float(np.mean(rhop)),
            "mean_spearman_centered": float(np.mean(rhoc)),
            "mean_spearman_zscore": float(np.mean(rhoz)),
            "mean_top1_y_pooled": float(np.mean(top1_p)),
            "mean_top1_y_centered": float(np.mean(top1_c)),
            "mean_top1_y_zscore": float(np.mean(top1_z)),
            "mean_top5_y_pooled": float(np.mean(top5_p)),
            "mean_top5_y_centered": float(np.mean(top5_c)),
            "mean_top5_y_zscore": float(np.mean(top5_z)),
            "mean_top10_y_pooled": float(np.mean(top10_p)),
            "mean_top10_y_centered": float(np.mean(top10_c)),
            "mean_top10_y_zscore": float(np.mean(top10_z)),
            "cohort_b_share_in_top5_pooled": b_share_top5_p,
            "cohort_b_share_in_top5_centered": b_share_top5_c,
            "cohort_b_share_in_top5_zscore": b_share_top5_z,
            "prob_centered_higher_r_than_pooled": float(np.mean(cent_higher_r)),
            "top_k_divergence_centered_vs_pooled_k1_joint": float(
                np.mean(cent_higher_r & (top1_c < top1_p))
            ),
            "top_k_divergence_centered_vs_pooled_k5_joint": float(
                np.mean(cent_higher_r & (top5_c < top5_p))
            ),
            "top_k_divergence_centered_vs_pooled_k10_joint": float(
                np.mean(cent_higher_r & (top10_c < top10_p))
            ),
            "top_k_divergence_centered_vs_pooled_k5_conditional": float(
                np.mean(top5_c[cent_higher_r] < top5_p[cent_higher_r])
                if np.any(cent_higher_r)
                else float("nan")
            ),
            "prob_zscore_beats_centered_pearson": float(np.mean(z_higher_r_vs_c)),
            "prob_zscore_beats_centered_top5": float(np.mean(top5_z > top5_c)),
            "prob_zscore_beats_centered_top10": float(np.mean(top10_z > top10_c)),
            "top_k_divergence_zscore_vs_pooled_k5_joint": float(
                np.mean(z_higher_r_vs_p & (top5_z < top5_p))
            ),
        }

    return {
        "n_trials": n_trials,
        "seed": seed,
        "hurdle_design": {
            "n_cohorts": n_cohorts,
            "n_per_cohort": n_per_cohort,
            "v_sw": v_sw,
            "v_sb": v_sb,
            "v_sb_over_v_sw": v_sb / v_sw,
            "c_w": c_w,
            "cb_star_over_cw": cb_star_ratio,
            "cb_star": cb_star,
        },
        "hurdle_regimes": regime_results,
        "exact_hurdle_boundary_check": boundary_result,
        "heterogeneous_dispersion_centering_vs_zscore": dispersion_scenarios,
        "deterministic_six_point_counterexample": verify_six_point_counterexample(),
    }


def _wishart3_cross_sectional_estimators(
    rng: np.random.Generator,
    rho: np.ndarray | float,
    alpha_perp: np.ndarray | float,
    *,
    beta_b: float,
    sigma_eps: float,
    n_cs: int,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact cross-sectional dot-product simulation via Wishart W_3(n_cs - 1, I_3).

    Mathematically identical to drawing ``n_cs`` i.i.d. observations of ``(b, u, eps)``,
    centering each cross-section, setting ``s = rho * b + sqrt(1 - rho^2) * u`` and
    ``y = beta_b * b + alpha_perp * sqrt(1 - rho^2) * u + sigma_eps * eps``, and computing
    exact in-sample orthogonalized cross-sectional estimators:
    - partial slope ``alpha_perp_hat = (y^T s_perp) / (s_perp^T s_perp)``
    - unnormalized ``bmc_hat = (y^T s_perp) / n_cs``
    - partial correlation ``r_{y, s_perp} = Corr(y_perp, s_perp)``
    - raw correlation ``r_{y, s} = Corr(y, s)``.
    """
    df = n_cs - 1
    l00 = np.sqrt(rng.chisquare(df, size=shape))
    l11 = np.sqrt(rng.chisquare(df - 1, size=shape))
    l22 = np.sqrt(rng.chisquare(df - 2, size=shape))
    l10 = rng.standard_normal(size=shape)
    l20 = rng.standard_normal(size=shape)
    l21 = rng.standard_normal(size=shape)

    # Exact Wishart Gram matrix G = L L^T for centered (b, u, eps)
    g_bb = l00 * l00
    g_bu = l00 * l10
    g_uu = l10 * l10 + l11 * l11
    g_be = l00 * l20
    g_ue = l10 * l20 + l11 * l21
    g_ee = l20 * l20 + l21 * l21 + l22 * l22

    s_scale = np.sqrt(1.0 - np.square(rho))
    c_u = alpha_perp * s_scale

    # Dot products of s = rho*b + s_scale*u and y = beta_b*b + c_u*u + sigma_eps*eps
    sb = rho * g_bb + s_scale * g_bu
    ss = np.square(rho) * g_bb + 2.0 * rho * s_scale * g_bu + np.square(s_scale) * g_uu

    yb = beta_b * g_bb + c_u * g_bu + sigma_eps * g_be
    ys = (
        beta_b * sb
        + c_u * (rho * g_bu + s_scale * g_uu)
        + sigma_eps * (rho * g_be + s_scale * g_ue)
    )
    yy = (
        (beta_b**2) * g_bb
        + np.square(c_u) * g_uu
        + (sigma_eps**2) * g_ee
        + 2.0 * beta_b * c_u * g_bu
        + 2.0 * beta_b * sigma_eps * g_be
        + 2.0 * c_u * sigma_eps * g_ue
    )

    # Exact in-sample projection orthogonal to benchmark b
    sp_sp = np.maximum(ss - (sb * sb) / g_bb, 1e-18)
    yp_yp = np.maximum(yy - (yb * yb) / g_bb, 1e-18)
    yp_sp = ys - (yb * sb) / g_bb

    alpha_hat = yp_sp / sp_sp
    bmc_hat = yp_sp / float(n_cs)
    part_corr = yp_sp / np.sqrt(yp_yp * sp_sp)
    raw_corr = ys / np.sqrt(np.maximum(yy * ss, 1e-18))
    return alpha_hat, bmc_hat, part_corr, raw_corr


def run_mc2_proposition2_cross_sectional(
    *,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """MC2: Proposition 2 Part 1 — Cross-sectional SNR scaling and heterogeneous-rho ranking."""
    rng = np.random.default_rng(seed + 100)

    # Part 2A: Single-candidate relative SNR across rho grid (T = 52 eras)
    t_eras = 52
    n_cs_per_era = 100
    alpha_perp_true = 0.05
    beta_b = 0.05
    sigma_eps = 1.0
    rho_grid = (0.10, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98)

    # Reference rho = 0 baseline for exact normalization
    a0, b0, p0, _ = _wishart3_cross_sectional_estimators(
        rng,
        0.0,
        alpha_perp_true,
        beta_b=beta_b,
        sigma_eps=sigma_eps,
        n_cs=n_cs_per_era,
        shape=(n_trials, t_eras),
    )
    a0_m, b0_m, p0_m = np.mean(a0, axis=1), np.mean(b0, axis=1), np.mean(p0, axis=1)
    snr0_alpha = float(np.mean(a0_m) / np.std(a0_m, ddof=1))
    snr0_bmc = float(np.mean(b0_m) / np.std(b0_m, ddof=1))
    snr0_pcorr = float(np.mean(p0_m) / np.std(p0_m, ddof=1))
    theory_snr0 = alpha_perp_true * math.sqrt(t_eras * (n_cs_per_era - 2)) / sigma_eps

    snr_scaling_rows: list[dict[str, Any]] = []
    for rho in rho_grid:
        ah, bh, ph, _ = _wishart3_cross_sectional_estimators(
            rng,
            rho,
            alpha_perp_true,
            beta_b=beta_b,
            sigma_eps=sigma_eps,
            n_cs=n_cs_per_era,
            shape=(n_trials, t_eras),
        )
        am = np.mean(ah, axis=1)
        bm = np.mean(bh, axis=1)
        pm = np.mean(ph, axis=1)

        snr_a = float(np.mean(am) / np.std(am, ddof=1))
        snr_b = float(np.mean(bm) / np.std(bm, ddof=1))
        snr_p = float(np.mean(pm) / np.std(pm, ddof=1))
        rel_th = math.sqrt(1.0 - rho**2)

        snr_scaling_rows.append(
            {
                "rho": float(rho),
                "theory_rel_snr_sqrt_1_minus_rho2": rel_th,
                "alpha_perp": {
                    "mean": float(np.mean(am)),
                    "sd": float(np.std(am, ddof=1)),
                    "snr": snr_a,
                    "rel_snr_vs_rho0": snr_a / snr0_alpha,
                    "rel_snr_vs_theory0": snr_a / theory_snr0,
                    "abs_err_vs_sqrt_1_minus_rho2": abs(snr_a / snr0_alpha - rel_th),
                },
                "bmc": {
                    "mean": float(np.mean(bm)),
                    "sd": float(np.std(bm, ddof=1)),
                    "snr": snr_b,
                    "rel_snr_vs_rho0": snr_b / snr0_bmc,
                    "rel_snr_vs_theory0": snr_b / theory_snr0,
                    "abs_err_vs_sqrt_1_minus_rho2": abs(snr_b / snr0_bmc - rel_th),
                },
                "partial_corr": {
                    "mean": float(np.mean(pm)),
                    "sd": float(np.std(pm, ddof=1)),
                    "snr": snr_p,
                    "rel_snr_vs_rho0": snr_p / snr0_pcorr,
                    "rel_snr_vs_theory0": snr_p / theory_snr0,
                    "abs_err_vs_sqrt_1_minus_rho2": abs(snr_p / snr0_pcorr - rel_th),
                },
                "max_estimator_rel_snr_spread": float(
                    max(snr_a / snr0_alpha, snr_b / snr0_bmc, snr_p / snr0_pcorr)
                    - min(snr_a / snr0_alpha, snr_b / snr0_bmc, snr_p / snr0_pcorr)
                ),
            }
        )

    # Part 2B: Cross-candidate heterogeneous-rho ranking simulation (M = 100, rho ~ U[0.10, 0.98])
    # Simulate T = 52 eras, n_eff = 52 * 20 = 1,040 per candidate cleanly in vectorized chunks
    n_candidates = 100
    n_cs_rank = 20
    chunk_size = 1000
    ranking_results: dict[str, dict[str, Any]] = {}

    for mode_name, alpha_sd, drift_sd in (
        ("equal_true_alpha_perp", 0.0, 0.0),
        ("heterogeneous_true_alpha_perp", 0.03, 0.0),
        ("equal_true_alpha_perp_with_rho_drift", 0.0, 0.05),
    ):
        acc: dict[str, dict[str, list[np.ndarray]]] = {
            metric: {
                "top1_rho": [],
                "top5_rho": [],
                "top5_true_alpha": [],
                "top5_true_bmc": [],
                "top5_true_pcorr": [],
                "top5_dev_est": [],
                "spearman_vs_true_bmc": [],
                "spearman_vs_true_alpha": [],
                "spearman_vs_true_pcorr": [],
            }
            for metric in ("alpha_perp_hat", "bmc_hat", "partial_corr_hat")
        }
        noise_by_bin: dict[str, dict[str, list[np.ndarray]]] = {
            bname: {"alpha_perp_hat": [], "bmc_hat": [], "partial_corr_hat": []}
            for bname in ("rho_0.10_0.40", "rho_0.40_0.70", "rho_0.70_0.90", "rho_0.90_0.98")
        }

        n_chunks = max(1, n_trials // chunk_size)
        for _ in range(n_chunks):
            c_sz = chunk_size
            rho_mat = rng.uniform(0.10, 0.98, size=(c_sz, n_candidates))
            if alpha_sd > 0.0:
                alpha_mat = rng.normal(alpha_perp_true, alpha_sd, size=(c_sz, n_candidates))
            else:
                alpha_mat = np.full((c_sz, n_candidates), alpha_perp_true, dtype=np.float64)

            one_m_r2 = 1.0 - rho_mat**2
            sqrt_1mr2 = np.sqrt(one_m_r2)
            true_bmc = alpha_mat * one_m_r2
            true_pcorr = (alpha_mat * sqrt_1mr2) / np.sqrt(
                sigma_eps**2 + (alpha_mat**2) * one_m_r2
            )

            n_eff_df = t_eras * (n_cs_rank - 1) + 1
            ah, bh, ph, _ = _wishart3_cross_sectional_estimators(
                rng,
                rho_mat,
                alpha_mat,
                beta_b=beta_b,
                sigma_eps=sigma_eps,
                n_cs=n_eff_df,
                shape=(c_sz, n_candidates),
            )
            if drift_sd > 0.0:
                # Cross-regime benchmark-loading error delta_rho adds benchmark leakage
                # proportional to delta_rho * beta_b into y^T s_perp, inflating alpha_hat
                # by 1/(1 - rho^2) and partial_corr by 1/sqrt(1 - rho^2) while leaving
                # BMC leakage unamplified by 1/(1 - rho^2).
                delta_rho = rng.normal(0.0, drift_sd, size=(c_sz, n_candidates))
                leak = delta_rho * beta_b
                bh = bh + leak
                ah = ah + leak / one_m_r2
                ph = ph + leak / sqrt_1mr2

            est_map = {
                "alpha_perp_hat": ah,
                "bmc_hat": bh,
                "partial_corr_hat": ph,
            }
            truth_map = {
                "alpha_perp_hat": alpha_mat,
                "bmc_hat": true_bmc,
                "partial_corr_hat": true_pcorr,
            }

            for mname, est in est_map.items():
                acc[mname]["top1_rho"].append(_row_topk_mean(est, rho_mat, 1))
                acc[mname]["top5_rho"].append(_row_topk_mean(est, rho_mat, 5))
                acc[mname]["top5_true_alpha"].append(_row_topk_mean(est, alpha_mat, 5))
                acc[mname]["top5_true_bmc"].append(_row_topk_mean(est, true_bmc, 5))
                acc[mname]["top5_true_pcorr"].append(_row_topk_mean(est, true_pcorr, 5))
                acc[mname]["top5_dev_est"].append(_row_topk_mean(est, est, 5))
                acc[mname]["spearman_vs_true_bmc"].append(_row_spearman(est, true_bmc))
                acc[mname]["spearman_vs_true_pcorr"].append(_row_spearman(est, true_pcorr))
                if alpha_sd > 0.0:
                    acc[mname]["spearman_vs_true_alpha"].append(_row_spearman(est, alpha_mat))

                err = est - truth_map[mname]
                for bname, lo, hi in (
                    ("rho_0.10_0.40", 0.10, 0.40),
                    ("rho_0.40_0.70", 0.40, 0.70),
                    ("rho_0.70_0.90", 0.70, 0.90),
                    ("rho_0.90_0.98", 0.90, 0.9801),
                ):
                    bm = (rho_mat >= lo) & (rho_mat < hi)
                    if np.any(bm):
                        noise_by_bin[bname][mname].append(err[bm])

        summary_metrics: dict[str, dict[str, Any]] = {}
        for mname, d in acc.items():
            t1_rho = np.concatenate(d["top1_rho"])
            t5_rho = np.concatenate(d["top5_rho"])
            t5_alpha = np.concatenate(d["top5_true_alpha"])
            t5_bmc = np.concatenate(d["top5_true_bmc"])
            t5_pcorr = np.concatenate(d["top5_true_pcorr"])
            t5_est = np.concatenate(d["top5_dev_est"])
            sp_bmc = np.concatenate(d["spearman_vs_true_bmc"])
            sp_pcorr = np.concatenate(d["spearman_vs_true_pcorr"])
            target_for_curse = (
                t5_alpha
                if mname == "alpha_perp_hat"
                else (t5_bmc if mname == "bmc_hat" else t5_pcorr)
            )
            summary_metrics[mname] = {
                "top1_mean_rho": float(np.mean(t1_rho)),
                "top5_mean_rho": float(np.mean(t5_rho)),
                "top5_prob_rho_gt_090": float(np.mean(t5_rho > 0.90)),
                "top5_mean_true_alpha_perp": float(np.mean(t5_alpha)),
                "top5_mean_true_oos_bmc": float(np.mean(t5_bmc)),
                "top5_mean_true_oos_partial_corr": float(np.mean(t5_pcorr)),
                "top5_mean_dev_estimate": float(np.mean(t5_est)),
                "top5_winners_curse_bias": float(np.mean(t5_est - target_for_curse)),
                "mean_spearman_vs_true_oos_bmc": float(np.mean(sp_bmc)),
                "mean_spearman_vs_true_oos_partial_corr": float(np.mean(sp_pcorr)),
                "mean_spearman_vs_true_alpha_perp": (
                    float(np.mean(np.concatenate(d["spearman_vs_true_alpha"])))
                    if d["spearman_vs_true_alpha"]
                    else None
                ),
            }

        noise_sd_profile: dict[str, dict[str, float]] = {}
        for bname, md in noise_by_bin.items():
            noise_sd_profile[bname] = {
                mname: float(np.std(np.concatenate(parts), ddof=1))
                for mname, parts in md.items()
            }
        noise_ratio_high_vs_low = {
            mname: (
                noise_sd_profile["rho_0.90_0.98"][mname]
                / noise_sd_profile["rho_0.10_0.40"][mname]
            )
            for mname in ("alpha_perp_hat", "bmc_hat", "partial_corr_hat")
        }

        ranking_results[mode_name] = {
            "n_trials": n_chunks * chunk_size,
            "n_candidates": n_candidates,
            "t_eras": t_eras,
            "n_cs_per_era": n_cs_rank,
            "alpha_perp_mean": alpha_perp_true,
            "alpha_perp_sd": alpha_sd,
            "rho_drift_sd": drift_sd,
            "rankers": summary_metrics,
            "estimation_noise_sd_by_rho_bin": noise_sd_profile,
            "noise_sd_ratio_high_090_098_vs_low_010_040": noise_ratio_high_vs_low,
        }

    return {
        "n_trials": n_trials,
        "seed": seed + 100,
        "single_candidate_snr_design": {
            "t_eras": t_eras,
            "n_cs_per_era": n_cs_per_era,
            "alpha_perp": alpha_perp_true,
            "beta_b": beta_b,
            "sigma_eps": sigma_eps,
            "rho0_baseline_snr": {
                "theory": theory_snr0,
                "alpha_perp": snr0_alpha,
                "bmc": snr0_bmc,
                "partial_corr": snr0_pcorr,
            },
        },
        "single_candidate_snr_by_rho": snr_scaling_rows,
        "heterogeneous_rho_ranking": ranking_results,
    }


def _ols_alpha_ir_batch(
    y: np.ndarray, f_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OLS regression of y (T, N) on [1, f_mat (T, M)].

    Returns annualized alpha (N,), annualized IR (N,), and betas (M, N).
    """
    t_len, m = f_mat.shape
    x = np.column_stack([np.ones(t_len, dtype=np.float64), f_mat])
    xtx_inv_xt = np.linalg.solve(x.T @ x, x.T)  # (M+1, T)
    coef = xtx_inv_xt @ y  # (M+1, N)
    resid = y - x @ coef
    dof = max(t_len - m - 1, 1)
    resid_sd = np.sqrt(np.sum(resid * resid, axis=0) / float(dof))
    alpha_m = coef[0]
    ir_ann = np.where(resid_sd > 1e-12, (alpha_m / resid_sd) * math.sqrt(12.0), 0.0)
    return alpha_m * 12.0, ir_ann, coef[1:]


def run_mc3_proposition2_timeseries(
    *,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """MC3: Proposition 2 Part 2 — Time-series FF6 IR invariance & Block 2 Table 6 T3 dip."""
    rng = np.random.default_rng(seed + 200)
    m_factors = 6
    t_months = 120  # 10 years monthly
    r2_grid = (0.10, 0.40, 0.70, 0.90)
    sigma_y_ann = 0.10
    sigma_y_m = sigma_y_ann / math.sqrt(12.0)

    # 6 orthogonal benchmark factors with combined annualized Sharpe = 1.0 (SR_F,m^2 = 1/12)
    sr_f_ann = 1.0
    sr_f_m = sr_f_ann / math.sqrt(12.0)
    sigma_f_m = 0.03
    mu_f_m = np.full(m_factors, (sr_f_m / math.sqrt(m_factors)) * sigma_f_m, dtype=np.float64)
    beta_unit = np.full(m_factors, 1.0 / math.sqrt(m_factors), dtype=np.float64)

    # Part 3A: Fixed true IR (IR_ann = 0.50) across R^2
    ir_ann_fixed = 0.50
    ir_m_fixed = ir_ann_fixed / math.sqrt(12.0)
    asymp_sd_m = math.sqrt((1.0 + sr_f_m**2 + 0.5 * (ir_m_fixed**2)) / float(t_months))
    asymp_sd_ann = asymp_sd_m * math.sqrt(12.0)

    fixed_ir_rows: list[dict[str, Any]] = []
    fixed_alpha_rows: list[dict[str, Any]] = []
    alpha_ann_fixed = 0.03
    alpha_m_fixed = alpha_ann_fixed / 12.0

    # Run in vectorized chunks of 500 trials (fast & low RAM)
    chunk_trials = 500
    n_chunks = max(1, n_trials // chunk_trials)
    eff_trials = n_chunks * chunk_trials

    ir_a_store = {r2: np.empty(eff_trials, dtype=np.float64) for r2 in r2_grid}
    ir_b_store = {r2: np.empty(eff_trials, dtype=np.float64) for r2 in r2_grid}

    for ch in range(n_chunks):
        s_ix = ch * chunk_trials
        for k in range(chunk_trials):
            f_mat = mu_f_m[None, :] + sigma_f_m * rng.standard_normal((t_months, m_factors))
            x = np.column_stack([np.ones(t_months, dtype=np.float64), f_mat])
            xtx_inv_xt = np.linalg.solve(x.T @ x, x.T)
            proj_f = f_mat @ beta_unit  # Var = sigma_f_m^2
            u_std = rng.standard_normal(t_months)

            # Build y matrix across all 4 R^2 values for Part A (cols 0..3) and Part B (cols 4..7)
            y_cols = np.empty((t_months, 2 * len(r2_grid)), dtype=np.float64)
            for idx_r, r2 in enumerate(r2_grid):
                b_scale = math.sqrt(r2) * sigma_y_m / sigma_f_m
                sig_u = math.sqrt(1.0 - r2) * sigma_y_m
                alpha_a = ir_m_fixed * sig_u
                y_cols[:, idx_r] = alpha_a + b_scale * proj_f + sig_u * u_std
                y_cols[:, len(r2_grid) + idx_r] = alpha_m_fixed + b_scale * proj_f + sig_u * u_std

            coef = xtx_inv_xt @ y_cols
            resid = y_cols - x @ coef
            rsd = np.sqrt(np.sum(resid * resid, axis=0) / float(t_months - m_factors - 1))
            ir_ann_vec = (coef[0] / rsd) * math.sqrt(12.0)

            for idx_r, r2 in enumerate(r2_grid):
                ir_a_store[r2][s_ix + k] = ir_ann_vec[idx_r]
                ir_b_store[r2][s_ix + k] = ir_ann_vec[len(r2_grid) + idx_r]

    for r2 in r2_grid:
        arr_a = ir_a_store[r2]
        sd_ann_emp = float(np.std(arr_a, ddof=1))
        sd_m_emp = sd_ann_emp / math.sqrt(12.0)
        fixed_ir_rows.append(
            {
                "r2": float(r2),
                "true_ir_ann": ir_ann_fixed,
                "empirical_mean_ir_ann": float(np.mean(arr_a)),
                "empirical_sd_ir_ann": sd_ann_emp,
                "asymptotic_sd_ir_ann": asymp_sd_ann,
                "empirical_sd_ir_per_period": sd_m_emp,
                "asymptotic_sd_ir_per_period": asymp_sd_m,
                "sd_ratio_emp_over_asymptotic": sd_ann_emp / asymp_sd_ann,
            }
        )

        arr_b = ir_b_store[r2]
        true_ir_b = alpha_ann_fixed / (sigma_y_ann * math.sqrt(1.0 - r2))
        true_ir_b_m = true_ir_b / math.sqrt(12.0)
        asymp_sd_b_ann = math.sqrt(
            12.0 * (1.0 + sr_f_m**2 + 0.5 * (true_ir_b_m**2)) / float(t_months)
        )
        fixed_alpha_rows.append(
            {
                "r2": float(r2),
                "true_alpha_ann": alpha_ann_fixed,
                "true_ir_ann": true_ir_b,
                "inv_sqrt_1_minus_r2": 1.0 / math.sqrt(1.0 - r2),
                "empirical_mean_ir_ann": float(np.mean(arr_b)),
                "empirical_sd_ir_ann": float(np.std(arr_b, ddof=1)),
                "asymptotic_sd_ir_ann": asymp_sd_b_ann,
                "empirical_snr_ir": float(np.mean(arr_b) / np.std(arr_b, ddof=1)),
            }
        )

    sd_fixed_vals = [row["empirical_sd_ir_ann"] for row in fixed_ir_rows]
    sd_max_rel_spread = (max(sd_fixed_vals) - min(sd_fixed_vals)) / float(np.mean(sd_fixed_vals))

    # Part 3C: Target mismatch + 5-dof OOS OLS noise across cross-sections of 200 factors
    # Compare Spearman(DEV IR, OOS 12m OLS alpha [5 df]) vs
    #         Spearman(DEV IR, OOS 36m OLS alpha [29 df]) vs
    #         Spearman(DEV IR, DEV-beta-hedged OOS 12m alpha [0 df])
    n_fac = 200
    t_dev_c = 120
    t_oos_36 = 36
    t_oos_12 = 12
    n_trials_3c = n_trials

    t3_dip_scenarios: dict[str, dict[str, Any]] = {}
    for scen_label, dgp_mode, beta_drift_sd in (
        ("stationary_ir_5dof_and_target_mismatch", "stationary_ir", 0.0),
        ("stationary_ir_with_20pct_beta_drift", "stationary_ir", 0.20),
        ("fixed_alpha_heterogeneous_r2", "fixed_alpha", 0.0),
    ):
        overall_acc = {
            "dev_ir_vs_oos12_ols_alpha_5df": np.empty(n_trials_3c, dtype=np.float64),
            "dev_ir_vs_oos36_ols_alpha_29df": np.empty(n_trials_3c, dtype=np.float64),
            "dev_ir_vs_dev_beta_hedged_oos12_alpha_0df": np.empty(n_trials_3c, dtype=np.float64),
            "dev_ir_vs_oos12_ols_ir_5df": np.empty(n_trials_3c, dtype=np.float64),
            "dev_sharpe_vs_oos12_ols_alpha_5df": np.empty(n_trials_3c, dtype=np.float64),
        }
        tert_acc: dict[str, dict[str, np.ndarray]] = {
            f"T{q}": {k: np.empty(n_trials_3c, dtype=np.float64) for k in overall_acc}
            for q in (1, 2, 3)
        }
        tert_r2_sum = np.zeros(3, dtype=np.float64)

        for tr in range(n_trials_3c):
            r2_vec = rng.uniform(0.05, 0.96, size=n_fac)
            sig_y_m = rng.uniform(0.06, 0.18, size=n_fac) / math.sqrt(12.0)
            sig_u_m = np.sqrt(1.0 - r2_vec) * sig_y_m
            if dgp_mode == "stationary_ir":
                # Realistic arbitrage-bounded anomaly zoo: stationary positive-mean true IR
                # implies alpha_i = IR_i * sigma_{u,i}, creating residual-vol compression
                # target mismatch in high-R^2 T3 against unscaled OOS alpha.
                ir_true_m = rng.normal(0.60, 0.25, size=n_fac) / math.sqrt(12.0)
                alpha_true_m = ir_true_m * sig_u_m
            else:
                alpha_true_m = rng.normal(0.015, 0.025, size=n_fac) / 12.0

            # Random factor-loading directions scaled to exact R^2
            raw_b = rng.standard_normal((m_factors, n_fac))
            raw_b /= np.linalg.norm(raw_b, axis=0, keepdims=True)
            b_dev = raw_b * (np.sqrt(r2_vec) * sig_y_m / sigma_f_m)[None, :]

            f_dev = mu_f_m[None, :] + sigma_f_m * rng.standard_normal((t_dev_c, m_factors))
            f_oos = mu_f_m[None, :] + sigma_f_m * rng.standard_normal((t_oos_36, m_factors))

            y_dev = (
                alpha_true_m[None, :]
                + f_dev @ b_dev
                + rng.standard_normal((t_dev_c, n_fac)) * sig_u_m[None, :]
            )
            if beta_drift_sd > 0.0:
                drift = rng.standard_normal((m_factors, n_fac))
                drift /= np.linalg.norm(drift, axis=0, keepdims=True)
                b_oos = b_dev + beta_drift_sd * np.linalg.norm(b_dev, axis=0, keepdims=True) * drift
            else:
                b_oos = b_dev

            y_oos36 = (
                alpha_true_m[None, :]
                + f_oos @ b_oos
                + rng.standard_normal((t_oos_36, n_fac)) * sig_u_m[None, :]
            )
            y_oos12 = y_oos36[:t_oos_12]
            f_oos12 = f_oos[:t_oos_12]

            _, dev_ir, dev_betas = _ols_alpha_ir_batch(y_dev, f_dev)
            dev_sr = (np.mean(y_dev, axis=0) / np.std(y_dev, axis=0, ddof=1)) * math.sqrt(12.0)

            oos12_alpha, oos12_ir, _ = _ols_alpha_ir_batch(y_oos12, f_oos12)
            oos36_alpha, _, _ = _ols_alpha_ir_batch(y_oos36, f_oos)
            hedged12_alpha = np.mean(y_oos12 - f_oos12 @ dev_betas, axis=0) * 12.0

            pairs = {
                "dev_ir_vs_oos12_ols_alpha_5df": (dev_ir, oos12_alpha),
                "dev_ir_vs_oos36_ols_alpha_29df": (dev_ir, oos36_alpha),
                "dev_ir_vs_dev_beta_hedged_oos12_alpha_0df": (dev_ir, hedged12_alpha),
                "dev_ir_vs_oos12_ols_ir_5df": (dev_ir, oos12_ir),
                "dev_sharpe_vs_oos12_ols_alpha_5df": (dev_sr, oos12_alpha),
            }
            for k, (xv, yv) in pairs.items():
                overall_acc[k][tr] = float(_row_spearman(xv[None, :], yv[None, :])[0])

            order_r2 = np.argsort(r2_vec)
            splits = np.array_split(order_r2, 3)
            for q_idx, ix in enumerate(splits):
                tert_r2_sum[q_idx] += float(np.mean(r2_vec[ix]))
                tkey = f"T{q_idx + 1}"
                for k, (xv, yv) in pairs.items():
                    tert_acc[tkey][k][tr] = float(
                        _row_spearman(xv[ix][None, :], yv[ix][None, :])[0]
                    )

        t3_dip_scenarios[scen_label] = {
            "dgp_mode": dgp_mode,
            "n_trials": n_trials_3c,
            "n_factors_per_trial": n_fac,
            "t_dev_months": t_dev_c,
            "t_oos_12m_dof": t_oos_12 - m_factors - 1,
            "t_oos_36m_dof": t_oos_36 - m_factors - 1,
            "beta_drift_relative_sd": beta_drift_sd,
            "overall_mean_spearman": {k: float(np.mean(v)) for k, v in overall_acc.items()},
            "tertiles": {
                f"T{q}": {
                    "mean_r2": float(tert_r2_sum[q - 1] / n_trials_3c),
                    **{k: float(np.mean(v)) for k, v in tert_acc[f"T{q}"].items()},
                }
                for q in (1, 2, 3)
            },
            "t3_minus_t2_oos12_ols_5df": float(
                np.mean(tert_acc["T3"]["dev_ir_vs_oos12_ols_alpha_5df"])
                - np.mean(tert_acc["T2"]["dev_ir_vs_oos12_ols_alpha_5df"])
            ),
            "t3_minus_t1_oos12_ols_5df": float(
                np.mean(tert_acc["T3"]["dev_ir_vs_oos12_ols_alpha_5df"])
                - np.mean(tert_acc["T1"]["dev_ir_vs_oos12_ols_alpha_5df"])
            ),
            "t3_hedged_minus_ols12_5df": float(
                np.mean(tert_acc["T3"]["dev_ir_vs_dev_beta_hedged_oos12_alpha_0df"])
                - np.mean(tert_acc["T3"]["dev_ir_vs_oos12_ols_alpha_5df"])
            ),
            "t3_ols36_minus_ols12_5df": float(
                np.mean(tert_acc["T3"]["dev_ir_vs_oos36_ols_alpha_29df"])
                - np.mean(tert_acc["T3"]["dev_ir_vs_oos12_ols_alpha_5df"])
            ),
        }

    return {
        "n_trials": eff_trials,
        "seed": seed + 200,
        "design": {
            "m_factors": m_factors,
            "t_months": t_months,
            "sigma_y_ann": sigma_y_ann,
            "sr_f_ann": sr_f_ann,
            "sr_f_per_period_sq": sr_f_m**2,
        },
        "part_a_fixed_ir_invariance": {
            "true_ir_ann": ir_ann_fixed,
            "asymptotic_sd_ir_ann": asymp_sd_ann,
            "asymptotic_sd_ir_per_period": asymp_sd_m,
            "max_relative_sd_spread_across_r2": sd_max_rel_spread,
            "by_r2": fixed_ir_rows,
        },
        "part_b_fixed_alpha_growth": {
            "true_alpha_ann": alpha_ann_fixed,
            "by_r2": fixed_alpha_rows,
        },
        "part_c_target_mismatch_and_5dof_oos_ols": t3_dip_scenarios,
    }


def run_mc4_proposition3_shrinkage(
    *,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """MC4: Proposition 3 — Continuous adaptive cohort shrinkage lambda* vs. gates & EB."""
    rng = np.random.default_rng(seed + 300)

    n_cohorts = 3
    n_per_cohort = 40
    n_total = n_cohorts * n_per_cohort
    n_hist_waves = 5
    cohort_shock_sd = 0.25

    v_sw = 1.0
    v_sb = 1.0
    v_yw = 1.0
    v_yb = 1.0
    r_w = 0.40
    c_w = r_w * math.sqrt(v_sw * v_yw)
    cb_star = c_w * (math.sqrt(1.0 + v_sb / v_sw) - 1.0)

    mu_s_vec = np.array([-math.sqrt(1.5), 0.0, math.sqrt(1.5)], dtype=np.float64)
    u_perp = np.array(
        [1.0 / math.sqrt(2.0), -math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.float64
    )
    regimes = (-1.5, -0.5, 0.0, 0.25, 0.50, 1.0, 1.5)

    methods = (
        "pooled_lambda_1",
        "centered_lambda_0",
        "oracle_lambda_star",
        "causal_damped_lambda",
        "causal_prior_shrinkage",
        "binary_gate",
        "buffered_binary_gate",
        "outcome_js_eb",
        "dev_only_hier_eb",
    )

    regime_rows: list[dict[str, Any]] = []
    for ratio in regimes:
        c_b = ratio * c_w
        lambda_star = float(np.clip((c_b * v_sw) / (c_w * v_sb), 0.0, 1.0))
        rem_yb = max(v_yb - (c_b**2) / v_sb, 0.0)
        u_sign = rng.choice(np.array([-1.0, 1.0]), size=(n_trials, 1))
        mu_y_mat = (c_b / v_sb) * mu_s_vec[None, :] + math.sqrt(rem_yb) * (u_sign * u_perp[None, :])

        # --- Step 1: Lagged historical panel (strictly causal prior waves) ---
        h_eps_s = rng.standard_normal((n_trials, n_hist_waves, n_cohorts, n_per_cohort))
        h_eps_z = rng.standard_normal((n_trials, n_hist_waves, n_cohorts, n_per_cohort))
        h_eps_y = r_w * h_eps_s + math.sqrt(1.0 - r_w**2) * h_eps_z
        h_shock = cohort_shock_sd * rng.standard_normal((n_trials, n_hist_waves, n_cohorts, 1))

        h_s = mu_s_vec[None, None, :, None] + h_eps_s
        h_y = mu_y_mat[:, None, :, None] + h_shock + h_eps_y

        # Per-wave cohort means: (B, W, G)
        h_ms = np.mean(h_s, axis=3)
        h_my = np.mean(h_y, axis=3)
        h_gms = np.mean(h_ms, axis=2, keepdims=True)
        h_gmy = np.mean(h_my, axis=2, keepdims=True)

        # Wave-level covariance/variance components: (B, W)
        cb_w = np.mean((h_ms - h_gms) * (h_my - h_gmy), axis=2)
        vsb_w = np.mean((h_ms - h_gms) ** 2, axis=2)
        cw_w = np.mean((h_s - h_ms[:, :, :, None]) * (h_y - h_my[:, :, :, None]), axis=(2, 3))
        vsw_w = np.mean((h_s - h_ms[:, :, :, None]) ** 2, axis=(2, 3))

        # Causal lagged estimates across the W historical waves
        hat_cb = np.mean(cb_w, axis=1)
        hat_vsb = np.maximum(np.mean(vsb_w, axis=1), 1e-12)
        hat_cw = np.mean(cw_w, axis=1)
        hat_vsw = np.maximum(np.mean(vsw_w, axis=1), 1e-12)

        se_cb = np.std(cb_w, axis=1, ddof=1) / math.sqrt(float(n_hist_waves))
        hat_cb_star = np.where(
            hat_cw > 0.0,
            hat_cw * (np.sqrt(1.0 + hat_vsb / hat_vsw) - 1.0),
            0.0,
        )

        # Beta estimators: beta_W = C_W / V_SW, beta_B = C_B / V_SB; lambda* = beta_B / beta_W
        beta_b_w = cb_w / np.maximum(vsb_w, 1e-12)
        hat_beta_b = hat_cb / hat_vsb
        se_beta_b = np.std(beta_b_w, axis=1, ddof=1) / math.sqrt(float(n_hist_waves))
        hat_beta_w = np.maximum(hat_cw / hat_vsw, 1e-6)

        # Causal shrinkage weights lambda in [0, 1]
        lam_raw = np.where(hat_cw > 1e-6, np.clip(hat_beta_b / hat_beta_w, 0.0, 1.0), 0.0)
        # 1a) Causal SNR-damped lambda: smooth Tikhonov damping of hat_C_B toward 0
        snr_cb_sq = (hat_cb**2) / np.maximum(hat_cb**2 + se_cb**2, 1e-12)
        lam_damped = np.where(hat_cb > 0.0, lam_raw * snr_cb_sq, 0.0)
        # 1b) Causal prior-damped shrinkage (exact Block 2 Eq. 7: lambda_0=0.5, kappa=300)
        n_hist_obs = float(n_hist_waves * n_total)
        w_prior = n_hist_obs / (n_hist_obs + 300.0)
        lam_prior = np.where(
            hat_cw > 1e-6,
            w_prior * lam_raw + (1.0 - w_prior) * 0.5,
            0.5,
        )
        # 2) Binary gate (v2 Block 2 rule): 0 if hat_C_B < hat_C_B* else 1
        lam_binary = np.where((hat_cw > 0.0) & (hat_cb < hat_cb_star), 0.0, 1.0)
        # 3) Buffered binary gate: deadband of +/- 1 SE around hat_C_B* -> 0.5 inside deadband
        lam_buffered = np.where(
            hat_cb < hat_cb_star - se_cb,
            0.0,
            np.where(hat_cb > hat_cb_star + se_cb, 1.0, 0.5),
        )
        # 4a) Outcome-supervised James-Stein EB (positive-part JS shrinkage on lagged beta_B)
        eb_shrink = np.maximum(1.0 - (se_beta_b**2) / np.maximum(hat_beta_b**2, 1e-12), 0.0)
        hat_beta_b_eb = eb_shrink * hat_beta_b
        lam_outcome_js = np.where(hat_cw > 1e-6, np.clip(hat_beta_b_eb / hat_beta_w, 0.0, 1.0), 0.0)

        # --- Step 2: Independent forward OOS pool ---
        f_eps_s = rng.standard_normal((n_trials, n_cohorts, n_per_cohort))
        f_eps_z = rng.standard_normal((n_trials, n_cohorts, n_per_cohort))
        f_eps_y = r_w * f_eps_s + math.sqrt(1.0 - r_w**2) * f_eps_z
        f_s = mu_s_vec[None, :, None] + f_eps_s
        f_y = mu_y_mat[:, :, None] + f_eps_y

        f_ms = np.mean(f_s, axis=2, keepdims=True)  # (B, G, 1)
        f_gms = np.mean(f_ms, axis=1, keepdims=True)  # (B, 1, 1)
        f_s_within = (f_s - f_ms).reshape(n_trials, n_total)
        f_s_between = (np.broadcast_to(f_ms - f_gms, f_s.shape)).reshape(n_trials, n_total)
        y_flat = f_y.reshape(n_trials, n_total)

        # 4b) DEV-only Hierarchical Empirical-Bayes (exact Eq. 8 from statistics.py:
        #     uses ONLY forward DEV score variance components V_{S,B}, V_{S,W}, zero lagged Y)
        f_vsw = np.mean((f_s - f_ms) ** 2, axis=(1, 2))
        f_vsb = np.mean((f_ms[:, :, 0] - f_gms[:, 0, 0:1]) ** 2, axis=1)
        f_tau_b_sq = np.maximum(
            f_vsb - (float(n_cohorts - 1) / float(n_total)) * f_vsw,
            0.0,
        )
        lam_dev_eb = f_tau_b_sq / np.maximum(f_tau_b_sq + f_vsw / float(n_per_cohort), 1e-12)

        lambda_map = {
            "pooled_lambda_1": np.ones(n_trials, dtype=np.float64),
            "centered_lambda_0": np.zeros(n_trials, dtype=np.float64),
            "oracle_lambda_star": np.full(n_trials, lambda_star, dtype=np.float64),
            "causal_damped_lambda": lam_damped,
            "causal_prior_shrinkage": lam_prior,
            "binary_gate": lam_binary,
            "buffered_binary_gate": lam_buffered,
            "outcome_js_eb": lam_outcome_js,
            "dev_only_hier_eb": lam_dev_eb,
        }

        r_by_m: dict[str, np.ndarray] = {}
        t5_by_m: dict[str, np.ndarray] = {}
        t10_by_m: dict[str, np.ndarray] = {}

        for mname in methods:
            lam = lambda_map[mname]
            score_mat = f_s_within + lam[:, None] * f_s_between
            r_by_m[mname] = _row_pearson(score_mat, y_flat)
            t5_by_m[mname] = _row_topk_mean(score_mat, y_flat, 5)
            t10_by_m[mname] = _row_topk_mean(score_mat, y_flat, 10)

        oracle_r = r_by_m["oracle_lambda_star"]
        oracle_t5 = t5_by_m["oracle_lambda_star"]
        oracle_beats_both_endpoints_r = float(
            np.mean(
                (oracle_r > r_by_m["pooled_lambda_1"]) & (oracle_r > r_by_m["centered_lambda_0"])
            )
        )
        oracle_mean_r_gain_over_best_endpoint = float(
            np.mean(oracle_r)
            - max(
                float(np.mean(r_by_m["pooled_lambda_1"])),
                float(np.mean(r_by_m["centered_lambda_0"])),
            )
        )

        # Theoretical exact correlations for endpoints and lambda*
        v_y_tot = v_yw + v_yb
        theory_r_0 = c_w / math.sqrt(v_sw * v_y_tot)
        theory_r_1 = (c_w + c_b) / math.sqrt((v_sw + v_sb) * v_y_tot)
        theory_r_star = (c_w + lambda_star * c_b) / math.sqrt(
            (v_sw + (lambda_star**2) * v_sb) * v_y_tot
        )

        method_summary: dict[str, dict[str, float]] = {}
        for mname in methods:
            method_summary[mname] = {
                "mean_lambda": float(np.mean(lambda_map[mname])),
                "sd_lambda": float(np.std(lambda_map[mname], ddof=1)),
                "mean_pearson_r": float(np.mean(r_by_m[mname])),
                "sd_pearson_r": float(np.std(r_by_m[mname], ddof=1)),
                "mean_top5_y": float(np.mean(t5_by_m[mname])),
                "mean_top10_y": float(np.mean(t10_by_m[mname])),
                "regret_r_vs_oracle": float(np.mean(oracle_r - r_by_m[mname])),
                "regret_top5_vs_oracle": float(np.mean(oracle_t5 - t5_by_m[mname])),
            }

        regime_rows.append(
            {
                "cb_over_cw": float(ratio),
                "true_cb": float(c_b),
                "true_cb_star": float(cb_star),
                "true_lambda_star": lambda_star,
                "is_interior_lambda_star": bool(0.0 < lambda_star < 1.0),
                "theory_r_lambda_0": theory_r_0,
                "theory_r_lambda_1": theory_r_1,
                "theory_r_lambda_star": theory_r_star,
                "oracle_strictly_beats_both_endpoints_r_rate": oracle_beats_both_endpoints_r,
                "oracle_mean_r_gain_over_best_endpoint": oracle_mean_r_gain_over_best_endpoint,
                "methods": method_summary,
            }
        )

    # Aggregate average regret across all 7 regimes for each causal selector
    avg_regret_r = {
        mname: float(np.mean([row["methods"][mname]["regret_r_vs_oracle"] for row in regime_rows]))
        for mname in methods
    }
    avg_regret_top5 = {
        mname: float(
            np.mean([row["methods"][mname]["regret_top5_vs_oracle"] for row in regime_rows])
        )
        for mname in methods
    }
    worst_regret_r = {
        mname: float(np.max([row["methods"][mname]["regret_r_vs_oracle"] for row in regime_rows]))
        for mname in methods
    }

    return {
        "n_trials": n_trials,
        "seed": seed + 300,
        "design": {
            "n_cohorts": n_cohorts,
            "n_per_cohort": n_per_cohort,
            "n_hist_waves": n_hist_waves,
            "cohort_shock_sd": cohort_shock_sd,
            "v_sw": v_sw,
            "v_sb": v_sb,
            "c_w": c_w,
            "cb_star": cb_star,
        },
        "regimes": regime_rows,
        "aggregate_across_regimes": {
            "mean_pearson_regret_vs_oracle": avg_regret_r,
            "max_pearson_regret_vs_oracle": worst_regret_r,
            "mean_top5_y_regret_vs_oracle": avg_regret_top5,
        },
    }


def run_all_monte_carlo(
    *,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    protocol_path: Path = Path("PROTOCOL.md"),
) -> dict[str, Any]:
    """Execute MC1-MC4 and return the complete structured validation receipt."""
    t0 = time.perf_counter()
    mc1 = run_mc1_proposition1(n_trials=n_trials, seed=seed)
    t1 = time.perf_counter()
    mc2 = run_mc2_proposition2_cross_sectional(n_trials=n_trials, seed=seed)
    t2 = time.perf_counter()
    mc3 = run_mc3_proposition2_timeseries(n_trials=n_trials, seed=seed)
    t3 = time.perf_counter()
    mc4 = run_mc4_proposition3_shrinkage(n_trials=n_trials, seed=seed)
    t4 = time.perf_counter()

    return _sanitize_json(
        {
            "provenance": {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "protocol_sha256": _file_sha256(protocol_path),
                "seed": seed,
                "n_trials": n_trials,
                "elapsed_seconds": {
                    "mc1": round(t1 - t0, 2),
                    "mc2": round(t2 - t1, 2),
                    "mc3": round(t3 - t2, 2),
                    "mc4": round(t4 - t3, 2),
                    "total": round(t4 - t0, 2),
                },
            },
            "mc1_proposition1": mc1,
            "mc2_proposition2_cross_sectional": mc2,
            "mc3_proposition2_timeseries": mc3,
            "mc4_proposition3_shrinkage": mc4,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 10,000-trial vectorized Monte Carlo validation suite (MC1-MC4)."
    )
    parser.add_argument("--n-trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/monte_carlo_validation.json"),
    )
    args = parser.parse_args()

    result = run_all_monte_carlo(
        n_trials=args.n_trials,
        seed=args.seed,
        protocol_path=args.protocol,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    el = result["provenance"]["elapsed_seconds"]
    print(
        f"[monte_carlo] wrote {args.out} ({args.n_trials:,} trials, seed={args.seed}) "
        f"in {el['total']}s "
        f"(MC1={el['mc1']}s, MC2={el['mc2']}s, MC3={el['mc3']}s, MC4={el['mc4']}s)"
    )


if __name__ == "__main__":
    main()
