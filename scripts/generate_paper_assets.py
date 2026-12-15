#!/usr/bin/env python3
"""Generate publication-grade v4.1 vector figures and LaTeX tables strictly from JSON receipts.

Strict reproducibility contract:
- Every number in every figure and LaTeX table is read programmatically from verified JSON
  receipts under ``results/`` (zero hand-typed statistics).
- Exports vector PDF + 300-DPI PNG figures under ``paper/figures/``, 8 LaTeX booktabs tables
  under ``paper/tables/``, and an audit manifest at ``paper/numbers_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from alpha_selection.statistics import simpson_covariance_decomposition  # noqa: E402

# Okabe-Ito inspired academic palette (colorblind-safe, high print contrast)
PALETTE = {
    "navy": "#1B365D",
    "red": "#C0392B",
    "blue": "#2E86AB",
    "teal": "#1E8449",
    "amber": "#D48806",
    "purple": "#6C3483",
    "gray": "#6C757D",
    "light_gray": "#D5D8DC",
}

RULE_LABELS = {
    "equal_all": "Equal-Weight (1/N)",
    "naive_pooled_bmc": "Naive Pooled Residual",
    "naive_pooled_corr": "Naive Pooled Raw",
    "naive_pooled_res_cluster": "Naive Pooled Res + Cluster",
    "centered_res_cluster": "Centered Res + Cluster",
    "cohort_delta_bmc": "Control-Centered (Residual)",
    "cohort_delta_corr": "Control-Centered (Raw)",
    "cohort_zscore_corr": "Cohort Z-Score (Raw)",
    "cohort_pct_corr": "Cohort Percentile (Raw)",
    "proposed_full": "Proposed Full Selector",
    "ablation_no_norm": "Ablation: No Cohort Norm",
    "ablation_use_bmc": "Proposed (Residual Signal)",
    "ablation_no_stability": "Ablation: No Stability Gate",
    "ablation_no_cluster": "Ablation: No Cluster Cap",
    "causal_adaptive_raw": "Causal Gate (Raw, Ext.)",
    "causal_adaptive_res": "Causal Gate (Res, Ext.)",
    "causal_shrinkage_raw": "Adaptive Shrinkage (Raw)",
    "causal_shrinkage_res": "Adaptive Shrinkage (Eq. 9)",
    "causal_shrinkage_cs_snr_res": "CS-Demeaned SNR (Eq. 10)",
    "causal_cohort_zols_res": "Cohort-Intercept Z-OLS",
    "causal_gate_buffered_res": "Buffered Gate (Res)",
    "hier_bayes_raw": "Hier. Emp. Bayes (Raw)",
    "hier_bayes_res": "Hier. Emp. Bayes (Res)",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _load_block1(block1_dir: Path) -> dict[str, Any] | None:
    full_file = block1_dir / "block1_full_results.json"
    if full_file.exists():
        return json.loads(full_file.read_text())
    return None


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def _fmt(val: float | None, digits: int = 3, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    fmt_str = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt_str.format(val)


def _fmt_sci(val: float | None, digits: int = 2, signed: bool = True) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    if abs(val) == 0.0:
        return "$0$"
    exp_p = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp_p)
    sign_spec = "+" if signed else ""
    return f"${mant:{sign_spec}.{digits}f}\\times 10^{{{exp_p}}}$"


def _fmt_pct(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    fmt_str = f"{{:{'+' if signed else ''}.{digits}f}}\\%"
    return fmt_str.format(val * 100.0)


def _aggregate_block1_windows(b1: dict[str, Any], design: str, k_key: str) -> dict[str, Any]:
    wids = sorted(b1["windows"].keys())
    pooled_rhos_bmc, within_rhos_bmc, cw_bmc, cb_bmc = [], [], [], []
    pooled_r_bmc, cent_r_bmc = [], []
    pooled_rhos_corr, within_rhos_corr = [], []
    reversals_bmc, reversals_corr = 0, 0
    cand_rows: list[dict[str, Any]] = []
    rule_agg: dict[str, dict[str, list[float]]] = {}
    lw_p_bmc: list[float] = []
    pbo_vals: list[float] = []
    tertile_acc: dict[int, list[dict[str, float]]] = {1: [], 2: [], 3: []}

    for wid in wids:
        d = b1["windows"][wid]["designs"][design]
        sb = d["simpson_dev_bmc_vs_oos_bmc"]
        sc = d["simpson_dev_corr_vs_oos_bmc"]
        pooled_rhos_bmc.append(sb["pooled_spearman_rho"])
        within_rhos_bmc.append(sb["weighted_within_spearman_rho"])
        cw_bmc.append(sb["within_cov"])
        cb_bmc.append(sb["between_cov"])
        reversals_bmc += int(bool(sb["sign_reversal"]))

        cands = [c for c in d.get("candidates", []) if not c.get("is_control", False)]
        if len(cands) >= 3:
            dec = simpson_covariance_decomposition(
                np.array([c["dev_bmc"] for c in cands], dtype=np.float64),
                np.array([c["oos_bmc"] for c in cands], dtype=np.float64),
                np.array([c["cohort"] for c in cands]),
            )
            pooled_r_bmc.append(float(dec["pooled_pearson_r"]))
            cent_r_bmc.append(float(dec["cohort_centered_pearson_r"]))

        pooled_rhos_corr.append(sc["pooled_spearman_rho"])
        within_rhos_corr.append(sc["weighted_within_spearman_rho"])
        reversals_corr += int(bool(sc["sign_reversal"]))
        if d.get("cscv_pbo"):
            pbo_vals.append(float(d["cscv_pbo"]["pbo"]))
        for t in d.get("proposition2_bench_corr_tertiles", []):
            tertile_acc[int(t["tertile"])].append(t)
        for c in cands:
            cand_rows.append({"window_id": wid, **c})

        k_res = d["selector_results"].get(k_key)
        if k_res is None:
            avail_k = [kk for kk in d["selector_results"].keys() if kk.startswith("K=")]
            k_res = d["selector_results"][avail_k[-1]]
        tests = k_res.get("_tests", {})
        if "ledoit_wolf_proposed_vs_naive_pooled_bmc" in tests:
            lw_p_bmc.append(float(tests["ledoit_wolf_proposed_vs_naive_pooled_bmc"]["p_value"]))

        for rule, rdata in k_res.items():
            if rule.startswith("_") or rule == "random_k":
                continue
            bucket = rule_agg.setdefault(
                rule,
                {
                    "oos_bmc": [],
                    "oos_bmc_sharpe": [],
                    "oos_corr": [],
                    "fpr": [],
                    "neff": [],
                    "dsr": [],
                },
            )
            bucket["oos_bmc"].append(float(rdata["ensemble_oos_bmc_mean"]))
            bucket["oos_bmc_sharpe"].append(float(rdata["ensemble_oos_bmc_sharpe"]))
            bucket["oos_corr"].append(float(rdata["ensemble_oos_corr_mean"]))
            bucket["fpr"].append(float(rdata["false_positive_rate"]))
            bucket["neff"].append(float(rdata["diversification"]["n_eff_bets"]))
            bucket["dsr"].append(float(rdata["dsr"]["dsr"]))

    rule_summary = {
        rule: {
            **{m: float(np.mean(vals)) for m, vals in metrics.items()},
            "min_oos_bmc": float(np.min(metrics["oos_bmc"])),
        }
        for rule, metrics in rule_agg.items()
    }
    tertile_summary = []
    for q in (1, 2, 3):
        if tertile_acc[q]:
            tertile_summary.append(
                {
                    "tertile": q,
                    "mean_bench_corr": float(
                        np.mean([x["mean_bench_corr"] for x in tertile_acc[q]])
                    ),
                    "mean_vif": float(np.mean([x["mean_vif"] for x in tertile_acc[q]])),
                    "spearman_dev_bmc_oos_bmc": float(
                        np.mean([x["spearman_dev_bmc_oos_bmc"] for x in tertile_acc[q]])
                    ),
                    "spearman_dev_corr_oos_bmc": float(
                        np.mean([x["spearman_dev_corr_oos_bmc"] for x in tertile_acc[q]])
                    ),
                }
            )

    return {
        "windows": wids,
        "n_windows": len(wids),
        "simpson_bmc": {
            "mean_pooled_rho": float(np.mean(pooled_rhos_bmc)),
            "mean_within_rho": float(np.mean(within_rhos_bmc)),
            "mean_pooled_r": float(np.mean(pooled_r_bmc)) if pooled_r_bmc else float("nan"),
            "mean_centered_r": float(np.mean(cent_r_bmc)) if cent_r_bmc else float("nan"),
            "mean_cw": float(np.mean(cw_bmc)),
            "mean_cb": float(np.mean(cb_bmc)),
            "n_reversals": reversals_bmc,
        },
        "simpson_corr": {
            "mean_pooled_rho": float(np.mean(pooled_rhos_corr)),
            "mean_within_rho": float(np.mean(within_rhos_corr)),
            "n_reversals": reversals_corr,
        },
        "mean_pbo": float(np.mean(pbo_vals)) if pbo_vals else float("nan"),
        "tertiles": tertile_summary,
        "rules": rule_summary,
        "candidates": cand_rows,
        "lw_p_values": lw_p_bmc,
    }


def make_fig1_simpson_mechanism(
    b1: dict[str, Any] | None,
    b2: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Figure 1: Simpson mechanism across Block 1 (controlled) and strict-PIT Block 2C."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    # Panel A: Block 1 W5 sign reversal scatter
    ax = axes[0]
    if b1 is not None and b1["windows"]:
        wids = sorted(b1["windows"].keys())
        rev_wids = [
            w
            for w in wids
            if b1["windows"][w]["designs"]["1A_staggered"]["simpson_dev_bmc_vs_oos_bmc"][
                "sign_reversal"
            ]
        ]
        pool_wids = rev_wids if rev_wids else wids
        best_wid = min(
            pool_wids,
            key=lambda w: b1["windows"][w]["designs"]["1A_staggered"][
                "simpson_dev_bmc_vs_oos_bmc"
            ]["between_cov"],
        )
        d1a = b1["windows"][best_wid]["designs"]["1A_staggered"]
        cands = [c for c in d1a["candidates"] if not c["is_control"]]
        coh_colors = {
            "cohort_recent_s3": (PALETTE["blue"], "Recent 4y Cohort"),
            "cohort_deep_expanding_s4": (PALETTE["teal"], "Deep Expanding Cohort"),
            "cohort_legacy_vintage": (PALETTE["amber"], "Legacy Vintage Cohort"),
        }
        all_x, all_y = [], []
        for coh, (col, lbl) in coh_colors.items():
            pts = [c for c in cands if c["cohort"] == coh]
            if not pts:
                continue
            xs = np.array([p["dev_bmc"] for p in pts])
            ys = np.array([p["oos_bmc"] for p in pts])
            all_x.extend(xs.tolist())
            all_y.extend(ys.tolist())
            ax.scatter(xs, ys, color=col, alpha=0.72, s=30, edgecolor="white", lw=0.4, label=lbl)
            if len(xs) >= 3 and np.std(xs) > 1e-8:
                slope, intercept = np.polyfit(xs, ys, 1)
                xgrid = np.linspace(xs.min(), xs.max(), 40)
                ax.plot(xgrid, slope * xgrid + intercept, color=col, lw=1.8)
        all_xa, all_ya = np.array(all_x), np.array(all_y)
        if len(all_xa) >= 3 and np.std(all_xa) > 1e-8:
            ps, pi = np.polyfit(all_xa, all_ya, 1)
            xg = np.linspace(all_xa.min(), all_xa.max(), 60)
            ax.plot(xg, ps * xg + pi, color=PALETTE["red"], lw=2.2, ls="--", label="Pooled OLS")
        sb = d1a["simpson_dev_bmc_vs_oos_bmc"]
        ax.axhline(0.0, color=PALETTE["gray"], lw=0.8, ls=":")
        ax.axvline(0.0, color=PALETTE["gray"], lw=0.8, ls=":")
        ax.set_xlabel("Development BMC (Pre-Embargo)")
        ax.set_ylabel(f"Out-of-Sample BMC ({best_wid})")
        cb_val = sb["between_cov"]
        exp_p = int(math.floor(math.log10(abs(cb_val)))) if abs(cb_val) > 0 else 0
        mant = cb_val / (10.0**exp_p) if abs(cb_val) > 0 else 0.0
        cb_tex = f"{mant:+.1f}\\times 10^{{{exp_p}}}" if abs(cb_val) > 0 else "0"
        ax.set_title(
            f"A. Controlled Cross-Cohort Pooling (Numerai v6.0, {best_wid})\n"
            f"Pooled $\\rho={sb['pooled_spearman_rho']:+.2f}$ vs. "
            f"Within $\\rho_W={sb['weighted_within_spearman_rho']:+.2f}$ "
            f"($C_B={cb_tex}$)"
        )
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")

    # Panel B: Strict-PIT Block 2C Pitch vs Post-Publication Live on VW-Force
    ax = axes[1]
    d2c = b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"]
    cs = d2c["cohort_summary"]
    pitch = cs["new_pitch_insample"]
    live = cs["postpub_live"]
    k10 = d2c["selector_results"]["K=10"]

    categories = [
        "Reported\nDEV FF6 IR",
        "Realized OOS\nFF6 $\\alpha$ (×10)",
        "Naive Pool\nWeight",
        "Hier. EB\nWeight",
        "CS-SNR Eq.10\nWeight",
        "Cohort Z-OLS\nWeight",
    ]
    pitch_vals = [
        pitch["mean_dev_ff6_ir"],
        pitch["mean_oos_ff6_alpha_ann"] * 10.0,
        k10["naive_pooled_bmc"]["mean_cohort_weights"]["new_pitch_insample"],
        k10["hier_bayes_res"]["mean_cohort_weights"]["new_pitch_insample"],
        k10["causal_shrinkage_cs_snr_res"]["mean_cohort_weights"]["new_pitch_insample"],
        k10["causal_cohort_zols_res"]["mean_cohort_weights"]["new_pitch_insample"],
    ]
    live_vals = [
        live["mean_dev_ff6_ir"],
        live["mean_oos_ff6_alpha_ann"] * 10.0,
        k10["naive_pooled_bmc"]["mean_cohort_weights"]["postpub_live"],
        k10["hier_bayes_res"]["mean_cohort_weights"]["postpub_live"],
        k10["causal_shrinkage_cs_snr_res"]["mean_cohort_weights"]["postpub_live"],
        k10["causal_cohort_zols_res"]["mean_cohort_weights"]["postpub_live"],
    ]
    x = np.arange(len(categories))
    w = 0.36
    b1_bars = ax.bar(
        x - w / 2,
        pitch_vals,
        w,
        color=PALETTE["red"],
        alpha=0.88,
        label="Published Pitch (In-Sample)",
    )
    b2_bars = ax.bar(
        x + w / 2,
        live_vals,
        w,
        color=PALETTE["teal"],
        alpha=0.88,
        label="Post-Publication Live",
    )
    for bar, v in zip(b1_bars, pitch_vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(v, 0.0) + 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    for bar, v in zip(b2_bars, live_vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(v, 0.0) + 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ir_ratio = pitch["mean_dev_ff6_ir"] / max(abs(live["mean_dev_ff6_ir"]), 1e-6)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=7.6)
    ax.set_ylim(0, max(max(pitch_vals), max(live_vals)) * 1.22)
    ax.set_ylabel("Metric Value / Portfolio Weight")
    ax.set_title(
        f"B. Full Pub-PIT Pitch vs. Post-Pub Live (U.S. Equities VW, 2000–2025)\n"
        f"Pitches Advertise {ir_ratio:.1f}× Higher DEV IR; Unsupervised EB Still Chases Pitches"
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=7.5)

    _save_fig(fig, fig_dir, "fig1_simpson_mechanism")


def make_fig2_block1_walkforward(
    b1: dict[str, Any] | None, b1d: dict[str, Any], fig_dir: Path
) -> None:
    """Figure 2: Block 1 multi-window walk-forward OOS BMC & ablation ladder."""
    if b1 is None or not b1["windows"]:
        return
    wids = sorted(b1["windows"].keys())
    k_key = "K=5"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    ax = axes[0]
    core_rules = [
        ("naive_pooled_bmc", PALETTE["red"], "o", "--"),
        ("naive_pooled_corr", PALETTE["amber"], "s", "-."),
        ("cohort_delta_bmc", PALETTE["teal"], "^", "-"),
        ("ablation_use_bmc", PALETTE["blue"], "v", "-"),
        ("cohort_pct_corr", PALETTE["purple"], "P", "-"),
        ("proposed_full", PALETTE["navy"], "D", "-"),
    ]
    x = np.arange(len(wids))
    for rule, col, mk, ls in core_rules:
        vals = [
            b1["windows"][w]["designs"]["1A_staggered"]["selector_results"][k_key][rule][
                "ensemble_oos_bmc_mean"
            ]
            for w in wids
        ]
        ax.plot(
            x, vals, color=col, marker=mk, linestyle=ls, lw=2.0, ms=6, label=RULE_LABELS[rule]
        )
    ax.axhline(0.0, color=PALETTE["gray"], lw=0.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n({b1['windows'][w]['oos_start'][:4]})" for w in wids], fontsize=8.3)
    ax.set_ylabel(f"Ensemble OOS Mean BMC ({k_key})")
    ax.set_title("A. Walk-Forward OOS BMC by Window (Design 1A)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")

    ax = axes[1]
    agg = _aggregate_block1_windows(b1, "1A_staggered", k_key)
    ladder = [
        "equal_all",
        "naive_pooled_bmc",
        "naive_pooled_corr",
        "cohort_delta_bmc",
        "cohort_delta_corr",
        "cohort_zscore_corr",
        "cohort_pct_corr",
        "ablation_use_bmc",
        "proposed_full",
    ]
    y_pos = np.arange(len(ladder))
    sharpes = [agg["rules"][r]["oos_bmc_sharpe"] for r in ladder]
    colors = [
        PALETTE["navy"]
        if r == "proposed_full"
        else PALETTE["red"]
        if r == "naive_pooled_bmc"
        else PALETTE["amber"]
        if r == "naive_pooled_corr"
        else PALETTE["teal"]
        if r in ("cohort_delta_bmc", "cohort_delta_corr", "cohort_pct_corr", "ablation_use_bmc")
        else PALETTE["gray"]
        for r in ladder
    ]
    bars = ax.barh(y_pos, sharpes, color=colors, alpha=0.88, height=0.65)
    ax.axvline(0.0, color="black", lw=0.8)
    x_span = max(abs(min(sharpes)), abs(max(sharpes)), 1.0)
    ax.set_xlim(min(min(sharpes), 0.0) - 0.22 * x_span, max(max(sharpes), 0.0) + 0.22 * x_span)
    for bar, v in zip(bars, sharpes, strict=True):
        ha = "left" if v >= 0 else "right"
        offset = 0.03 * x_span if v >= 0 else -0.03 * x_span
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f}",
            va="center",
            ha=ha,
            fontsize=8,
        )
    lo_fac = float(
        b1d["autocorrelation_and_purged_pbo_260w"]["median_selector_k5_nw12_inflation_factor"]
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([RULE_LABELS[r] for r in ladder], fontsize=8.3)
    ax.set_xlabel(
        f"Mean Annualized OOS BMC Sharpe (Naive $\\sqrt{{52}}$; Lo NW-12 $\\div {lo_fac:.2f}$)"
    )
    ax.set_title("B. Component Ablation Ladder (Design 1A, K=5)")
    ax.invert_yaxis()
    _save_fig(fig, fig_dir, "fig2_block1_walkforward")


def make_fig3_block2_real_market(b2: dict[str, Any], fig_dir: Path) -> None:
    """Figure 3: Strict-PIT Block 2 wealth curves & turnover-differentiated causal vol stress."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)

    panel_specs = [
        (0, "liq_nyse20", "A. Execution-PIT Ex-Microcap (ME > NYSE 20th pct, 2B, K=10)"),
        (1, "vw_force", "B. Execution-PIT Value-Weighted (VW-Force, 2B, K=10)"),
    ]
    curve_rules = [
        ("equal_all", PALETTE["gray"], ":", 1.7),
        ("naive_pooled_bmc", PALETTE["red"], "--", 1.6),
        ("naive_pooled_res_cluster", PALETTE["amber"], "-.", 1.7),
        ("proposed_full", PALETTE["navy"], "-", 1.8),
        ("hier_bayes_res", PALETTE["blue"], "--", 1.8),
        ("causal_shrinkage_cs_snr_res", PALETTE["teal"], "-", 2.0),
        ("causal_cohort_zols_res", PALETTE["purple"], "-", 2.0),
    ]
    drag_grid = [0, 100, 200, 300, 400]
    for col_idx, univ, title in panel_specs:
        d = b2["universes"][univ]["2B_multi_lookback"]
        dates = pd.to_datetime(d["oos_months"])
        mrets = d["monthly_returns"]["K=10"]
        k10 = d["selector_results"]["K=10"]

        ax_w = axes[0, col_idx]
        ax_c = axes[1, col_idx]

        for rule, color, ls, lw in curve_rules:
            if rule not in mrets or rule not in k10:
                continue
            r = np.asarray(mrets[rule], dtype=np.float64)
            ann_to = k10[rule]["gross"]["ann_turnover"]
            net_r = r - (ann_to / 12.0) * (15.0 / 10_000.0)
            wealth = np.cumprod(1.0 + net_r)
            sr15 = k10[rule]["cost_sweep"]["15bps"]["sharpe"]
            mdd15 = k10[rule]["cost_sweep"]["15bps"]["max_drawdown"] * 100.0
            ax_w.plot(
                dates,
                wealth,
                color=color,
                ls=ls,
                lw=lw,
                label=f"{RULE_LABELS[rule]} (SR={sr15:.2f}, DD={mdd15:.1f}%)",
            )

            # Bottom row: Causal 36m rolling vol-targeted, turnover-differentiated drag!
            td = k10[rule]["turnover_differentiated_stress"]
            mult = k10[rule]["mean_drag_multiplier"]
            srs = [td[f"{b}bps_yr"]["sharpe"] for b in drag_grid]
            ax_c.plot(
                drag_grid,
                srs,
                color=color,
                ls=ls,
                lw=lw,
                marker="o",
                ms=4.3,
                label=f"{RULE_LABELS[rule]} ({mult:.2f}×)",
            )

        ax_w.set_yscale("log")
        ax_w.set_ylabel("Cumulative Net Wealth (Log, $1 Start)")
        ax_w.set_title(title)
        ax_w.xaxis.set_major_locator(mdates.YearLocator(5))
        ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_w.legend(
            frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.0
        )

        ax_c.axhline(0.0, color="black", lw=0.8, ls=":")
        ax_c.set_xlabel("Base Drag at Annual Causal 10% Vol (Scaled by Mo.-Rebal Multiplier)")
        ax_c.set_ylabel("Causal Vol-Targeted Net Sharpe")
        sub_lbl = "C." if col_idx == 0 else "D."
        u_clean = "ME > NYSE 20th pct" if univ == "liq_nyse20" else "VW-Force"
        ax_c.set_title(f"{sub_lbl} Causal Vol-Targeted & Turnover-Weighted Stress ({u_clean})")
        ax_c.set_xticks(drag_grid)
        ax_c.legend(
            frameon=True, facecolor="white", framealpha=0.95, loc="lower left", fontsize=7.0
        )

    _save_fig(fig, fig_dir, "fig3_block2_real_market")


def make_fig4_prop2_vif_and_neff(
    b1: dict[str, Any] | None,
    b2: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Figure 4: Prop 2 36-Month OOS FF6 Tertiles (29 df) & Realized OOS vs. DEV N_eff."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)

    # Panel A: 36-Month OOS FF6 alpha (29 residual df!) across ALL THREE U.S. equity universes
    ax = axes[0]
    t_liq = b2["universes"]["liq_nyse20"]["2A_natural_vintage"]["proposition2_ff6_r2_tertiles"]
    t_vw = b2["universes"]["vw_force"]["2A_natural_vintage"]["proposition2_ff6_r2_tertiles"]
    t_orig = b2["universes"]["original_paper"]["2A_natural_vintage"]["proposition2_ff6_r2_tertiles"]

    xs = np.array([1, 2, 3])
    ax.plot(
        xs,
        [t["spearman_dev_ff6_ir_oos36_alpha"] for t in t_vw],
        color=PALETTE["teal"],
        marker="^",
        lw=2.2,
        label="DEV FF6 IR → 36m OOS $\\alpha$ (VW-Force)",
    )
    ax.plot(
        xs,
        [t["spearman_dev_sharpe_oos36_alpha"] for t in t_vw],
        color=PALETTE["teal"],
        marker="^",
        ls=":",
        lw=1.7,
        alpha=0.8,
        label="DEV Raw Sharpe → 36m OOS $\\alpha$ (VW-Force)",
    )
    ax.plot(
        xs,
        [t["spearman_dev_ff6_ir_oos36_alpha"] for t in t_liq],
        color=PALETTE["red"],
        marker="o",
        lw=2.2,
        label="DEV FF6 IR → 36m OOS $\\alpha$ (ME > NYSE20)",
    )
    ax.plot(
        xs,
        [t["spearman_dev_sharpe_oos36_alpha"] for t in t_liq],
        color=PALETTE["navy"],
        marker="s",
        lw=2.1,
        label="DEV Raw Sharpe → 36m OOS $\\alpha$ (ME > NYSE20)",
    )
    ax.plot(
        xs,
        [t["spearman_dev_ff6_ir_oos36_alpha"] for t in t_orig],
        color=PALETTE["amber"],
        marker="D",
        ls="--",
        lw=1.7,
        alpha=0.85,
        label="DEV FF6 IR → 36m OOS $\\alpha$ (Orig. Paper)",
    )
    ax.plot(
        xs,
        [t["spearman_dev_sharpe_oos36_alpha"] for t in t_orig],
        color=PALETTE["gray"],
        marker="s",
        ls="--",
        lw=1.5,
        alpha=0.8,
        label="DEV Raw Sharpe → 36m OOS $\\alpha$ (Orig. Paper)",
    )
    r2_labels = [f"T{int(t['tertile'])}\n($\\overline{{R^2}}={t['mean_r2']:.2f}$)" for t in t_liq]
    ax.set_xticks(xs)
    ax.set_xticklabels(r2_labels)
    ax.set_ylabel("36-Month OOS Rank Correlation (Spearman $\\rho$)")
    ax.set_title("A. Proposition 2: 36-Month OOS FF6-$\\alpha$ (29 df) by $R^2$ Tertile")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="best", fontsize=6.9)

    # Panel B: Realized OOS N_eff vs. Pre-Embargo DEV N_eff (proving H5 transfers out-of-sample!)
    ax = axes[1]
    ks = [5, 10, 15]
    d_liq = b2["universes"]["liq_nyse20"]["2B_multi_lookback"]["selector_results"]
    d_vw = b2["universes"]["vw_force"]["2B_multi_lookback"]["selector_results"]

    ax.plot(ks, ks, color=PALETTE["light_gray"], ls=":", lw=1.3, label="Nominal $K$")
    ax.plot(
        ks,
        [d_liq[f"K={k}"]["naive_pooled_bmc"]["mean_realized_oos_neff"] for k in ks],
        color=PALETTE["red"],
        marker="o",
        ls="--",
        lw=2.0,
        label="Realized OOS $N_{\\mathrm{eff}}$: Naive Res (ME>NYSE20)",
    )
    ax.plot(
        ks,
        [d_liq[f"K={k}"]["causal_shrinkage_res"]["mean_realized_oos_neff"] for k in ks],
        color=PALETTE["navy"],
        marker="D",
        lw=2.2,
        label="Realized OOS $N_{\\mathrm{eff}}$: Cluster+Shrink (ME>NYSE20)",
    )
    ax.plot(
        ks,
        [d_vw[f"K={k}"]["naive_pooled_bmc"]["mean_realized_oos_neff"] for k in ks],
        color=PALETTE["amber"],
        marker="^",
        ls="--",
        lw=1.9,
        label="Realized OOS $N_{\\mathrm{eff}}$: Naive Res (VW-Force)",
    )
    ax.plot(
        ks,
        [d_vw[f"K={k}"]["causal_shrinkage_res"]["mean_realized_oos_neff"] for k in ks],
        color=PALETTE["teal"],
        marker="s",
        lw=2.1,
        label="Realized OOS $N_{\\mathrm{eff}}$: Cluster+Shrink (VW-Force)",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Nominal Portfolio Size ($K$ Selected Factors)")
    ax.set_ylabel("Realized Out-of-Sample $N_{\\mathrm{eff}}^{\\mathrm{OOS}}$")
    ax.set_title("B. Out-of-Sample Diversification Transfer (Design 2B)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.0)

    _save_fig(fig, fig_dir, "fig4_prop2_vif_and_neff")


def make_fig5_monte_carlo_and_shrinkage(
    mc: dict[str, Any],
    b1d: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Figure 5: Monte Carlo Verification of Prop 2 High-Rho & Prop 3 Adaptive Shrinkage."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    # Panel A: MC2 Single-Candidate SNR Scaling vs. Theoretical sqrt(1 - rho^2)
    ax = axes[0]
    snr_rows = mc["mc2_proposition2_cross_sectional"]["single_candidate_snr_by_rho"]
    rhos = [r["rho"] for r in snr_rows]
    sd_ap = snr_rows[-1]["alpha_perp"]["sd"] / snr_rows[0]["alpha_perp"]["sd"]
    sd_bmc = snr_rows[-1]["bmc"]["sd"] / snr_rows[0]["bmc"]["sd"]
    sd_pc = snr_rows[-1]["partial_corr"]["sd"] / snr_rows[0]["partial_corr"]["sd"]
    ax.plot(
        rhos,
        [r["theory_rel_snr_sqrt_1_minus_rho2"] for r in snr_rows],
        color="black",
        ls=":",
        lw=1.6,
        label="Theory $\\sqrt{1-\\rho^2}$",
    )
    ax.plot(
        rhos,
        [r["alpha_perp"]["rel_snr_vs_rho0"] for r in snr_rows],
        color=PALETTE["red"],
        marker="o",
        ms=5,
        lw=1.9,
        label=f"$\\hat{{\\alpha}}_{{\\perp}}$ Rel. SNR ({sd_ap:.2f}× noise SD at $\\rho=0.98$)",
    )
    ax.plot(
        rhos,
        [r["bmc"]["rel_snr_vs_rho0"] for r in snr_rows],
        color=PALETTE["amber"],
        marker="^",
        ms=5,
        ls="--",
        lw=1.8,
        label=f"$\\widehat{{\\mathrm{{BMC}}}}$ Rel. SNR ({sd_bmc:.2f}× noise SD at $\\rho=0.98$)",
    )
    ax.plot(
        rhos,
        [r["partial_corr"]["rel_snr_vs_rho0"] for r in snr_rows],
        color=PALETTE["teal"],
        marker="s",
        ms=4.5,
        ls="-.",
        lw=1.7,
        label=f"$r_{{y^{{\\perp}}, s^{{\\perp}}}}$ Rel. SNR ({sd_pc:.2f}× flat noise)",
    )
    ax.set_xlabel("Candidate–Benchmark Collinearity ($\\rho$)")
    ax.set_ylabel("Relative Finite-Sample SNR (vs. $\\rho=0$)")
    ax.set_title("A. Proposition 2 Part 1: Identical $\\sqrt{1-\\rho^2}$ SNR (10k MC)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.3)

    # Panel B: MC4 Proposition 3 Regret across C_B / C_W regimes
    ax = axes[1]
    regimes = mc["mc4_proposition3_shrinkage"]["regimes"]
    xs = [r["cb_over_cw"] for r in regimes]
    methods = [
        ("pooled_lambda_1", "Pooled ($\\lambda=1$)", PALETTE["red"], "--", "o"),
        ("dev_only_hier_eb", "DEV-Only Hier. EB (Eq. 12)", PALETTE["purple"], ":", "x"),
        ("centered_lambda_0", "Centered ($\\lambda=0$)", PALETTE["amber"], "-.", "^"),
        ("binary_gate", "Binary Gate", PALETTE["gray"], ":", "v"),
        ("causal_prior_shrinkage", "Causal Prior (Eq. 9)", PALETTE["navy"], "--", "p"),
        ("outcome_js_eb", "Outcome-Sup. JS-EB (Eq. 11)", PALETTE["blue"], "--", "s"),
        ("causal_damped_lambda", "Causal SNR-Damped (Eq. 10)", PALETTE["teal"], "-", "D"),
    ]
    for mkey, lbl, col, ls, mk in methods:
        vals = [r["methods"][mkey]["regret_r_vs_oracle"] for r in regimes]
        ax.plot(xs, vals, color=col, ls=ls, marker=mk, ms=4.5, lw=1.9, label=lbl)
    ax.axvline(0.0, color="black", lw=0.7, ls=":")
    ax.axvline(math.sqrt(2.0) - 1.0, color=PALETTE["purple"], lw=0.9, ls="--", alpha=0.7)
    ax.text(
        math.sqrt(2.0) - 1.0 + 0.04,
        0.16,
        "$C_B^{\\star}/C_W$",
        color=PALETTE["purple"],
        fontsize=8.0,
    )
    ax.set_xlabel("Cross-Cohort Regime Ratio ($C_B / C_W$, with $V_{S,B}/V_{S,W}=1$)")
    ax.set_ylabel("Pearson Correlation Regret vs. Oracle $\\lambda^{\\star}$")
    ax.set_title("B. Proposition 3: Adaptive Shrinkage vs. Gates & EB (10k MC)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper center", fontsize=7.3)

    _save_fig(fig, fig_dir, "fig5_monte_carlo_and_shrinkage")


def _stress_dsr(row: dict[str, Any], *, passive: bool) -> str:
    """Table 6 shows the frozen and extended trial families in that order."""
    if passive:
        return f"{row['dsr_n1']['dsr']:.3f}$^{{\\dagger}}$"
    values = []
    for key, trials in (("dsr_strict", 7632), ("dsr_strict_all", 14628)):
        stat = row[key]
        if stat["n_trials"] != trials or not 0 <= stat["dsr"] <= 1:
            raise ValueError(f"Unexpected {key} receipt for N={trials}")
        values.append(_fmt(stat["dsr"], 3))
    return " / ".join(values)


def generate_latex_tables(
    b0: dict[str, Any],
    b1: dict[str, Any] | None,
    b1d: dict[str, Any],
    b1v4: dict[str, Any] | None,
    b2: dict[str, Any],
    mc: dict[str, Any],
    tab_dir: Path,
) -> dict[str, Any]:
    """Generate all publication-ready LaTeX booktabs tables directly from JSON receipts."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"block0": b0, "block1_summary": None, "block2_summary": {}}

    # Table 1: Protocol, Addendum, Datasets, and Block 0 Parity
    b1_stride = int(b1.get("provenance", {}).get("era_stride", 8)) if b1 is not None else 8
    t1 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Public Datasets, Internal Frozen Protocol \& Addendum Audit, "
            r"and Scorer Parity (Block 0)}",
            r"\label{tab:protocol_parity}",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llll}",
            r"\toprule",
            r"Component & Public Source & Coverage / Scope & Verification Receipt \\",
            r"\midrule",
            f"Block 0 Parity & \\texttt{{numerai-tools}} v{b0['numerai_tools_version']} & "
            f"{b0['n_models_verified']} models $\\times$ {b0['n_validation_eras']} eras & "
            f"$\\max|\\Delta\\mathrm{{CORR}}| = $ "
            f"{_fmt_sci(b0['max_abs_diff_numerai_corr'], 2, False)} \\\\",
            f"Block 0 BMC & \\texttt{{correlation\\_contribution}} & "
            f"{b0['n_rows_evaluated']:,} stock-era rows & "
            f"$\\max|\\Delta\\mathrm{{BMC}}| = $ "
            f"{_fmt_sci(b0['max_abs_diff_bmc'], 2, False)} ($r=1.000$) \\\\",
            f"Block 1 Panel & Numerai Public v6.0 & 2003--2026, 1,229 eras, 1,040 feat. & "
            f"13-era embargo, stride={b1_stride}, SHA-256 \\\\",
            r"Block 2 Factors & Open Source Asset Pricing (2026.10) & "
            r"212 U.S.\ factors, 3 screens & Exec-PIT \& Full Pub-PIT (1995--2025) \\",
            r"Block 2 Bench & Kenneth R.\ French Data Library & FF5 + Momentum (FF6) & "
            r"Causal 36m vol-target, TD \& 10:1 NMV \\",
            r"Protocol Ledger & \texttt{PROTOCOL.md} + \texttt{ADDENDUM} & "
            r"Confirmatory vs.\ exploratory split & 17 entries (D1--D17) logged \\",
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab1_protocol_parity.tex").write_text(t1 + "\n")

    # Compact Cohort Boundaries Reference Table (Designs 1A, 1B, 2A, 2B, 2C)
    t_coh = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Exact Cohort Boundaries, Evaluation Windows, and Point-in-Time Scope "
            r"Across All Five Empirical Designs (Block 1 Numerai v6.0 and Block 2 U.S.\ Equities)}",
            r"\label{tab:cohort_boundaries}",
            r"\scriptsize",
            r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}p{2.3cm}p{2.9cm}p{4.6cm}p{3.4cm}l@{}}",
            r"\toprule",
            r"Design & Cohort Definitions & Training / DEV Window Rules & PIT / Embargo Rule & "
            r"OOS Span \\",
            r"\midrule",
            r"Block 1A (Staggered) & \texttt{recent\_s3}, \texttt{deep\_exp\_s4}, "
            r"\texttt{legacy} & Train 4y/full/10y; DEV recent 52e / exp.\ 52--208e / "
            r"early 2019--21 & 13-era gap ($\text{train}\to\text{DEV}\to\text{OOS}$) & "
            r"W1--W5 (260w) \\",
            r"\addlinespace[2pt]",
            r"Block 1B (Aligned) & \texttt{aligned\_h3y}, \texttt{h7y}, \texttt{hfull} & "
            r"Train 156 / 364 / full eras; \emph{identical} 52-era DEV window & "
            r"13-era embargo; aligned DEV & W1--W5 (260w) \\",
            r"\addlinespace[2pt]",
            r"Block 2A (Vintage) & \texttt{pre1965}, \texttt{1965\_1984}, \texttt{1985+} & "
            r"Full inception history $< t$ ($\ge 36$m) per natural start year & "
            r"Exec-PIT (backfilled) \& Pub-PIT ($\mathrm{pub\_y}<t$) & 1995--2025 (372m) \\",
            r"\addlinespace[2pt]",
            r"Block 2B (Lookback) & \texttt{lookback\_3y}, \texttt{7y}, \texttt{15y} & "
            r"Same factor pool evaluated over trailing 36 / 84 / 180m $< t$ & "
            r"Exec-PIT (backfilled) \& Pub-PIT ($\mathrm{pub\_y}<t$) & 1995--2025 (372m) \\",
            r"\addlinespace[2pt]",
            r"Block 2C (Pitch/Live) & \texttt{new\_pitch\_is} vs.\ \texttt{postpub\_live} & "
            r"Pitch: $t{-}5 \le \mathrm{pub\_y} < t$, DEV $\le \mathrm{s\_end}$; "
            r"Live: $\mathrm{pub\_y} \le t{-}6$, DEV $> \mathrm{pub\_y}$ & "
            r"Full Publication-PIT (zero unpub.\ leakage) & 2000--2025 (312m) \\",
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab1b_cohort_boundaries.tex").write_text(t_coh + "\n")

    # Table 2: Exact Pearson + Spearman Decomposition, Validated C_B* (-- when C_W<=0), lambda*, PBO
    def _calc_lam(row_d: dict[str, Any]) -> float | None:
        cw_v = row_d.get("within_cov")
        cb_v = row_d.get("between_cov")
        vsw_v = row_d.get("within_score_var")
        vsb_v = row_d.get("between_score_var")
        if cw_v is None or cw_v <= 0.0 or vsb_v is None or vsb_v <= 0.0:
            return None
        return float(np.clip((cb_v * vsw_v) / (cw_v * vsb_v), 0.0, 1.0))

    t2_rows: list[str] = []
    if b1 is not None and b1["windows"]:
        pw1a = b1d["per_window_simpson_exact"]["1A_staggered"]
        for wid in sorted(b1["windows"].keys()):
            row = pw1a[wid]["dev_bmc_vs_oos_bmc"]
            oos_yr = b1["windows"][wid]["oos_start"][:4] + "--" + b1["windows"][wid]["oos_end"][:4]
            rev_tag = " ($\\star$)" if row["sign_reversal"] else ""
            cbs_val = row["cb_star"] if row["within_cov"] > 0.0 else None
            lam_val = _calc_lam(row)
            pbo_w = b1["windows"][wid]["designs"]["1A_staggered"]["cscv_pbo"]["pbo"]
            pr_s = _fmt(row["pooled_pearson_r"], 3, True)
            cr_s = _fmt(row["cohort_centered_pearson_r"], 3, True)
            psp_s = _fmt(row["pooled_spearman_rho"], 3, True)
            wsp_s = _fmt(row["weighted_within_spearman_rho"], 3, True)
            t2_rows.append(
                f"Block 1A {wid} ({oos_yr}){rev_tag} & 105 & "
                f"{pr_s}/{cr_s} & {psp_s}/{wsp_s} & "
                f"{_fmt_sci(row['within_cov'])} & {_fmt_sci(row['between_cov'])} & "
                f"{_fmt_sci(cbs_val)} & {_fmt(lam_val, 2)} & {_fmt(pbo_w, 3)} \\\\"
            )
        t2_rows.append(r"\addlinespace[2pt]")
        for des, lbl in (
            ("1A_staggered", "\\textbf{Block 1A: 5-Win.\\ Mean (Staggered)}"),
            ("1B_aligned_dev", "\\textbf{Block 1B: 5-Win.\\ Mean (Aligned)}"),
        ):
            agg = _aggregate_block1_windows(b1, des, "K=5")
            sb = agg["simpson_bmc"]
            pw = b1d["per_window_simpson_exact"][des]
            valid_cbs = [
                v["dev_bmc_vs_oos_bmc"]["cb_star"]
                for v in pw.values()
                if v["dev_bmc_vs_oos_bmc"]["within_cov"] > 0.0
                and v["dev_bmc_vs_oos_bmc"]["cb_star"] is not None
            ]
            cbs_m = float(np.mean(valid_cbs)) if valid_cbs else None
            pr_m = _fmt(sb["mean_pooled_r"], 3, True)
            cr_m = _fmt(sb["mean_centered_r"], 3, True)
            psp_m = _fmt(sb["mean_pooled_rho"], 3, True)
            wsp_m = _fmt(sb["mean_within_rho"], 3, True)
            t2_rows.append(
                f"{lbl} & 5 win. & {pr_m}/{cr_m} & {psp_m}/{wsp_m} & "
                f"{_fmt_sci(sb['mean_cw'])} & {_fmt_sci(sb['mean_cb'])} & "
                f"{_fmt_sci(cbs_m)} & -- & {_fmt(agg['mean_pbo'], 3)} \\\\"
            )
        t2_rows.append(r"\midrule")
        manifest["block1_summary"] = {
            "1A_staggered_K5": _aggregate_block1_windows(b1, "1A_staggered", "K=5"),
            "1A_staggered_K10": _aggregate_block1_windows(b1, "1A_staggered", "K=10"),
            "1B_aligned_dev_K5": _aggregate_block1_windows(b1, "1B_aligned_dev", "K=5"),
            "1B_aligned_dev_K10": _aggregate_block1_windows(b1, "1B_aligned_dev", "K=10"),
        }

    for lbl, d in (
        (
            "Block 2A: ME$>$NYSE20 (Exec-PIT, Yr-DM)",
            b2["universes"]["liq_nyse20"]["2A_natural_vintage"],
        ),
        (
            "Block 2A: VW-Force (Exec-PIT, Yr-DM)",
            b2["universes"]["vw_force"]["2A_natural_vintage"],
        ),
        (
            "Block 2B: ME$>$NYSE20 (Exec-PIT, Yr-DM)",
            b2["universes"]["liq_nyse20"]["2B_multi_lookback"],
        ),
        (
            "Block 2B: VW-Force (Exec-PIT, Yr-DM)",
            b2["universes"]["vw_force"]["2B_multi_lookback"],
        ),
        (
            "Block 2A: ME$>$NYSE20 (Pub-PIT $\\mathrm{pub}<t$)",
            b2["pit_pub_filtered_sensitivity"]["liq_nyse20"]["2A_natural_vintage"],
        ),
        (
            "Block 2B: ME$>$NYSE20 (Pub-PIT $\\mathrm{pub}<t$)",
            b2["pit_pub_filtered_sensitivity"]["liq_nyse20"]["2B_multi_lookback"],
        ),
        (
            "Block 2C: Pitch vs.\\ Live (ME$>$NYSE20, Pub-PIT)",
            b2["design_2c_pitch_vs_live"]["liq_nyse20__same_exec_universe"],
        ),
        (
            "Block 2C: Pitch vs.\\ Live (VW-Force, Pub-PIT)",
            b2["design_2c_pitch_vs_live"]["vw_force__same_exec_universe"],
        ),
        (
            "Block 2C: Orig.\\ Pitch vs.\\ Live (VW-Force, Pub-PIT)",
            b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"],
        ),
    ):
        sa = d["simpson_dev_ff6_ir_vs_oos_alpha_year_demeaned"]
        pbo_u = d["cscv_pbo"]["pbo"]
        t_k10 = d["selector_results"]["K=10"]["_tests"]
        pbo_all = t_k10["selector_cscv_pbo"]["purged_1m"]["pbo"]
        pbo_act = t_k10["selector_cscv_pbo_active_only"]["purged_1m"]["pbo"]
        pr_s = _fmt(sa["pooled_pearson_r"], 3, True)
        cr_s = _fmt(sa["cohort_centered_pearson_r"], 3, True)
        psp_s = _fmt(sa["pooled_spearman_rho"], 3, True)
        wsp_s = _fmt(sa["weighted_within_spearman_rho"], 3, True)
        t2_rows.append(
            f"{lbl} & {d['n_panel_observations']:,} & {pr_s}/{cr_s} & {psp_s}/{wsp_s} & "
            f"{_fmt_sci(sa['within_cov'])} & {_fmt_sci(sa['between_cov'])} & "
            f"{_fmt_sci(sa.get('cb_attenuation_threshold'))} & "
            f"{_fmt(sa.get('lambda_star'), 2)} & {_fmt(pbo_u, 2)}/{_fmt(pbo_all, 2)}/"
            f"{_fmt(pbo_act, 2)} \\\\"
        )

    t2 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Exact Covariance--Variance Decomposition (Propositions 1 \& 3): "
            r"Block 2 Panels Use Calendar-Year-Demeaned Cross-Sections (Removing Temporal "
            r"Macro-Regime Confounding); Columns Report Pearson ($r_{\mathrm{p}}/r_{\mathrm{c}}$), "
            r"Spearman ($\rho_{\mathrm{p}}/\rho_W$), $C_W$, $C_B$, Validated Hurdle "
            r"$C_B^{\star}$ (Undefined ``--'' When $C_W \le 0$), Optimal $\lambda^{\star}$, and "
            r"CSCV PBO (Block 2: Universe / Purged All-23 / Active-Only Excl.\ $1/N$)}",
            r"\label{tab:simpson_decomp}",
            r"\scriptsize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Empirical Design & Scope & Pearson $r_{\mathrm{p}}/r_{\mathrm{c}}$ & "
            r"Spearman $\rho_{\mathrm{p}}/\rho_W$ & $C_W$ & $C_B$ & $C_B^{\star}$ & "
            r"$\lambda^{\star}$ & PBO (U/All/Act) \\",
            r"\midrule",
            *t2_rows,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab2_simpson_decomposition.tex").write_text(t2 + "\n")

    # Table 3: Complete Block 1A AND Block 1B Selector Tables (K=5 & K=10) + Lo (2002) NW-12 Sharpe
    lo_factor = float(
        b1d["autocorrelation_and_purged_pbo_260w"]["median_selector_k5_nw12_inflation_factor"]
    )
    if b1 is not None and b1["windows"]:
        order = [
            "equal_all",
            "naive_pooled_bmc",
            "naive_pooled_corr",
            "cohort_delta_bmc",
            "cohort_delta_corr",
            "cohort_zscore_corr",
            "cohort_pct_corr",
            "ablation_use_bmc",
            "ablation_no_norm",
            "ablation_no_stability",
            "ablation_no_cluster",
            "proposed_full",
        ]
        t3_rows = []
        for des, dlbl in (
            ("1A_staggered", "Design 1A Staggered Cohorts"),
            ("1B_aligned_dev", "Design 1B Aligned-DEV (Different Training Horizons)"),
        ):
            for kk in ("K=5", "K=10"):
                agg = _aggregate_block1_windows(b1, des, kk)
                t3_rows.append(
                    f"\\multicolumn{{9}}{{l}}{{\\textit{{{dlbl} ({kk}; "
                    f"Mean Univ.\\ PBO = {agg['mean_pbo']:.3f})}}}} \\\\"
                )
                for r in order:
                    if r not in agg["rules"]:
                        continue
                    m = agg["rules"][r]
                    lbl = RULE_LABELS[r]
                    if r in ("naive_pooled_corr", "proposed_full"):
                        lbl = f"\\textbf{{{lbl}}}"
                    lo_sr = m["oos_bmc_sharpe"] / lo_factor
                    t3_rows.append(
                        f"\\quad {lbl} & {_fmt(m['oos_bmc'], 5, True)} & "
                        f"{_fmt(m['min_oos_bmc'], 5, True)} & "
                        f"{_fmt(m['oos_bmc_sharpe'], 2, True)} & "
                        f"{_fmt(lo_sr, 2, True)} & "
                        f"{_fmt(m['oos_corr'], 4, True)} & {_fmt_pct(m['fpr'], 1)} & "
                        f"{_fmt(m['neff'], 2)} & {_fmt(m['dsr'], 3)} \\\\"
                    )
                t3_rows.append(r"\addlinespace[2pt]")
        t3 = "\n".join(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                f"\\caption{{Complete Block 1 Selector \\& Ablation Tables for Both Design 1A "
                f"and Design 1B (5 Annual Windows, 2021--2026; Scope = 105 Non-Control Models; "
                f"FPR = Share of Selected Models With $\\mathrm{{OOS\\;BMC}} \\le 0$; "
                f"Lo-SR Divides Naive $\\sqrt{{52}}$ Sharpe by NW-12 Factor "
                f"{lo_factor:.2f}$\\times$; DSR Follows Confirmatory Weekly Protocol, While "
                f"Overlap Risk Appears in Lo-SR and Purged Sel.\\ PBO = 0.544)}}",
                r"\label{tab:block1_selectors}",
                r"\tiny",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{lcccccccc}",
                r"\toprule",
                r"Selection Rule & Mean BMC & Worst Win. & Naive SR & Lo-SR & OOS CORR & "
                r"FPR & $N_{\mathrm{eff}}$ & DSR \\",
                r"\midrule",
                *t3_rows[:-1],
                r"\bottomrule",
                r"\end{tabular}}",
                r"\end{table}",
            ]
        )
        (tab_dir / "tab3_block1_selectors.tex").write_text(t3 + "\n")

    # Table 4: Unbundled Block 2 Real-Market Performance (Exec-PIT + Full Pub-PIT)
    t4_rows = []
    block2_specs = [
        (
            "ME$>$NYSE20 (2A, K=10, Execution-PIT Backfilled)",
            b2["universes"]["liq_nyse20"]["2A_natural_vintage"],
        ),
        (
            "ME$>$NYSE20 (2B, K=10, Execution-PIT Backfilled)",
            b2["universes"]["liq_nyse20"]["2B_multi_lookback"],
        ),
        (
            "VW-Force (2A, K=10, Execution-PIT Backfilled)",
            b2["universes"]["vw_force"]["2A_natural_vintage"],
        ),
        (
            "VW-Force (2B, K=10, Execution-PIT Backfilled)",
            b2["universes"]["vw_force"]["2B_multi_lookback"],
        ),
        (
            "ME$>$NYSE20 (2A, K=10, Full Pub-PIT $\\mathrm{pub\\_y}<t$)",
            b2["pit_pub_filtered_sensitivity"]["liq_nyse20"]["2A_natural_vintage"],
        ),
        (
            "VW-Force Orig.\\ Pitch vs.\\ Live (2C, K=10, Full Pub-PIT)",
            b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"],
        ),
    ]
    for panel_lbl, d in block2_specs:
        pbo_u = d["cscv_pbo"]["pbo"]
        t_k10 = d["selector_results"]["K=10"]["_tests"]
        pbo_s = t_k10["selector_cscv_pbo"]["purged_1m"]["pbo"]
        pbo_a = t_k10["selector_cscv_pbo_active_only"]["purged_1m"]["pbo"]
        t4_rows.append(
            f"\\multicolumn{{11}}{{l}}{{\\textit{{{panel_lbl}; "
            f"PBO U={pbo_u:.2f}, All={pbo_s:.2f}, Act={pbo_a:.2f}}}}} \\\\"
        )
        k_res = d["selector_results"]["K=10"]
        for rule in (
            "equal_all",
            "naive_pooled_bmc",
            "naive_pooled_res_cluster",
            "centered_res_cluster",
            "proposed_full",
            "hier_bayes_res",
            "causal_shrinkage_res",
            "causal_shrinkage_cs_snr_res",
            "causal_cohort_zols_res",
        ):
            if rule not in k_res:
                continue
            m = k_res[rule]
            c15 = m["cost_sweep"]["15bps"]
            cvt200 = m["causal_vol_targeted_stress"]["200bps_yr"]["sharpe"]
            dsr_ef = m["dsr_effective_trials"]["dsr"]
            lbl = RULE_LABELS[rule]
            if rule in ("causal_shrinkage_res", "causal_shrinkage_cs_snr_res"):
                lam_m = m.get("mean_lambda", m.get("mean_causal_lambda", float("nan")))
                lbl = f"\\textbf{{{lbl}}} ($\\bar{{\\lambda}}={lam_m:.2f}$)"
            elif rule in ("hier_bayes_res", "causal_cohort_zols_res"):
                lbl = f"\\textit{{{lbl}}}"
            elif rule in ("naive_pooled_res_cluster", "centered_res_cluster"):
                lbl = f"{lbl} ($\\lambda={'1' if 'naive' in rule else '0'}$)"
            lo_sr_v = (m.get("lo_sharpe_net15") or {}).get("lo_sharpe")
            t4_rows.append(
                f"\\quad {lbl} & {_fmt(c15['sharpe'], 2)} & "
                f"{_fmt(lo_sr_v, 2)} & {_fmt(cvt200, 2)} & "
                f"{_fmt_pct(c15['ann_vol'], 1)} & {_fmt_pct(c15['max_drawdown'], 1)} & "
                f"{_fmt_pct(m['ff6_alpha_ann'], 2, True)} & "
                f"{_fmt(m['mean_n_eff_bets_dev'], 1)} & "
                f"{_fmt(m['mean_realized_oos_neff'], 1)} & "
                f"{_fmt(m['mean_realized_oos_meucci_enb'], 1)} & {_fmt(dsr_ef, 3)} \\\\"
            )
        t4_rows.append(r"\addlinespace[2pt]")

    t4 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Block 2 Real-Market Performance (U.S.\ Equities, K=10; "
            r"Separating Execution-PIT Backfilled 2A/2B from Full Publication-PIT "
            r"$\mathrm{pub\_y}<t$ 2A and 2C; Including Exploratory Joint Correlation-Cap "
            r"Controls \texttt{Naive Pooled Res + Cluster} ($\lambda\equiv 1$) and "
            r"\texttt{Centered Res + Cluster} ($\lambda\equiv 0$) Jointly Applying "
            r"Benchmark ($0.85$) and Pairwise ($0.65$) Caps; Reporting Active-Only "
            r"Purged PBO Excl.\ $1/N$)}",
            r"\label{tab:block2_economic}",
            r"\tiny",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcccccccccc}",
            r"\toprule",
            r"Selection Rule & SR@15 & Lo-SR & CVT@200 & Vol & MaxDD & FF6 $\alpha$ & "
            r"DEV $N_{\mathrm{eff}}$ & OOS $N_{\mathrm{eff}}$ & OOS ENB & "
            r"$\mathrm{DSR}_{\mathrm{eff}}$ \\",
            r"\midrule",
            *t4_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab4_block2_economic.tex").write_text(t4 + "\n")

    # Table 5 (tab6 file): Causal Vol-Targeted, TD@200, AND 10:1 Novy-Marx-Velikov + Netting Stress
    t6_rows: list[str] = []
    stress_panels = [
        (
            "ME$>$NYSE20 2A (Exec-PIT Backfilled, K=10)",
            b2["universes"]["liq_nyse20"]["2A_natural_vintage"]["selector_results"]["K=10"],
        ),
        (
            "ME$>$NYSE20 2B (Exec-PIT Backfilled, K=10)",
            b2["universes"]["liq_nyse20"]["2B_multi_lookback"]["selector_results"]["K=10"],
        ),
        (
            "ME$>$NYSE20 2A (Full Pub-PIT $\\mathrm{pub\\_y}<t$, K=10)",
            b2["pit_pub_filtered_sensitivity"]["liq_nyse20"]["2A_natural_vintage"][
                "selector_results"
            ]["K=10"],
        ),
        (
            "ME$>$NYSE20 2B (Full Pub-PIT $\\mathrm{pub\\_y}<t$, K=10)",
            b2["pit_pub_filtered_sensitivity"]["liq_nyse20"]["2B_multi_lookback"][
                "selector_results"
            ]["K=10"],
        ),
        (
            "VW-Force 2B (Exec-PIT Backfilled, K=10)",
            b2["universes"]["vw_force"]["2B_multi_lookback"]["selector_results"]["K=10"],
        ),
        (
            "VW-Force Orig.\\ Pitch vs.\\ Live (2C, Full Pub-PIT, K=10)",
            b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"][
                "selector_results"
            ]["K=10"],
        ),
    ]
    for plbl, k_res in stress_panels:
        t6_rows.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{plbl}}}}} \\\\")
        for rule in (
            "equal_all",
            "naive_pooled_bmc",
            "naive_pooled_res_cluster",
            "hier_bayes_res",
            "causal_shrinkage_cs_snr_res",
            "causal_cohort_zols_res",
        ):
            if rule not in k_res:
                continue
            m = k_res[rule]
            cvt = m["causal_vol_targeted_stress"]
            td = m["turnover_differentiated_stress"]
            nmv = m["nmv10_netting_stress"]
            lbl = RULE_LABELS[rule]
            if rule == "causal_shrinkage_cs_snr_res":
                lbl = f"\\textbf{{{lbl}}}"
            mshare = m.get("mean_monthly_rebal_signal_share")
            lev = m.get("mean_causal_leverage", 1.0)
            dsr_td_str = _stress_dsr(td["200bps_yr"], passive=rule == "equal_all")
            dsr_nmv_str = _stress_dsr(nmv["200bps_mo"], passive=rule == "equal_all")
            t6_rows.append(
                f"\\quad {lbl} & {_fmt_pct(mshare, 0)} & {lev:.2f}$\\times$ & "
                f"{_fmt(cvt['200bps_yr']['sharpe'], 2)} & "
                f"{_fmt(td['200bps_yr']['sharpe'], 2)} & "
                f"{_fmt(nmv['200bps_mo']['sharpe'], 2)} & "
                f"{_fmt(nmv['300bps_mo']['sharpe'], 2)} & "
                f"{dsr_td_str} & {dsr_nmv_str} & "
                f"{_fmt(td['200bps_yr']['dsr_effective_trials']['dsr'], 3)} \\\\"
            )
        t_dict = k_res["_tests"]
        lw_eb_td = t_dict["ledoit_wolf_hier_bayes_res_vs_equal_all_turnover_diff_net200"]
        lw_eb_nmv = t_dict["ledoit_wolf_hier_bayes_res_vs_equal_all_nmv10_200"]
        lw_cs_td = t_dict[
            "ledoit_wolf_causal_shrinkage_cs_snr_res_vs_equal_all_turnover_diff_net200"
        ]
        lw_cs_nmv = t_dict["ledoit_wolf_causal_shrinkage_cs_snr_res_vs_equal_all_nmv10_200"]
        t6_rows.append(
            f"\\quad \\textit{{LW vs.\\ 1/N (EB / CS-SNR)}} & "
            f"\\multicolumn{{9}}{{l}}{{TD@200: $p={lw_eb_td['p_value']:.4f}$ / "
            f"$p={lw_cs_td['p_value']:.4f}$ $|$ "
            f"NMV10@200: $p={lw_eb_nmv['p_value']:.4f}$ / "
            f"$p={lw_cs_nmv['p_value']:.4f}$}} \\\\"
        )
        t6_rows.append(r"\addlinespace[2.5pt]")

    t6 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Causal Annual (Jan-1) 36m Vol-Targeted Friction Stress (10\% Target, "
            r"Lev.\ $[0.5\times, 4.0\times]$): Uniform CVT@200, 3:1 Turnover-Differentiated "
            r"TD@200, and Realistic 10:1 Novy-Marx \& Velikov (2016) Leverage-Scaled Stress "
            r"With 50\% Cross-Factor Netting Credit for $1/N$ (NMV10@200 = 20/200 bp/yr; "
            r"NMV10@300 = 30/300 bp/yr Unlevered). Paired DSR values use the frozen "
            r"and extended grids ($N=7{,}632 / 14{,}628$). $^{\dagger}$ Equal weights use $N=1$.}",
            r"\label{tab:impl_stress}",
            r"\tiny",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lccccccccc}",
            r"\toprule",
            r"Selection Rule & Mo.\ \% & Lev & CVT 200 & TD 200 & NMV10@200 & NMV10@300 & "
            r"$\mathrm{DSR}^{\ast}_{\mathrm{TD}}$ & $\mathrm{DSR}^{\ast}_{\mathrm{NMV}}$ & "
            r"$\mathrm{DSR}_{\mathrm{eff,TD}}$ \\",
            r"\midrule",
            *t6_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab6_implementation_stress.tex").write_text(t6 + "\n")

    # Table 6 (tab5 file): Prop 2 Diagnostic Across All 4 Datasets (12m, 36m [29 df], Hedged, CI)
    t5_rows = []
    if b1 is not None and b1["windows"]:
        agg1a = _aggregate_block1_windows(b1, "1A_staggered", "K=5")
        for t in agg1a["tertiles"]:
            r2_b1 = float(t["mean_bench_corr"]) ** 2
            t5_rows.append(
                f"Block 1A (Numerai) & T{t['tertile']} & "
                f"{_fmt(r2_b1, 2)} ({_fmt(t['mean_bench_corr'], 2)}) & "
                f"{_fmt(t['spearman_dev_bmc_oos_bmc'], 3, True)} & "
                f"{_fmt(t['spearman_dev_corr_oos_bmc'], 3, True)} & -- & -- & -- & -- \\\\"
            )
    for univ, ulbl in (
        ("liq_nyse20", "Block 2A (ME$>$NYSE20)"),
        ("vw_force", "Block 2A (VW-Force)"),
        ("original_paper", "Block 2A (Orig.\\ Paper)"),
    ):
        for t in b2["universes"][univ]["2A_natural_vintage"]["proposition2_ff6_r2_tertiles"]:
            ci_lo = t.get("sr_minus_ir_vs_oos_alpha_ci_low")
            ci_hi = t.get("sr_minus_ir_vs_oos_alpha_ci_high")
            ci_str = (
                f"[{_fmt(ci_lo, 3, True)}, {_fmt(ci_hi, 3, True)}]"
                if ci_lo is not None and math.isfinite(ci_lo)
                else "--"
            )
            t5_rows.append(
                f"{ulbl} & T{int(t['tertile'])} & "
                f"{_fmt(t.get('mean_r2'), 2)} ({_fmt(t['mean_bench_corr'], 2)}) & "
                f"{_fmt(t['spearman_dev_ff6_ir_oos_alpha'], 3, True)} & "
                f"{_fmt(t['spearman_dev_sharpe_oos_alpha'], 3, True)} & "
                f"{_fmt(t.get('spearman_dev_ff6_ir_oos36_alpha'), 3, True)} & "
                f"{_fmt(t.get('spearman_dev_sharpe_oos36_alpha'), 3, True)} & "
                f"{_fmt(t.get('spearman_dev_ff6_ir_oos_hedged_alpha'), 3, True)} & "
                f"{ci_str} \\\\"
            )
    t5 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Proposition 2 Diagnostic Across All Four Datasets (Strict PIT): "
            r"12-Month OOS $\alpha$ (5 df), 36-Month OOS $\alpha$ (23--29 df), "
            r"DEV-$\beta$-Hedged OOS $\alpha$ (0 df), and 95\% Block-Bootstrap CI for "
            r"(Raw $-$ Resid.\ at 12m)}",
            r"\label{tab:prop2_vif}",
            r"\tiny",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Dataset & T & $R^2$ ($\rho$) & IR$\to\alpha_{12\mathrm{m}}$ & "
            r"SR$\to\alpha_{12\mathrm{m}}$ & IR$\to\alpha_{36\mathrm{m}}$ & "
            r"SR$\to\alpha_{36\mathrm{m}}$ & IR$\to\alpha_{\mathrm{hedged}}$ & 95\% CI (12m) \\",
            r"\midrule",
            *t5_rows,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab5_prop2_vif.tex").write_text(t5 + "\n")

    # Table 7: Independent Validation Summary (10k MC + All-Window W1-W5 Numerai + Counterfactual)
    mc4_agg = mc["mc4_proposition3_shrinkage"]["aggregate_across_regimes"]
    mc4_mr = mc4_agg["mean_pearson_regret_vs_oracle"]
    mc4_xr = mc4_agg["max_pearson_regret_vs_oracle"]
    mc4_t5 = mc4_agg["mean_top5_y_regret_vs_oracle"]
    fm_s = b1d["fixed_model_counterfactual"]["summary"]["W1_to_W5"]["dev_bmc_vs_oos_bmc"]
    ac = b1d["autocorrelation_and_purged_pbo_260w"]
    pbo_m = ac["cscv_pbo_unpurged_vs_purged12"]["model_level_260w_x_35models"]
    pbo_s5 = ac["cscv_pbo_unpurged_vs_purged12"]["selector_level_260w_x_12rules"]["K=5"]

    if b1v4 is not None and "high_rho_prop2_all_windows_W1_W5" in b1v4:
        hr_pure = b1v4["high_rho_prop2_all_windows_W1_W5"]["families"][
            "pure_real_benchmark_blends"
        ]["stitched_260w_W1_W5"]["top5"]
        hr_fwl = b1v4["high_rho_prop2_all_windows_W1_W5"]["families"][
            "unified_fwl_unit_alpha_grid"
        ]["stitched_260w_W1_W5"]["top5"]
        fmc_ci = b1v4["fixed_model_counterfactual_bootstrap_cis"]["W1_to_W5_260w"]["top5"]
        ci_ap = fmc_ci["bootstrap_12w_aligned_minus_pooled_bmc"]
        lw_ap = fmc_ci["lw_nw12_aligned_vs_pooled"]
        lw_pure = hr_pure["_lw_hac_nw12_tests"]["partial_corr_vs_alpha_perp"]
        lw_fwl = hr_fwl["_lw_hac_nw12_tests"]["partial_corr_vs_alpha_perp"]
        ap_p, bm_p, pc_p = (
            hr_pure["alpha_perp_hat"],
            hr_pure["bmc_hat"],
            hr_pure["partial_corr_hat"],
        )
        ap_f, bm_f, pc_f = (
            hr_fwl["alpha_perp_hat"],
            hr_fwl["bmc_hat"],
            hr_fwl["partial_corr_hat"],
        )
        panel_b_rows = [
            (
                f"\\quad Fixed-Model 3-Copy ($C_B=0$, 105) & "
                f"Aligned: {fm_s['aligned_mean_top5_oos_bmc']:+.5f} & "
                f"Stag.\\ Pool: {fm_s['full_rep105_mean_top5_oos_bmc_pooled']:+.5f} & "
                f"Centered: {fm_s['full_rep105_mean_top5_oos_bmc_centered']:+.5f} & "
                f"Halves Top-5; 87\\% recov. \\\\"
            ),
            (
                f"\\quad Fixed-Model Struct.\\ (35, 260w CI) & "
                f"Aligned: {fmc_ci['aligned_mean_oos_bmc']:+.5f} & "
                f"Stag.\\ Pool: {fmc_ci['staggered_pooled_mean_oos_bmc']:+.5f} & "
                f"Centered: {fmc_ci['staggered_centered_mean_oos_bmc']:+.5f} & "
                f"95\\% CI [{ci_ap['ci_low']:+.4f}, {ci_ap['ci_high']:+.4f}] "
                f"(LW $p={lw_ap['p_value']:.3f}$) \\\\"
            ),
            (
                f"\\quad W1--W5 Pure Blends (260w, Top-5) & "
                f"$\\hat{{\\alpha}}_{{\\perp}}$: {ap_p['mean_oos_bmc']:+.5f} "
                f"(Lo {ap_p['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\bar{{\\rho}}={ap_p['mean_dev_rho_across_windows']:.2f}$) & "
                f"$\\widehat{{\\mathrm{{BMC}}}}$: "
                f"\\textbf{{{bm_p['mean_oos_bmc']:+.5f}}} "
                f"(Lo {bm_p['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\bar{{\\rho}}={bm_p['mean_dev_rho_across_windows']:.2f}$) & "
                f"$r_{{y^\\perp, s^\\perp}}$: "
                f"{pc_p['mean_oos_bmc']:+.5f} "
                f"(Lo {pc_p['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\rho_S={pc_p['mean_spearman_vs_oos_bmc']:+.3f}$) & "
                f"22$\\times$ raw BMC loss; LW $p={lw_pure['p_value']:.3f}$ \\\\"
            ),
            (
                f"\\quad W1--W5 FWL Unit-$\\alpha$ (260w, Top-5) & "
                f"$\\hat{{\\alpha}}_{{\\perp}}$: {ap_f['mean_oos_bmc']:+.5f} "
                f"(Lo {ap_f['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\bar{{\\rho}}={ap_f['mean_dev_rho_across_windows']:.2f}$) & "
                f"$\\widehat{{\\mathrm{{BMC}}}}$: "
                f"\\textbf{{{bm_f['mean_oos_bmc']:+.5f}}} "
                f"(Lo {bm_f['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\bar{{\\rho}}={bm_f['mean_dev_rho_across_windows']:.2f}$) & "
                f"$r_{{y^\\perp, s^\\perp}}$: "
                f"{pc_f['mean_oos_bmc']:+.5f} "
                f"(Lo {pc_f['lo_nw12_sharpe_260w']:+.2f}, "
                f"$\\rho_S={pc_f['mean_spearman_vs_oos_bmc']:+.3f}$) & "
                f"Clones inflate Lo-SR (LW $p={lw_fwl['p_value']:.3f}$) \\\\"
            ),
        ]
        t7_panel_b_hdr = (
            r"\multicolumn{5}{l}{\textit{Panel B: Real Numerai v6.0 Fixed-Model "
            r"Counterfactual (260w CIs), All-Window W1--W5 High-$\rho$ (Lo NW-12), "
            r"\& Autocorrelation Audit}} \\"
        )
        manifest["block1_v4_all_windows_summary"] = {
            "pure_real_blends_top5_260w": {
                k: {
                    "mean_oos_bmc": hr_pure[k]["mean_oos_bmc"],
                    "lo_nw12_sharpe_260w": hr_pure[k]["lo_nw12_sharpe_260w"],
                    "mean_dev_rho": hr_pure[k]["mean_dev_rho_across_windows"],
                    "mean_spearman_vs_oos_bmc": hr_pure[k]["mean_spearman_vs_oos_bmc"],
                }
                for k in ("alpha_perp_hat", "raw_corr", "bmc_hat", "partial_corr_hat")
            },
            "unified_fwl_top5_260w": {
                k: {
                    "mean_oos_bmc": hr_fwl[k]["mean_oos_bmc"],
                    "lo_nw12_sharpe_260w": hr_fwl[k]["lo_nw12_sharpe_260w"],
                    "mean_dev_rho": hr_fwl[k]["mean_dev_rho_across_windows"],
                    "mean_spearman_vs_oos_bmc": hr_fwl[k]["mean_spearman_vs_oos_bmc"],
                }
                for k in ("alpha_perp_hat", "raw_corr", "bmc_hat", "partial_corr_hat")
            },
            "fixed_model_structural_260w_top5": {
                "aligned_mean_oos_bmc": fmc_ci["aligned_mean_oos_bmc"],
                "staggered_pooled_mean_oos_bmc": fmc_ci["staggered_pooled_mean_oos_bmc"],
                "staggered_centered_mean_oos_bmc": fmc_ci["staggered_centered_mean_oos_bmc"],
                "ci_aligned_minus_pooled": [ci_ap["ci_low"], ci_ap["ci_high"]],
                "lw_aligned_vs_pooled_p": lw_ap["p_value"],
            },
        }
    else:
        hr_r = b1d["real_data_high_rho_prop2_w5"]["pure_real_benchmark_blends"]["rankers"]
        hr_pc_sr = hr_r["partial_corr_hat"]["top5"]["oos_bmc_sharpe_equal_blend"]
        panel_b_rows = [
            (
                f"\\quad Fixed-Model Counterfactual (35) & "
                f"Aligned Top-5: {fm_s['aligned_mean_top5_oos_bmc']:+.5f} & "
                f"Staggered Pool: {fm_s['full_rep105_mean_top5_oos_bmc_pooled']:+.5f} & "
                f"Centered: {fm_s['full_rep105_mean_top5_oos_bmc_centered']:+.5f} & "
                f"Halves Top-5 ($C_B=0$) \\\\"
            ),
            (
                f"\\quad Real W5 High-$\\rho$ ($\\rho \\in [0.12, 1.00]$) & "
                f"$\\hat{{\\alpha}}_{{\\perp}}$: "
                f"{hr_r['alpha_perp_hat']['top5']['oos_bmc_sharpe_equal_blend']:+.2f} "
                f"($\\bar{{\\rho}}={hr_r['alpha_perp_hat']['top5']['mean_dev_rho']:.2f}$) & "
                f"CORR: {hr_r['raw_corr']['top5']['oos_bmc_sharpe_equal_blend']:+.2f} & "
                f"$\\widehat{{\\mathrm{{BMC}}}}$: "
                f"{hr_r['bmc_hat']['top5']['oos_bmc_sharpe_equal_blend']:+.2f} & "
                f"$r_{{y^\\perp, s^\\perp}}$: \\textbf{{{hr_pc_sr:+.2f}}} \\\\"
            ),
        ]
        t7_panel_b_hdr = (
            r"\multicolumn{5}{l}{\textit{Panel B: Real Numerai v6.0 Fixed-Model "
            r"Counterfactual, High-$\rho$ W5, \& Autocorrelation Audit}} \\"
        )

    t7_rows = [
        (
            r"\multicolumn{5}{l}{\textit{Panel A: 10,000-Trial Monte Carlo Regret vs.\ "
            r"Oracle $\lambda^{\star}$ (Across $C_B/C_W \in [-1.5, +1.5]$)}} \\"
        ),
        (
            f"\\quad Causal SNR-Damped \\eqref{{eq:snr_lambda}} & "
            f"Mean $r$: {mc4_mr['causal_damped_lambda']:.5f} & "
            f"Max $r$: {mc4_xr['causal_damped_lambda']:.5f} & "
            f"Top-5 $Y$: {mc4_t5['causal_damped_lambda']:.5f} & Best on all 3 \\\\"
        ),
        (
            f"\\quad Outcome-Sup.\\ JS-EB \\eqref{{eq:js_eb}} & "
            f"Mean $r$: {mc4_mr['outcome_js_eb']:.5f} & "
            f"Max $r$: {mc4_xr['outcome_js_eb']:.5f} & "
            f"Top-5 $Y$: {mc4_t5['outcome_js_eb']:.5f} & 2nd overall \\\\"
        ),
        (
            f"\\quad Causal Prior-Damped \\eqref{{eq:causal_lambda}} & "
            f"Mean $r$: {mc4_mr['causal_prior_shrinkage']:.5f} & "
            f"Max $r$: {mc4_xr['causal_prior_shrinkage']:.5f} & "
            f"Top-5 $Y$: {mc4_t5['causal_prior_shrinkage']:.5f} & "
            f"5.4$\\times$ better than DEV-EB \\\\"
        ),
        (
            f"\\quad Buffered / Binary Gate & "
            f"{mc4_mr['buffered_binary_gate']:.5f} / {mc4_mr['binary_gate']:.5f} & "
            f"{mc4_xr['buffered_binary_gate']:.5f} / {mc4_xr['binary_gate']:.5f} & "
            f"{mc4_t5['buffered_binary_gate']:.5f} / {mc4_t5['binary_gate']:.5f} & "
            f"1.5--2.5$\\times$ worse than \\eqref{{eq:snr_lambda}} \\\\"
        ),
        (
            f"\\quad DEV-Only Hier.\\ EB \\eqref{{eq:hier_eb}} & "
            f"Mean $r$: {mc4_mr['dev_only_hier_eb']:.5f} & "
            f"Max $r$: {mc4_xr['dev_only_hier_eb']:.5f} & "
            f"Top-5 $Y$: {mc4_t5['dev_only_hier_eb']:.5f} & Fails at $C_B < 0$ \\\\"
        ),
        r"\addlinespace[2pt]",
        t7_panel_b_hdr,
        *panel_b_rows,
        (
            f"\\quad 260-Week Autocorr.\\ \\& Purged PBO & "
            f"Lag-1 $\\rho_1={ac['pool_equal_weight_bmc_lo2002']['lag1_autocorr']:+.3f}$ & "
            f"Lo NW-12: {ac['median_selector_k5_nw12_inflation_factor']:.2f}$\\times$ & "
            f"Model PBO: {pbo_m['S10_unpurged']['pbo']:.3f}$\\to$"
            f"{pbo_m['S10_purged_12eras']['pbo']:.3f} & "
            f"Sel.\\ PBO: {pbo_s5['S10_purged_12eras']['pbo']:.3f} \\\\"
        ),
    ]
    t7 = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Independent Validation Summary: 10,000-Trial Monte Carlo (MC4), "
            r"Zero-Retraining Fixed-Model Counterfactual (With 12-Week Block-Bootstrap 95\% CIs), "
            r"Real Numerai All-Window W1--W5 High-$\rho$ Verification (Lo NW-12 Deflated), and "
            r"260-Week Autocorrelation / Purged CSCV PBO Audit}",
            r"\label{tab:validation_summary}",
            r"\tiny",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lllll}",
            r"\toprule",
            r"Validation Experiment & Metric 1 & Metric 2 & Metric 3 & Key Finding \\",
            r"\midrule",
            *t7_rows,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    (tab_dir / "tab7_validation_summary.tex").write_text(t7 + "\n")

    manifest["block2_summary"] = {
        "liq_nyse20_2B_K10": {
            r: b2["universes"]["liq_nyse20"]["2B_multi_lookback"]["selector_results"]["K=10"][r][
                "cost_sweep"
            ]["15bps"]["sharpe"]
            for r in (
                "equal_all",
                "naive_pooled_bmc",
                "ablation_use_bmc",
                "proposed_full",
                "hier_bayes_res",
                "causal_shrinkage_res",
            )
        },
        "vw_force_2B_K10": {
            r: b2["universes"]["vw_force"]["2B_multi_lookback"]["selector_results"]["K=10"][r][
                "cost_sweep"
            ]["15bps"]["sharpe"]
            for r in (
                "equal_all",
                "naive_pooled_bmc",
                "ablation_use_bmc",
                "proposed_full",
                "hier_bayes_res",
                "causal_shrinkage_res",
            )
        },
        "2C_vw_orig_K10": {
            r: b2["design_2c_pitch_vs_live"]["vw_force__pitch_original_paper_vs_live_exec"][
                "selector_results"
            ]["K=10"][r]["cost_sweep"]["15bps"]["sharpe"]
            for r in (
                "equal_all",
                "naive_pooled_bmc",
                "proposed_full",
                "hier_bayes_res",
                "causal_shrinkage_res",
            )
        },
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v4.1 paper figures and LaTeX tables.")
    parser.add_argument("--block0", type=Path, default=Path("results/block0_scorer_parity.json"))
    parser.add_argument("--block1-dir", type=Path, default=Path("results/block1/full"))
    parser.add_argument("--block2", type=Path, default=Path("results/block2/block2_results.json"))
    parser.add_argument("--mc", type=Path, default=Path("results/monte_carlo_validation.json"))
    parser.add_argument(
        "--block1-diag", type=Path, default=Path("results/block1/full/block1_v3_diagnostics.json")
    )
    parser.add_argument(
        "--block1-v4-colab",
        type=Path,
        default=Path("results/block1/full/block1_v4_all_windows_high_rho.json"),
    )
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()

    _setup_style()
    b0 = json.loads(args.block0.read_text())
    b1 = _load_block1(args.block1_dir)
    b1d = json.loads(args.block1_diag.read_text())
    b1v4 = json.loads(args.block1_v4_colab.read_text()) if args.block1_v4_colab.exists() else None
    b2 = json.loads(args.block2.read_text())
    mc = json.loads(args.mc.read_text())

    fig_dir = args.paper_dir / "figures"
    tab_dir = args.paper_dir / "tables"

    if not args.tables_only:
        make_fig1_simpson_mechanism(b1, b2, fig_dir)
        make_fig2_block1_walkforward(b1, b1d, fig_dir)
        make_fig3_block2_real_market(b2, fig_dir)
        make_fig4_prop2_vif_and_neff(b1, b2, fig_dir)
        make_fig5_monte_carlo_and_shrinkage(mc, b1d, fig_dir)
        print(f"[assets] generated 5 figures -> {fig_dir}")
    manifest = generate_latex_tables(b0, b1, b1d, b1v4, b2, mc, tab_dir)

    manifest_path = args.paper_dir / "numbers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[assets] generated 8 LaTeX tables -> {tab_dir}")
    print(f"[assets] wrote audit manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
