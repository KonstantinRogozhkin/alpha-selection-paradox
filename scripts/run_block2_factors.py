#!/usr/bin/env python3
"""CLI runner for Block 2: Real-Market Economic Replication (OpenSourceAP 2026.10 + FF6).

Generates:
- ``results/block2/block2_results.json`` (full v3 strictly point-in-time results,
  PIT publication-date-filtered sensitivity for 2A/2B, strictly post-publication 2C,
  Proposition 3 adaptive cohort shrinkage, hierarchical empirical-Bayes baseline,
  causal rolling vol-targeting, turnover-differentiated drag, realized OOS N_eff &
  Meucci ENB, 36m OOS FF6 tertiles, Lo Sharpe, effective-trials DSR, and selector PBO).
- ``results/block2/pit_audit_diff.json`` (exact before-vs-after PIT look-ahead audit
  deltas across Designs 2A, 2B, and 2C).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alpha_selection.block1_numerai import file_sha256
from alpha_selection.block2_factors import (
    load_block2_datasets,
    run_block2_backtest,
    run_block2_pitch_vs_live,
)
from alpha_selection.selection import ALL_SELECTION_RULES

AUDIT_RULES: tuple[str, ...] = ALL_SELECTION_RULES + (
    "causal_adaptive_raw",
    "causal_adaptive_res",
)


def _extract_design_snapshot(res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact K=10 & Simpson headline metrics for PIT before-vs-after audit."""
    k10 = res.get("selector_results", {}).get("K=10", {})
    rules_out: dict[str, dict[str, Any]] = {}
    for rule in AUDIT_RULES:
        if rule not in k10:
            continue
        m = k10[rule]
        c15 = m.get("cost_sweep", {}).get("15bps", {})
        gross = m.get("gross", {})
        rules_out[rule] = {
            "net15_sharpe": c15.get("sharpe"),
            "gross_sharpe": gross.get("sharpe"),
            "net15_cagr": c15.get("cagr"),
            "ff6_alpha_ann": m.get("ff6_alpha_ann"),
            "n_missing_selected_factor_months": m.get("n_missing_selected_factor_months", 0),
        }
    sa = res.get("simpson_dev_ff6_ir_vs_oos_alpha", {})
    ss = res.get("simpson_dev_sharpe_vs_oos_alpha", {})
    snap: dict[str, Any] = {
        "oos_year_start": res.get("oos_year_start"),
        "oos_year_end": res.get("oos_year_end"),
        "n_panel_observations": res.get("n_panel_observations"),
        "simpson_alpha": {
            "pooled_spearman_rho": sa.get("pooled_spearman_rho"),
            "weighted_within_spearman_rho": sa.get("weighted_within_spearman_rho"),
            "within_cov": sa.get("within_cov"),
            "between_cov": sa.get("between_cov"),
            "cb_attenuation_threshold": sa.get("cb_attenuation_threshold"),
        },
        "simpson_sharpe": {
            "pooled_spearman_rho": ss.get("pooled_spearman_rho"),
            "weighted_within_spearman_rho": ss.get("weighted_within_spearman_rho"),
            "within_cov": ss.get("within_cov"),
            "between_cov": ss.get("between_cov"),
        },
        "k10_rules": rules_out,
    }
    if "n_unpublished_factor_years_removed" in res:
        snap["n_unpublished_factor_years_removed"] = res["n_unpublished_factor_years_removed"]
    return snap


def _extract_full_snapshot(results_doc: dict[str, Any]) -> dict[str, Any]:
    """Extract comparable snapshot for all 2A, 2B, and 2C designs."""
    out: dict[str, Any] = {"universes": {}, "design_2c_pitch_vs_live": {}}
    for univ, designs in results_doc.get("universes", {}).items():
        out["universes"][univ] = {
            des: _extract_design_snapshot(res) for des, res in designs.items()
        }
    for key, res in results_doc.get("design_2c_pitch_vs_live", {}).items():
        out["design_2c_pitch_vs_live"][key] = _extract_design_snapshot(res)
    return out


def _safe_diff(post_v: Any, pre_v: Any) -> float | None:
    if isinstance(post_v, (int, float)) and isinstance(pre_v, (int, float)):
        if math.isfinite(float(post_v)) and math.isfinite(float(pre_v)):
            return round(float(post_v) - float(pre_v), 6)
    return None


def _compute_pit_diff(pre_snap: dict[str, Any], post_snap: dict[str, Any]) -> dict[str, Any]:
    """Compute exact post_fix - pre_fix deltas for every matched design and rule."""

    def _diff_design(pre_d: dict[str, Any], post_d: dict[str, Any]) -> dict[str, Any]:
        rule_deltas: dict[str, dict[str, Any]] = {}
        for rule, post_m in post_d.get("k10_rules", {}).items():
            pre_m = pre_d.get("k10_rules", {}).get(rule, {})
            rule_deltas[rule] = {
                "pre_net15_sharpe": pre_m.get("net15_sharpe"),
                "post_net15_sharpe": post_m.get("net15_sharpe"),
                "delta_net15_sharpe": _safe_diff(
                    post_m.get("net15_sharpe"), pre_m.get("net15_sharpe")
                ),
                "pre_gross_sharpe": pre_m.get("gross_sharpe"),
                "post_gross_sharpe": post_m.get("gross_sharpe"),
                "delta_gross_sharpe": _safe_diff(
                    post_m.get("gross_sharpe"), pre_m.get("gross_sharpe")
                ),
                "n_missing_selected_factor_months": post_m.get(
                    "n_missing_selected_factor_months", 0
                ),
            }
        out_d: dict[str, Any] = {
            "pre_n_panel_observations": pre_d.get("n_panel_observations"),
            "post_n_panel_observations": post_d.get("n_panel_observations"),
            "delta_n_panel_observations": _safe_diff(
                post_d.get("n_panel_observations"), pre_d.get("n_panel_observations")
            ),
            "simpson_alpha_delta": {
                k: _safe_diff(
                    post_d.get("simpson_alpha", {}).get(k),
                    pre_d.get("simpson_alpha", {}).get(k),
                )
                for k in (
                    "pooled_spearman_rho",
                    "weighted_within_spearman_rho",
                    "within_cov",
                    "between_cov",
                )
            },
            "k10_rule_deltas": rule_deltas,
        }
        if "n_unpublished_factor_years_removed" in post_d:
            out_d["n_unpublished_factor_years_removed"] = post_d[
                "n_unpublished_factor_years_removed"
            ]
        return out_d

    deltas: dict[str, Any] = {"universes": {}, "design_2c_pitch_vs_live": {}}
    for univ, post_designs in post_snap.get("universes", {}).items():
        pre_designs = pre_snap.get("universes", {}).get(univ, {})
        deltas["universes"][univ] = {
            des: _diff_design(pre_designs.get(des, {}), post_d)
            for des, post_d in post_designs.items()
        }
    for key, post_d in post_snap.get("design_2c_pitch_vs_live", {}).items():
        pre_d = pre_snap.get("design_2c_pitch_vs_live", {}).get(key, {})
        deltas["design_2c_pitch_vs_live"][key] = _diff_design(pre_d, post_d)
    return deltas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Block 2 real-market factor backtest.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/block2"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/block2"))
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument(
        "--universes",
        nargs="+",
        default=["liq_nyse20", "vw_force", "original_paper"],
    )
    parser.add_argument("--start-year", type=int, default=1995)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--n-boot", type=int, default=3000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "block2_results.json"
    pit_diff_path = args.out_dir / "pit_audit_diff.json"

    # Capture pre-fix baseline before overwriting block2_results.json
    pre_fix_snapshot: dict[str, Any] | None = None
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if not existing.get("provenance", {}).get("pit_audit_v3", False):
            pre_fix_snapshot = _extract_full_snapshot(existing)
    if pre_fix_snapshot is None and pit_diff_path.exists():
        prev_audit = json.loads(pit_diff_path.read_text())
        if isinstance(prev_audit.get("pre_fix"), dict):
            pre_fix_snapshot = prev_audit["pre_fix"]

    protocol_sha = file_sha256(args.protocol) if args.protocol.exists() else None
    manifest_path = args.out_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None

    all_out: dict[str, Any] = {
        "provenance": {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": protocol_sha,
            "pit_audit_v3": True,
            "v4_unbundled_and_cost_audit": True,
            "pit_fixes": [
                "P0.1_removed_future_12m_oos_completeness_filter",
                "P0.2_strict_post_publication_design_2c_pub_y_lt_yr",
            ],
            "data_manifest": manifest,
        },
        "universes": {},
        "pit_pub_filtered_sensitivity": {},
    }

    loaded_cache: dict[str, tuple[Any, Any, Any]] = {}
    for univ in args.universes:
        print(f"\n[block2] loading universe={univ} ...", flush=True)
        factors_df, ff6_df, signal_doc_u = load_block2_datasets(args.data_dir, universe=univ)
        loaded_cache[univ] = (factors_df, ff6_df, signal_doc_u)
        univ_res: dict[str, Any] = {}

        for design in ("2A_natural_vintage", "2B_multi_lookback"):
            res = run_block2_backtest(
                factors_df,
                ff6_df,
                signal_doc=signal_doc_u,
                design=design,
                pub_date_filter=False,
                start_oos_year=args.start_year,
                end_oos_year=args.end_year,
                k_values=(5, 10, 15),
                n_boot=args.n_boot,
            )
            univ_res[design] = res

            sa = res["simpson_dev_ff6_ir_vs_oos_alpha"]
            ss = res["simpson_dev_sharpe_vs_oos_alpha"]
            print(
                f"  [{univ} | {design}] ({res['oos_year_start']}-{res['oos_year_end']}, "
                f"N_obs={res['n_panel_observations']:,}) in {res['elapsed_seconds']}s"
            )
            print(
                f"    DEV_FF6_IR->OOS_Alpha: pooled_rho={sa['pooled_spearman_rho']:+.3f}, "
                f"within_rho={sa['weighted_within_spearman_rho']:+.3f}, "
                f"reversal={sa['sign_reversal']}"
            )
            print(
                f"    DEV_Sharpe->OOS_Alpha: pooled_rho={ss['pooled_spearman_rho']:+.3f}, "
                f"within_rho={ss['weighted_within_spearman_rho']:+.3f}, "
                f"reversal={ss['sign_reversal']}"
            )
            for k_lbl in ("K=10", "K=15"):
                kr = res["selector_results"][k_lbl]
                nb = kr["naive_pooled_bmc"]
                pf = kr["proposed_full"]
                eq = kr["equal_all"]
                cs = kr["causal_shrinkage_res"]
                hb = kr["hier_bayes_res"]
                lw = kr["_tests"]["ledoit_wolf_proposed_vs_naive_pooled_bmc"]
                print(
                    f"    {k_lbl} Net@15bps SR | "
                    f"equal={eq['cost_sweep']['15bps']['sharpe']:.2f} | "
                    f"naive_alpha={nb['cost_sweep']['15bps']['sharpe']:.2f} "
                    f"(Neff_oos={nb['mean_n_eff_bets_oos']:.1f}) | "
                    f"proposed={pf['cost_sweep']['15bps']['sharpe']:.2f} "
                    f"(Neff_oos={pf['mean_n_eff_bets_oos']:.1f}, "
                    f"ENB={pf['mean_meucci_enb_oos']:.1f}, LW_p={lw['p_value']:.4f}) | "
                    f"shrink_res={cs['cost_sweep']['15bps']['sharpe']:.2f} "
                    f"(lam={cs['mean_lambda']:.2f}) | "
                    f"hb_res={hb['cost_sweep']['15bps']['sharpe']:.2f}"
                )

        all_out["universes"][univ] = univ_res

    # PIT publication-date-filtered sensitivity (pub_y < yr) for liq_nyse20 & vw_force (2A & 2B)
    print(
        "\n[block2] running PIT publication-date-filtered sensitivity (pub_y < yr) ...",
        flush=True,
    )
    for univ in ("liq_nyse20", "vw_force"):
        if univ in loaded_cache:
            factors_df, ff6_df, signal_doc_u = loaded_cache[univ]
        else:
            factors_df, ff6_df, signal_doc_u = load_block2_datasets(args.data_dir, universe=univ)
            loaded_cache[univ] = (factors_df, ff6_df, signal_doc_u)
        pit_u_res: dict[str, Any] = {}
        for design in ("2A_natural_vintage", "2B_multi_lookback"):
            res_pit = run_block2_backtest(
                factors_df,
                ff6_df,
                signal_doc=signal_doc_u,
                design=design,
                pub_date_filter=True,
                start_oos_year=args.start_year,
                end_oos_year=args.end_year,
                k_values=(5, 10, 15),
                n_boot=args.n_boot,
            )
            pit_u_res[design] = res_pit
            k10 = res_pit["selector_results"]["K=10"]
            print(
                f"  [PIT pub<yr | {univ} | {design}] N_obs={res_pit['n_panel_observations']:,} | "
                f"equal={k10['equal_all']['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"naive_bmc={k10['naive_pooled_bmc']['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"proposed={k10['proposed_full']['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"shrink_res={k10['causal_shrinkage_res']['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"hb_res={k10['hier_bayes_res']['cost_sweep']['15bps']['sharpe']:.2f}",
                flush=True,
            )
        all_out["pit_pub_filtered_sensitivity"][univ] = pit_u_res

    # Design 2C: Strictly Post-Publication McLean-Pontiff Pitch vs Live Track Record
    print("\n[block2] running Design 2C (strictly post-publication pitch vs live) ...", flush=True)
    if "original_paper" in loaded_cache:
        f_orig, ff6_df, signal_doc = loaded_cache["original_paper"]
    else:
        f_orig, ff6_df, signal_doc = load_block2_datasets(args.data_dir, universe="original_paper")
    design_2c_out: dict[str, Any] = {}
    for exec_univ in ("liq_nyse20", "vw_force"):
        if exec_univ in loaded_cache:
            exec_fac, _, _ = loaded_cache[exec_univ]
        else:
            exec_fac, _, _ = load_block2_datasets(args.data_dir, universe=exec_univ)
        for variant, pitch_df in (
            ("same_exec_universe", None),
            ("pitch_original_paper_vs_live_exec", f_orig),
        ):
            key = f"{exec_univ}__{variant}"
            res2c = run_block2_pitch_vs_live(
                exec_fac,
                ff6_df,
                signal_doc,
                pitch_factors_df=pitch_df,
                design_label=f"2C_{variant}",
                start_oos_year=max(2000, args.start_year),
                end_oos_year=args.end_year,
                k_values=(5, 10, 15),
                n_boot=args.n_boot,
            )
            design_2c_out[key] = res2c
            sa = res2c["simpson_dev_ff6_ir_vs_oos_alpha"]
            k10 = res2c["selector_results"]["K=10"]
            nb = k10["naive_pooled_bmc"]
            pf = k10["proposed_full"]
            ab = k10["ablation_use_bmc"]
            cs = k10["causal_shrinkage_res"]
            hb = k10["hier_bayes_res"]
            print(
                f"  [2C {key}] unpub_rm={res2c['n_unpublished_factor_years_removed']} | "
                f"C_B={sa['between_cov']:+.5f} | "
                f"Net15 SR: equal={k10['equal_all']['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"naive_alpha={nb['cost_sweep']['15bps']['sharpe']:.2f} "
                f"(PitchWt={nb['mean_cohort_weights']['new_pitch_insample']:.0%}) | "
                f"proposed={pf['cost_sweep']['15bps']['sharpe']:.2f} "
                f"(PitchWt={pf['mean_cohort_weights']['new_pitch_insample']:.0%}) | "
                f"ablation_bmc={ab['cost_sweep']['15bps']['sharpe']:.2f} | "
                f"shrink_res={cs['cost_sweep']['15bps']['sharpe']:.2f} "
                f"(lam={cs['mean_lambda']:.2f}) | "
                f"hb_res={hb['cost_sweep']['15bps']['sharpe']:.2f}",
                flush=True,
            )
    all_out["design_2c_pitch_vs_live"] = design_2c_out

    # If no pre-fix receipt was present on disk, synthesize legacy strict_pit=False baseline
    if pre_fix_snapshot is None:
        print("\n[block2] computing legacy strict_pit=False baseline for PIT audit ...", flush=True)
        legacy_doc: dict[str, Any] = {"universes": {}, "design_2c_pitch_vs_live": {}}
        for univ in ("liq_nyse20", "vw_force"):
            fac_u, ff6_u, sdoc_u = loaded_cache[univ]
            legacy_doc["universes"][univ] = {
                des: run_block2_backtest(
                    fac_u,
                    ff6_u,
                    signal_doc=sdoc_u,
                    design=des,
                    strict_pit=False,
                    start_oos_year=args.start_year,
                    end_oos_year=args.end_year,
                    k_values=(10,),
                    n_boot=200,
                )
                for des in ("2A_natural_vintage", "2B_multi_lookback")
            }
            for variant, pitch_df in (
                ("same_exec_universe", None),
                ("pitch_original_paper_vs_live_exec", f_orig),
            ):
                key = f"{univ}__{variant}"
                legacy_doc["design_2c_pitch_vs_live"][key] = run_block2_pitch_vs_live(
                    fac_u,
                    ff6_u,
                    signal_doc,
                    pitch_factors_df=pitch_df,
                    design_label=f"2C_{variant}",
                    strict_pit=False,
                    start_oos_year=max(2000, args.start_year),
                    end_oos_year=args.end_year,
                    k_values=(10,),
                    n_boot=200,
                )
        pre_fix_snapshot = _extract_full_snapshot(legacy_doc)

    post_fix_snapshot = _extract_full_snapshot(all_out)
    pit_deltas = (
        _compute_pit_diff(pre_fix_snapshot, post_fix_snapshot)
        if pre_fix_snapshot is not None
        else None
    )
    pit_audit_doc: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "pit_fixes_applied": [
            "P0.1: Removed future 12-month OOS completeness filter from Jan 1 eligibility; "
            "replaced with pre-rebalance history + prior-month liveness + pro-rata OOS fallback.",
            "P0.2: Enforced strictly post-publication Design 2C cohorts: "
            "new_pitch_insample requires (yr - 5 <= pub_y < yr) and (s_end < yr); "
            "postpub_live requires (pub_y <= yr - 6) evaluated on (pub_y < year < yr).",
        ],
        "pre_fix": pre_fix_snapshot,
        "post_fix": post_fix_snapshot,
        "deltas": pit_deltas,
    }
    all_out["pit_audit_diff"] = pit_deltas

    out_path.write_text(json.dumps(all_out, separators=(",", ":"), ensure_ascii=False))
    print(f"\n[block2] saved complete economic replication to {out_path}", flush=True)

    pit_diff_path.write_text(json.dumps(pit_audit_doc, indent=2, ensure_ascii=False))
    print(f"[block2] saved exact before-vs-after PIT audit diff to {pit_diff_path}", flush=True)


if __name__ == "__main__":
    main()
