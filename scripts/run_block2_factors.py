#!/usr/bin/env python3
"""CLI runner for Block 2: Real-Market Economic Replication (OpenSourceAP 2026.10 + FF6)."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from alpha_selection.block1_numerai import file_sha256
from alpha_selection.block2_factors import (
    load_block2_datasets,
    run_block2_backtest,
    run_block2_pitch_vs_live,
)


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
    protocol_sha = file_sha256(args.protocol) if args.protocol.exists() else None
    manifest_path = args.out_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None

    all_out: dict[str, object] = {
        "provenance": {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": protocol_sha,
            "data_manifest": manifest,
        },
        "universes": {},
    }

    for univ in args.universes:
        print(f"\n[block2] loading universe={univ} ...", flush=True)
        factors_df, ff6_df, signal_doc_u = load_block2_datasets(args.data_dir, universe=univ)
        univ_res: dict[str, object] = {}

        for design in ("2A_natural_vintage", "2B_multi_lookback"):
            res = run_block2_backtest(
                factors_df,
                ff6_df,
                signal_doc=signal_doc_u,
                design=design,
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
                nc = kr["naive_pooled_corr"]
                pf = kr["proposed_full"]
                eq = kr["equal_all"]
                lw = kr["_tests"]["ledoit_wolf_proposed_vs_naive_pooled_bmc"]
                print(
                    f"    {k_lbl} Net@15bps SR | "
                    f"equal={eq['cost_sweep']['15bps']['sharpe']:.2f} | "
                    f"naive_alpha={nb['cost_sweep']['15bps']['sharpe']:.2f} "
                    f"(Neff={nb['mean_n_eff_bets']:.1f}) | "
                    f"naive_sr={nc['cost_sweep']['15bps']['sharpe']:.2f} | "
                    f"proposed={pf['cost_sweep']['15bps']['sharpe']:.2f} "
                    f"(Neff={pf['mean_n_eff_bets']:.1f}, "
                    f"FF6_alpha={pf['ff6_alpha_ann'] * 100:+.2f}%/yr, "
                    f"LW_p={lw['p_value']:.4f})"
                )

        all_out["universes"][univ] = univ_res  # type: ignore[index]

    # Design 2C: McLean-Pontiff In-Sample Pitch vs Live Post-Publication Track Record
    print("\n[block2] running Design 2C (McLean-Pontiff pitch vs live) ...", flush=True)
    f_orig, ff6_df, signal_doc = load_block2_datasets(args.data_dir, universe="original_paper")
    design_2c_out: dict[str, object] = {}
    for exec_univ in ("liq_nyse20", "vw_force"):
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
            print(
                f"  [2C {key}] C_B={sa['between_cov']:+.5f} | "
                f"Net15 SR: naive_alpha={nb['cost_sweep']['15bps']['sharpe']:.2f} "
                f"(PitchWt={nb['mean_cohort_weights']['new_pitch_insample']:.0%}) | "
                f"proposed={pf['cost_sweep']['15bps']['sharpe']:.2f} "
                f"(PitchWt={pf['mean_cohort_weights']['new_pitch_insample']:.0%}) | "
                f"ablation_bmc={ab['cost_sweep']['15bps']['sharpe']:.2f}",
                flush=True,
            )
    all_out["design_2c_pitch_vs_live"] = design_2c_out

    out_path = args.out_dir / "block2_results.json"
    out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False))
    print(f"\n[block2] saved complete economic replication to {out_path}", flush=True)


if __name__ == "__main__":
    main()
