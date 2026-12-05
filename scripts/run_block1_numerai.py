#!/usr/bin/env python3
"""CLI entrypoint for Block 1 (Controlled Multi-Cohort Numerai v6.0 Experiment)."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from alpha_selection.block1_numerai import (
    file_sha256,
    run_block1_from_disk,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Block 1 Numerai controlled walk-forward experiment."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/block1"))
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument("--windows", nargs="*", default=None, help="Optional subset e.g. W1 W5")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--era-stride", type=int, default=1, help="Subsample training eras (1=all; 4=fast smoke)"
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional row cap per cohort for smoke testing",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing per-window JSON checkpoints in out-dir",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha = file_sha256(args.protocol) if args.protocol.exists() else None

    stride = args.era_stride
    max_rows = args.max_train_rows
    if args.mode == "smoke" and stride == 1 and max_rows is None:
        # Intact cross-sectional era striding (every 4th training era) for fast smoke checks
        stride = 4

    print(
        f"[block1] streaming public Numerai v6.0 from {args.data_dir} "
        f"(mode={args.mode}, train_era_stride={stride}, max_train_rows={max_rows})...",
        flush=True,
    )

    result = run_block1_from_disk(
        args.data_dir,
        mode=args.mode,
        windows_to_run=tuple(args.windows) if args.windows else None,
        n_jobs=args.n_jobs,
        n_boot=500 if args.mode == "smoke" else args.n_boot,
        train_era_stride=stride,
        max_train_rows=max_rows,
        checkpoint_dir=args.out_dir,
        resume=args.resume,
    )
    result["provenance"] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "dataset": "numerai-public-v6.0",
        "era_stride": stride,
        "max_train_rows": max_rows,
    }

    out_file = args.out_dir / f"block1_{args.mode}_results.json"
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[block1] wrote {out_file} in {result['elapsed_seconds']}s.", flush=True)

    # Print concise summary table to stdout
    for wid, wdata in result["windows"].items():
        hdr = f"{wdata['oos_start']} -> {wdata['oos_end']}, {wdata['n_oos_eras']} eras"
        print(f"\n=== Window {wid} ({hdr}) ===")
        for dname, ddata in wdata["designs"].items():
            sb = ddata["simpson_dev_bmc_vs_oos_bmc"]
            sc = ddata["simpson_dev_corr_vs_oos_bmc"]
            print(
                f"  [{dname}] DEV_BMC->OOS_BMC: pooled_rho={sb['pooled_spearman_rho']:+.3f}, "
                f"within_rho={sb['weighted_within_spearman_rho']:+.3f}, "
                f"reversal={sb['sign_reversal']}"
            )
            print(
                f"  [{dname}] DEV_CORR->OOS_BMC: pooled_rho={sc['pooled_spearman_rho']:+.3f}, "
                f"within_rho={sc['weighted_within_spearman_rho']:+.3f}, "
                f"reversal={sc['sign_reversal']}"
            )
            for k_label, k_res in ddata["selector_results"].items():
                nb = k_res["naive_pooled_bmc"]["ensemble_oos_bmc_mean"]
                nc = k_res["naive_pooled_corr"]["ensemble_oos_bmc_mean"]
                pf = k_res["proposed_full"]["ensemble_oos_bmc_mean"]
                neff_nb = k_res["naive_pooled_bmc"]["diversification"]["n_eff_bets"]
                neff_pf = k_res["proposed_full"]["diversification"]["n_eff_bets"]
                print(
                    f"    {k_label}: naive_bmc={nb:+.5f} (Neff={neff_nb:.2f}) | "
                    f"naive_corr={nc:+.5f} | proposed={pf:+.5f} (Neff={neff_pf:.2f})"
                )


if __name__ == "__main__":
    main()
