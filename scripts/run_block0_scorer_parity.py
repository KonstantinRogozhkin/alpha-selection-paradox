#!/usr/bin/env python3
"""Block 0 (E01): Formal Scorer Parity Verification against official numerai-tools.

Verifies exact mathematical equivalence between our open-source ``alpha_selection.metrics``
implementation of ``numerai_corr`` and ``correlation_contribution`` (BMC) and the
official ``numerai_tools.scoring`` package across real Numerai v6.0 validation eras
and 50 diverse benchmark-perturbed candidate predictions.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numerai_tools import scoring as nt_scoring

from alpha_selection.metrics import per_era_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify exact parity with numerai-tools scoring.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("NUMERAI_DATA_DIR", "data/numerai")),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/block0_scorer_parity.json"),
    )
    parser.add_argument("--n-models", type=int, default=50)
    parser.add_argument("--n-eras", type=int, default=52)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    va = pd.read_parquet(args.data_dir / "validation.parquet", columns=["date", "target"])
    bm = pd.read_parquet(
        args.data_dir / "validation_benchmark_models.parquet",
        columns=["date", "lgbm_jupiter_60"],
    )
    valid = va["target"].notna() & bm["lgbm_jupiter_60"].notna()
    va = va.loc[valid].reset_index(drop=True)
    bm = bm.loc[valid].reset_index(drop=True)
    va["bm"] = bm["lgbm_jupiter_60"].to_numpy(dtype=np.float64)

    all_eras = sorted(va["date"].astype(str).unique().tolist())
    test_eras = all_eras[-args.n_eras :]
    sub = va.loc[va["date"].astype(str).isin(test_eras)].reset_index(drop=True)
    sub["target"] = sub["target"].astype(np.float64)

    rng = np.random.default_rng(args.seed)
    # Create n_models diverse candidate predictions spanning benchmark correlations [0.1, 0.99]
    n_rows = len(sub)
    bm_vec = sub["bm"].to_numpy(dtype=np.float64)
    bm_z = (bm_vec - bm_vec.mean()) / (bm_vec.std() + 1e-12)
    tgt_vec = sub["target"].to_numpy(dtype=np.float64)
    tgt_z = (tgt_vec - tgt_vec.mean()) / (tgt_vec.std() + 1e-12)

    alphas = np.linspace(0.10, 0.98, args.n_models)
    preds_dict: dict[str, np.ndarray] = {}
    for i, a in enumerate(alphas):
        noise = rng.standard_normal(n_rows)
        # Weak true signal + controlled benchmark exposure + orthogonal noise
        sig = 0.04 * (i % 5 - 2) * tgt_z
        preds_dict[f"cand_{i:02d}"] = a * bm_z + np.sqrt(max(1.0 - a**2, 1e-4)) * noise + sig
    preds_df = pd.DataFrame(preds_dict)

    ours = per_era_scores(preds_df, sub["target"], sub["bm"], sub["date"].astype(str))
    df_oc = ours["corr"].sort_index()
    df_ob = ours["bmc"].sort_index()

    per_era_nt_c: dict[str, pd.Series] = {}
    per_era_nt_b: dict[str, pd.Series] = {}
    for era, idx in sub.groupby("date", sort=True).groups.items():
        ix = np.asarray(idx)
        p_e = preds_df.iloc[ix]
        t_e = sub["target"].iloc[ix]
        b_e = sub["bm"].iloc[ix]
        per_era_nt_c[str(era)] = nt_scoring.numerai_corr(p_e, t_e)
        per_era_nt_b[str(era)] = nt_scoring.correlation_contribution(p_e, b_e, t_e)

    df_nc = pd.DataFrame.from_dict(per_era_nt_c, orient="index").sort_index()[df_oc.columns]
    df_nb = pd.DataFrame.from_dict(per_era_nt_b, orient="index").sort_index()[df_ob.columns]

    max_corr_diff = float(np.max(np.abs(df_oc.to_numpy() - df_nc.to_numpy())))
    max_bmc_diff = float(np.max(np.abs(df_ob.to_numpy() - df_nb.to_numpy())))

    ours_corr_means = df_oc.mean(axis=0).to_list()
    nt_corr_means = df_nc.mean(axis=0).to_list()
    ours_bmc_means = df_ob.mean(axis=0).to_list()
    nt_bmc_means = df_nb.mean(axis=0).to_list()

    corr_pearson = float(np.corrcoef(ours_corr_means, nt_corr_means)[0, 1])
    bmc_pearson = float(np.corrcoef(ours_bmc_means, nt_bmc_means)[0, 1])

    receipt = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "numerai_tools_version": importlib.metadata.version("numerai-tools"),
        "n_models_verified": args.n_models,
        "n_validation_eras": len(test_eras),
        "era_start": test_eras[0],
        "era_end": test_eras[-1],
        "n_rows_evaluated": int(n_rows),
        "max_abs_diff_numerai_corr": max_corr_diff,
        "max_abs_diff_bmc": max_bmc_diff,
        "mean_corr_pearson_parity": corr_pearson,
        "mean_bmc_pearson_parity": bmc_pearson,
        "exact_parity_lt_1e12": bool(max_corr_diff < 1e-12 and max_bmc_diff < 1e-12),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
    print(json.dumps(receipt, indent=2))
    if not receipt["exact_parity_lt_1e12"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
