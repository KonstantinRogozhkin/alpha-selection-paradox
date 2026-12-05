#!/usr/bin/env python3
"""Download public Block 2 datasets (Open Source Asset Pricing 2026.10 + Kenneth French).

Downloads strictly open, no-account-required academic factor datasets and writes a
cryptographic provenance manifest (SHA-256 + timestamp + source URLs) prior to any
out-of-sample evaluation.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from alpha_selection.block1_numerai import file_sha256

PUBLIC_SOURCES: dict[str, dict[str, str]] = {
    "SignalDoc.csv": {
        "url": "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/SignalDoc.csv",
        "provider": "Open Source Asset Pricing (Chen & Zimmermann, Release 2026.10)",
    },
    "PredictorLSretWide.parquet": {
        "url": (
            "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
            "Portfolios/Full%20Sets%20OP/PredictorLSretWide.parquet"
        ),
        "provider": "Open Source Asset Pricing (Original Paper Long-Short Returns)",
    },
    "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet": {
        "url": (
            "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
            "Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"
        ),
        "provider": "Open Source Asset Pricing (Liquid Screen: ME > NYSE 20th pct)",
    },
    "PredictorAltPorts_LiqScreen_VWforce.parquet": {
        "url": (
            "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
            "Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_VWforce.parquet"
        ),
        "provider": "Open Source Asset Pricing (Value-Weighted All Predictors)",
    },
    "F-F_Research_Data_5_Factors_2x3_CSV.zip": {
        "url": (
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Research_Data_5_Factors_2x3_CSV.zip"
        ),
        "provider": "Kenneth R. French Data Library (Fama-French 5 Factors)",
    },
    "F-F_Momentum_Factor_CSV.zip": {
        "url": (
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Momentum_Factor_CSV.zip"
        ),
        "provider": "Kenneth R. French Data Library (Momentum Factor UMD)",
    },
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "alpha-selection-paradox-research/0.1"}
    )
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public Block 2 market factor datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/block2"))
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("results/block2/data_manifest.json"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)

    records: dict[str, dict[str, object]] = {}
    for filename, meta in PUBLIC_SOURCES.items():
        dest = args.data_dir / filename
        print(f"[fetch] {filename} ...", flush=True)
        download_file(meta["url"], dest, force=args.force)
        sha = file_sha256(dest)
        size = dest.stat().st_size
        records[filename] = {
            "provider": meta["provider"],
            "url": meta["url"],
            "size_bytes": size,
            "sha256": sha,
        }
        print(f"[fetch] OK {filename} ({size / 1e6:.2f} MB, sha256={sha[:16]}...)", flush=True)

    manifest = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "data_dir": str(args.data_dir),
        "files": records,
    }
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[fetch] wrote manifest to {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
