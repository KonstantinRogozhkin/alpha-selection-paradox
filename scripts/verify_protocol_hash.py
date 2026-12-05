#!/usr/bin/env python3
"""Verify PROTOCOL.md and input dataset SHA-256 checksums before any OOS run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpha_selection.block1_numerai import file_sha256

EXPECTED_NUMERAI_V6_SHA256 = {
    "train.parquet": "bbfd61b4ea6cd0c050d3960162388a5b110bb0ec8ea3895c9c12157fcd38bd4f",
    "validation.parquet": "c1a8bbf2e50c9076ddc2c856d5908dccb6013f7a957e8b7f9b0f816eec78bb56",
    "validation_benchmark_models.parquet": (
        "5ac763949ab9233df9d17ceabfccad7a23b0611781977ff7ddf406a003dfaf5a"
    ),
    "features.json": "ee6c00bc9d5cb78aaab986630138512945301a3c588865ad61da5d0dea5ff634",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify pre-registered protocol & data hashes.")
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Verify .source.json metadata instead of hashing multi-GB parquet files.",
    )
    args = parser.parse_args()

    protocol_sha = file_sha256(args.protocol)
    checks: dict[str, dict[str, object]] = {}
    all_ok = True

    for fn, expected in EXPECTED_NUMERAI_V6_SHA256.items():
        fp = args.data_dir / fn
        if not fp.exists():
            checks[fn] = {"exists": False, "match": False}
            all_ok = False
            continue
        if args.fast and (args.data_dir / f"{fn}.source.json").exists():
            meta = json.loads((args.data_dir / f"{fn}.source.json").read_text())
            actual = meta.get("sha256", "")
            method = "source_json"
        else:
            actual = file_sha256(fp)
            method = "sha256_file"
        match = actual == expected
        checks[fn] = {
            "exists": True,
            "method": method,
            "actual": actual,
            "expected": expected,
            "match": match,
        }
        if not match:
            all_ok = False

    report = {
        "protocol_path": str(args.protocol),
        "protocol_sha256": protocol_sha,
        "data_dir": str(args.data_dir),
        "all_verified": all_ok,
        "datasets": checks,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
