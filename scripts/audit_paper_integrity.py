#!/usr/bin/env python3
"""Independent Privacy, Secret-Hygiene, and Reproducibility Audit.

Verifies:
1. Zero local workstation paths, API secrets, tokens, or private keys appear anywhere
   in tracked source, scripts, tests, protocol, receipts, or LaTeX manuscript files.
2. Every LaTeX table and vector figure referenced in ``paper/main.tex`` exists on disk
   and zero unresolved draft placeholders remain.
3. Frozen ``PROTOCOL.md`` SHA-256 checksum matches verified Block 1 and Block 2 receipts.
4. Block 0 scorer parity receipt passes machine-epsilon (< 1e-12) checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"/Users/[A-Za-z0-9._-]+", "macOS local home path"),
    (r"/home/[A-Za-z0-9._-]+", "Linux local home path"),
    (r"C:\\Users\\[A-Za-z0-9._-]+", "Windows local home path"),
    (r"sk-[A-Za-z0-9]{20,}", "Potential API secret key"),
    (r"gh[pousr]_[A-Za-z0-9]{20,}", "Potential GitHub token"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "Private cryptographic key"),
)

SCAN_EXTENSIONS = {".py", ".tex", ".bib", ".md", ".toml", ".yml", ".yaml", ".json"}
EXEMPT_RELATIVE_PATHS = {
    "scripts/audit_paper_integrity.py",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit privacy hygiene and receipt provenance.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--require-full-block1", action="store_true")
    args = parser.parse_args()

    root = args.repo_root.resolve()
    violations: list[str] = []

    patterns: list[tuple[str, str]] = list(FORBIDDEN_PATTERNS)
    extra_regex = os.environ.get("AUDIT_FORBIDDEN_REGEX", "").strip()
    if extra_regex:
        patterns.append((extra_regex, "Custom AUDIT_FORBIDDEN_REGEX guard"))

    # 1. Scan tracked / publishable files + canonical receipts for forbidden strings
    scan_dirs = ["src", "scripts", "tests", "paper"]
    scan_files = [
        root / "README.md",
        root / "PROTOCOL.md",
        root / "PROTOCOL_ADDENDUM.md",
        root / "Makefile",
        root / "pyproject.toml",
        root / "results/block0_scorer_parity.json",
        root / "results/block1/full/block1_full_results.json",
        root / "results/block1/full/block1_v3_diagnostics.json",
        root / "results/block1/full/block1_v4_all_windows_high_rho.json",
        root / "results/block2/data_manifest.json",
        root / "results/block2/block2_results.json",
        root / "results/block2/pit_audit_diff.json",
        root / "results/monte_carlo_validation.json",
    ]
    for sd in scan_dirs:
        p = root / sd
        if p.exists():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix in SCAN_EXTENSIONS:
                    scan_files.append(fp)

    for fp in scan_files:
        if not fp.exists():
            continue
        rel = fp.relative_to(root).as_posix()
        if rel in EXEMPT_RELATIVE_PATHS:
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                violations.append(f"[HYGIENE] {rel}: matched forbidden pattern {pat!r} ({desc})")

    # 2. Verify PROTOCOL.md hash matches Block 2 and Block 1 receipts
    proto_path = root / "PROTOCOL.md"
    proto_sha = sha256_file(proto_path)

    b0_path = root / "results/block0_scorer_parity.json"
    if not b0_path.exists():
        violations.append("[MISSING] results/block0_scorer_parity.json")
    else:
        b0 = json.loads(b0_path.read_text())
        if not b0.get("exact_parity_lt_1e12", False):
            violations.append("[PARITY] Block 0 parity receipt failed (< 1e-12 check).")

    b2_path = root / "results/block2/block2_results.json"
    if not b2_path.exists():
        violations.append("[MISSING] results/block2/block2_results.json")
    else:
        b2 = json.loads(b2_path.read_text())
        b2_sha = b2.get("provenance", {}).get("protocol_sha256")
        if b2_sha != proto_sha:
            violations.append(
                f"[HASH] Block 2 protocol_sha256 ({b2_sha}) != PROTOCOL.md ({proto_sha})"
            )

    b1_full = root / "results/block1/full/block1_full_results.json"
    if b1_full.exists():
        b1 = json.loads(b1_full.read_text())
        b1_sha = b1.get("provenance", {}).get("protocol_sha256")
        if b1_sha != proto_sha:
            violations.append(
                f"[HASH] Block 1 protocol_sha256 ({b1_sha}) != PROTOCOL.md ({proto_sha})"
            )
    elif args.require_full_block1:
        violations.append("[MISSING] results/block1/full/block1_full_results.json")

    for extra_rel in (
        "results/block1/full/block1_v3_diagnostics.json",
        "results/block1/full/block1_v4_all_windows_high_rho.json",
        "results/monte_carlo_validation.json",
    ):
        ep = root / extra_rel
        if ep.exists():
            ed = json.loads(ep.read_text())
            e_sha = ed.get("provenance", {}).get("protocol_sha256")
            if e_sha != proto_sha:
                violations.append(
                    f"[HASH] {extra_rel} protocol_sha256 ({e_sha}) != PROTOCOL.md ({proto_sha})"
                )
        elif args.require_full_block1:
            violations.append(f"[MISSING] {extra_rel}")

    pit_path = root / "results/block2/pit_audit_diff.json"
    if not pit_path.exists():
        violations.append("[MISSING] results/block2/pit_audit_diff.json")

    # 3. Verify all \input, \includegraphics targets, and zero placeholders in EN & RU TeX
    for tex_name in ("paper/main.tex", "paper/main_ru.tex"):
        tex_path = root / tex_name
        if tex_path.exists():
            tex_text = tex_path.read_text(encoding="utf-8")
            if "PLACEHOLDER" in tex_text:
                violations.append(f"[TEX] Unresolved PLACEHOLDER found in {tex_name}")
            for m in re.finditer(r"\\input\{([^}]+)\}", tex_text):
                rel_t = m.group(1)
                cand = root / "paper" / (rel_t if rel_t.endswith(".tex") else f"{rel_t}.tex")
                if not cand.exists():
                    violations.append(
                        f"[TEX] Missing \\input target in {tex_name}: {cand.relative_to(root)}"
                    )
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text):
                rel_f = m.group(1)
                cand = root / "paper" / rel_f
                if not cand.exists() and not (root / "paper" / f"{rel_f}.pdf").exists():
                    violations.append(f"[TEX] Missing figure target in {tex_name}: {rel_f}")

    report = {
        "protocol_sha256": proto_sha,
        "files_scanned": len(scan_files),
        "violations_count": len(violations),
        "violations": violations,
        "passed": len(violations) == 0,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
