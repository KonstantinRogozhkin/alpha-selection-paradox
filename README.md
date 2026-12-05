# When Better Backtests Pick Worse Models

**Simpson's Paradox, Residual Variance Inflation, and Robust Alpha Selection in Quantitative Finance**

Standalone, fully open and reproducible research codebase and working paper ([`paper/main.pdf`](paper/main.pdf), 24 pages) prepared for **Quantpedia Awards 2027**.

## Overview & Key Findings

Institutional allocators rarely select trading strategies from a single homogeneous backtest. In live capital allocation—comparing external hedge funds with staggered launch dates, freshly published academic anomalies alongside veteran post-publication track records, or legacy models frozen prior to new data onboarding—aligning evaluation windows is often physically impossible.

Specializing two classical statistical identities (the law of total covariance and Gauss–Markov variance inflation) to heterogeneous alpha registries, this study isolates two operational failure modes of naive pooled ranking and evaluates a pre-registered, cohort-calibrated selection framework across two co-equal public empirical pillars:

1. **Mechanistic Formalization — Proposition 1 (Simpson Covariance Decomposition & Boundary Condition):** By the law of total covariance, $\mathrm{Cov}(S, Y) = C_W + C_B$. Negative between-cohort covariance ($C_B < 0$) attenuates or reverses pooled ranking even when metrics are positively predictive inside every cohort; conversely, when $C_B \ge 0$, cross-cohort differentials reflect genuine skill and blind within-cohort standardization discards real alpha.
2. **Mechanistic Formalization — Proposition 2 (Residual Variance Inflation):** Projecting a candidate signal onto a correlated benchmark inflates residual-metric estimation variance by $\mathrm{VIF}(\rho) = (1 - \rho^2)^{-1}$. When $\mathrm{VIF} > 2.5\times$ ($\rho > 0.78$), ranking on unregularized residual alpha IR chases estimation noise relative to raw signal quality.
3. **Primary Real-Market Pillar — Block 2 (31 Years of U.S. Equities, Open Source Asset Pricing Release 2026.10 + Kenneth French FF6, 1995–2025, 372 OOS Months):**
   - **Design 2A (Natural Inception Vintages):** Empirically confirms Proposition 1's $C_B > 0$ boundary condition ($C_B = +7.7\times 10^{-4}$ on `ME > NYSE 20th pct`), showing why blind normalization should not be forced when cohorts share aligned institutional skill.
   - **Design 2B (Multi-Lookback Registry) & All-In Short-Borrow Friction Stress:** Pre-embargo correlation-cluster diversification roughly doubles effective independent bets ($N_{\mathrm{eff}}$: `3.95 -> 6.86` on `ME > NYSE 20th pct`, `5.89 -> 8.08` on `VW-Force`) and cuts maximum drawdowns nearly in half (`-12.2% -> -4.8%/-6.7%` and `-20.5% -> -11.2%`). Layering **0–400 bps/yr** of all-in underlying stock-leg turnover, market impact, and short-side borrow drag on top of 15 bps meta-rebalancing costs yields grounded institutional Net Sharpe ratios of **`0.92–1.12`** (`ME > NYSE 20th pct`) and **`0.81`** (`VW-Force`) at **200 bps/yr** drag (still `+0.52..+0.73` at 400 bps/yr; break-even drag **`657–788 bps/yr`**). Under 200 bps/yr drag, equal-weight `1/N` collapses to Net Sharpe `0.27–0.41` (turning negative above `286–350 bps/yr`), giving `Proposed Full` statistically significant Ledoit–Wolf HAC Sharpe gains over `1/N` (`+0.51`, $p = 0.0104$ on `ME > NYSE 20th pct`; `+0.54`, $p = 0.0114$ on `VW-Force`). Under conservative multi-rule Deflated Sharpe calibration ($\mathrm{DSR}^{\ast}$, $N = 7{,}632$ trials across $212 \times 12 \times 3$ with empirical cross-sectional $\sigma_{\mathrm{SR}} = 0.245\text{--}0.281$), `Proposed Full` reaches `0.815–0.934` (`0.998` for residual-signal) at 0 bps/yr drag and `0.186–0.647` at 200 bps/yr drag versus `0.000` for `1/N`.
   - **Design 2C (McLean–Pontiff Pitch vs. Live Pool, 2000–2025):** Newly published in-sample academic pitches advertise 4.3–5.3× higher development metrics yet deliver 9× lower live value-weighted FF6 alpha (`+0.11%/yr` vs. `+0.93%/yr`, $C_B < 0$), causing naive pooling to dump `51–65%` of capital into unvetted pitches vs. `35–38%` under cohort-calibrated selection; on `ME > NYSE 20th pct`, `Proposed Full` improves Net@15bps Sharpe from `0.69` to `1.00` and slashes MaxDD nearly threefold (`-23.7%` to `-8.6%`).
4. **Controlled Cross-Sectional ML Causal Laboratory — Block 1 (Numerai Public v6.0, 5 Annual Purged Walk-Forward Windows `W1..W5`, 2021–2026, 13-Era Embargo):** Translating tournament metrics to classical equity equivalents (`CORR` = tail-weighted Cross-Sectional IC; `BMC` = Benchmark-Orthogonal Incremental IC), staggered multi-vintage pooling (`1A`) triggers an aggregate 5-year covariance reversal ($C_W = +1.92\times 10^{-6}$ vs. $C_B = -2.10\times 10^{-6}$; full sign reversal in `W5`: pooled $\rho = -0.140$ vs. within $\rho_W = +0.126$), turning naive pooled incremental-IC selection negative over 5 years (`-0.00042` at $K=5$, `-0.00127` at $K=10$), while cohort-calibrated selectors earn `+0.00148` to `+0.00272` (BMC Sharpe `+1.41` to `+2.71`). Holding all models and OOS windows fixed while aligning development windows (`1B`) causally eliminates all reversals (`0/5`), isolating cross-cohort staggering as the root cause.
5. **Technical Scorer Audit — Block 0:** Exact IEEE-754 machine-epsilon parity against official `numerai-tools` v0.7.2 across 50 models × 52 validation eras (364,140 rows): $\max|\Delta\mathrm{CORR}| = 2.78 \times 10^{-16}$, $\max|\Delta\mathrm{BMC}| = 9.02 \times 10^{-17}$, $r = 1.000$.

## Key Visuals

### 1. Cross-Cohort Simpson Reversal Across Both Domains
![Cross-Cohort Simpson Mechanism in Controlled ML and Real-Market Pitch-vs-Live Equities](paper/figures/fig1_simpson_mechanism.png)

### 2. Real-Market U.S. Equity Replication & All-In Short-Borrow Friction Stress (0–400 bps/yr)
![Real-Market U.S. Equities Cumulative Wealth and Short-Borrow Implementation Stress](paper/figures/fig3_block2_real_market.png)

## Repository Layout

- [`paper/main.pdf`](paper/main.pdf) — Complete 24-page working paper (LaTeX source in [`paper/main.tex`](paper/main.tex), bibliography in [`paper/references.bib`](paper/references.bib)).
- [`paper/figures/`](paper/figures/) & [`paper/tables/`](paper/tables/) — Vector PDF/PNG figures and LaTeX `booktabs` tables generated strictly from verified JSON receipts.
- [`PROTOCOL.md`](PROTOCOL.md) — Pre-registered hypotheses (`H1–H5`), SHA-256 dataset checksums, embargo contracts, and 12-rule ablation matrix (`SHA-256: 336d21117925609cb76f7b663d6c19d1865d8096a0ba86bd7152b19cc7f7d13a`).
- [`src/alpha_selection/`](src/alpha_selection/) — Open-source metrics, statistics, selection rules, deterministic model grid, Block 1 walk-forward engine, and Block 2 real-market factor backtester.
- [`results/`](results/) — Compact verified JSON receipts for Block 0, Block 1 (`W1..W5`), and Block 2 (`2A/2B/2C`) so every figure, table, and audit check can be regenerated in seconds.
- [`tests/`](tests/) — Unit and contract tests verifying exact scorer parity, zero temporal leakage, exact covariance identity, implementation friction stress, conservative `DSR*`, and end-to-end pipelines.

## Reproducibility Quickstart

```bash
# 1. Install locked Python environment and verify all 14 unit/contract tests + lint
make sync
make check

# 2. Regenerate all figures & LaTeX tables from included verified JSON receipts (~3s)
uv run python scripts/generate_paper_assets.py
uv run python scripts/audit_paper_integrity.py --require-full-block1

# 3. Full end-to-end re-execution from public downloads (optional)
make fetch-block2     # Downloads OpenSourceAP 2026.10 & Kenneth French FF6 (~60 MB)
make run-block2       # Reproduces Block 2 (2A, 2B, 2C, 1995-2025)
# For Block 1, place public Numerai v6.0 parquet files in data/numerai/ then run:
make protocol-hash    # Verifies exact SHA-256 checksums of Numerai v6.0 files
make run-block1       # Reproduces Block 1 purged walk-forward (W1..W5)
```

## License

Released under the [MIT License](LICENSE).
