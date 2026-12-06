# When Better Backtests Pick Worse Models

**Simpson's Paradox, Benchmark-Orthogonal Estimation Risk, and Robust Alpha Selection in Quantitative Finance**

Standalone, fully open and reproducible research codebase and working paper ([`paper/main.pdf`](paper/main.pdf), 27 pages) prepared for **Quantpedia Awards 2027**.

## Overview & Key Findings

Institutional allocators rarely select trading strategies from a single homogeneous backtest. In live capital allocation—comparing external hedge funds with staggered launch dates, freshly published academic anomalies alongside veteran post-publication track records, or legacy models frozen prior to new data onboarding—aligning evaluation windows is often physically impossible.

Specializing classical covariance–variance and regression-asymptotic identities to heterogeneous alpha registries, this paper presents a mechanistic diagnostic and full-ablation empirical study across two co-equal public pillars, audited against a frozen SHA-256 internal protocol (`PROTOCOL.md`):

1. **Proposition 1 (Exact Covariance–Variance Decomposition & Hurdle $C_B^{\star}$):** Combining the laws of total covariance ($\mathrm{Cov}(S, Y) = C_W + C_B$) and total variance ($\mathrm{Var}(S) = V_{S,W} + V_{S,B}$) yields an exact correlation-attenuation threshold $C_B^{\star} = C_W(\sqrt{1 + V_{S,B}/V_{S,W}} - 1) \ge 0$. Pooled ranking degrades whenever $C_B < C_B^{\star}$—including $C_B = 0$ and small positive $C_B$ (as observed in Block 1A `W3`)—whereas blind within-cohort normalization discards genuine skill when $C_B > C_B^{\star}$ (confirmed in Block 2A and Block 1B). Because $C_B$ is unobservable ex-ante at allocation date $t$, we test a post-audit strictly causal ex-ante gate evaluating expanding lagged $\hat{C}_{B,<t} < \hat{C}_{B,<t}^{\star}$.
2. **Proposition 2 (Domain Asymmetry of Benchmark-Orthogonal Estimation Risk):** Unnormalized cross-sectional contribution (`BMC` = $\mathrm{Cov}(y, s^{\perp})$) loses finite-sample signal-to-noise proportionally to $\sqrt{1 - \rho^2}$ (mirroring the $(1 - \rho^2)^{-1}$ variance inflation of partial slopes), whereas time-series multi-factor residual IR ($\mathrm{IR}_{\mathrm{FF6}} = \hat{\alpha}/\hat{\sigma}_u$) has asymptotic variance $(1 + \mathrm{SR}_F^2 + \tfrac{1}{2}\mathrm{IR}_{\mathrm{FF6}}^2)/T$ that is **invariant to $R^2$**, decaying against unscaled OOS $\alpha$ only under residual-volatility compression and out-of-sample $\beta$-re-estimation drift. Across all four datasets (including `VW-Force`), this domain asymmetry is confirmed directly: on `VW-Force`, residual `DEV FF6 IR` outperforms raw Sharpe in every $R^2$ tertile (`+0.074 -> +0.126 -> +0.133`), whereas `ME > NYSE20` and `Original Paper` dip in T3 against re-estimated OOS $\alpha$ while staying strong (`+0.113`, `+0.134`) against DEV-$\beta$-hedged OOS $\alpha$.
3. **Primary Real-Market Pillar — Block 2 (31 Years of U.S. Equities, Open Source Asset Pricing Release 2026.10 + Kenneth French FF6, 1995–2025, 372 OOS Months; Universe CSCV PBO `0.174` on `ME > NYSE20`, `0.378` on `VW-Force`):**
   - **Design 2A (Natural Inception Vintages, $C_B > C_B^{\star}$):** Blind normalization in `Proposed Full` (`1.33`) significantly trails `Naive Pooled Raw` (`1.70`, Ledoit–Wolf $p = 0.0020$) on `ME > NYSE20`. The post-audit strictly causal ex-ante gate leaves normalization off in 87–94% of years (`2–4/31`), lifting Net@15bps Sharpe to **`1.55–1.66`** (`ME > NYSE20`) and **`1.07–1.34`** (`VW-Force`).
   - **Design 2B (Multi-Lookback Registry, near-zero $C_B$):** Gains stem primarily from **pre-embargo correlation-cluster diversification (H5)** rather than Simpson correction: clustering roughly doubles $N_{\mathrm{eff}} = (w^{\top} R w)^{-1}$ (`3.95 -> 6.86` on `ME > NYSE20`, `5.89 -> 8.08` on `VW-Force`) and halves max drawdowns (`-12.2% -> -4.8%/-6.7%` and `-20.5% -> -11.2%`), accounting for `+0.40` Sharpe over `No Cluster Cap` on `ME > NYSE20` (`1.32` vs. `0.92`). Meanwhile, the half-sample stability filter (**H4**) adds zero or negative value across ablations.
   - **Design 2C (McLean–Pontiff Pitch vs. Live Pool, 2000–2025; CSCV PBO `0.319–0.393`):** Fresh in-sample pitches advertise 4.3–5.3× higher development metrics yet realize 9× lower live value-weighted FF6 alpha (`+0.11%/yr` vs. `+0.93%/yr`, $C_B < 0 < C_B^{\star}$), steering `51–65%` of naive pooled capital into pitches vs. `35–38%` under cohort calibration. Critically, blind `Proposed Full` **fails** on `VW-Force Orig. Pitch` (`0.55` vs. `0.79` for `Naive Pooled Residual` and `0.75` for `1/N`) and trails `Naive Pooled Raw` (`1.16` vs. `1.00`) on `ME > NYSE20`, driven by raw-Sharpe beta tilt on `VW-Force` and tiny pitch cohorts after 2017 (`SignalDoc.csv` publications end in 2016); switching to `Causal Gate (Res, Ext.)` recovers `VW-Force 2C` to `0.75` (MaxDD `-10.2%`, FF6 IR `0.83`).
   - **Fair Volatility-Matched Implementation Stress, Netting & Conservative $\mathrm{DSR}^{\ast}$:** Auditing `Portfolio Period` in `SignalDoc.csv` shows concentrated Top-10 selectors hold `67.6–87.3%` monthly-rebalanced signals vs. `48.9–49.7%` for $1/N$. Scaling every portfolio to an identical **10% target annualized volatility** across `0–400 bps/yr` risk-normalized drag eliminates leverage-mismatch artifacts: `Proposed Full` vs. $1/N$ Ledoit–Wolf tests are borderline on `ME > NYSE20 2B` (Gross $p = 0.0716$, VM@200 $p = 0.0674$, dropping to $p = 0.1886$ under a 50% $1/N$ netting advantage) and insignificant on `VW-Force` ($p = 0.339\text{--}0.681$). Under conservative multi-rule $\mathrm{DSR}^{\ast}$ ($N = 7{,}632$, empirical $\sigma_{\mathrm{SR}} = 0.245\text{--}0.281$), **no rule clears the 0.95 significance bar after 200 bps/yr drag** (vol-matched `0.630` / `0.394` / `0.136`; raw unscaled `0.186` / `0.238` / `0.001`).
4. **Controlled Cross-Sectional ML Causal Laboratory — Block 1 (Numerai Public v6.0, `W1..W5`, 2021–2026, 13-Era Embargo, `era_stride = 8`; Mean CSCV PBO `0.094` in 1A, `0.134` in 1B):** Staggered pooling (`1A`) confirms all three regimes of Proposition 1 (`W1–W2`: $C_B > C_B^{\star}$; `W3`: $0 < C_B < C_B^{\star}$ variance-driven attenuation; `W5`: exact sign reversal, $1/5$ windows; $W_4$ accounts for 88% of aggregate $C_B$), turning `Naive Pooled Residual` negative over 5 years (`-0.00042` at $K=5$, `-0.00127` at $K=10$). Aligning DEV windows (`1B`) causally eliminates all reversals (`0/5`). Honest ablations show `Naive Pooled Raw` (`+2.14` at $K=5$, `+1.15` at $K=10$) outperforms blind `Proposed Full` (`+1.41` / `+0.89`), while cohort calibration recovers residual-BMC selection cleanly (`+1.41` to `+1.72`, cutting $W_4$ tail loss $5\times\text{--}22\times$).
5. **Technical Scorer Audit — Block 0:** Exact IEEE-754 parity against `numerai-tools` v0.7.2 across 50 models × 52 eras (364,140 rows): $\max|\Delta\mathrm{CORR}| = 2.78 \times 10^{-16}$, $\max|\Delta\mathrm{BMC}| = 9.02 \times 10^{-17}$, $r = 1.000$.

## Key Visuals

### 1. Cross-Cohort Simpson Mechanism Across Both Domains
![Cross-Cohort Simpson Mechanism in Controlled ML and Real-Market Pitch-vs-Live Equities](paper/figures/fig1_simpson_mechanism.png)

### 2. Real-Market U.S. Equities & Volatility-Matched Implementation Stress (10% Target Vol, 0–400 bps/yr)
![Real-Market U.S. Equities Cumulative Wealth and Volatility-Matched Implementation Stress](paper/figures/fig3_block2_real_market.png)

### 3. Proposition 2 Domain Asymmetry Across All Three Equity Universes & Effective Diversity ($N_{\mathrm{eff}}$)
![Proposition 2 Domain Asymmetry and Effective Diversity](paper/figures/fig4_prop2_vif_and_neff.png)

## Repository Layout

- [`paper/main.pdf`](paper/main.pdf) — Complete 27-page working paper (LaTeX source in [`paper/main.tex`](paper/main.tex), bibliography in [`paper/references.bib`](paper/references.bib)).
- [`paper/figures/`](paper/figures/) & [`paper/tables/`](paper/tables/) — Vector PDF/PNG figures and 6 LaTeX `booktabs` tables generated strictly from verified JSON receipts.
- [`PROTOCOL.md`](PROTOCOL.md) — Frozen internal research protocol (`H1–H5`, SHA-256 dataset checksums, embargo contracts, and 12-rule ablation matrix; `SHA-256: 336d21117925609cb76f7b663d6c19d1865d8096a0ba86bd7152b19cc7f7d13a`).
- [`src/alpha_selection/`](src/alpha_selection/) — Open-source metrics, statistics, selection rules, deterministic model grid, Block 1 walk-forward engine, and Block 2 real-market factor backtester.
- [`results/`](results/) — Compact verified JSON receipts for Block 0, Block 1 (`W1..W5`), and Block 2 (`2A/2B/2C` + post-audit causal gate + vol-matched stress).
- [`tests/`](tests/) — 15 unit and contract tests verifying exact scorer parity, zero temporal leakage, exact covariance–variance identities (including $C_B = 0, V_{S,B} > 0$), vol-matched stress, and end-to-end pipelines.

## Reproducibility Quickstart

```bash
# 1. Install locked Python environment and verify all 15 unit/contract tests + lint
make sync
make check

# 2. Regenerate all figures & LaTeX tables from included verified JSON receipts (~3s)
uv run python scripts/generate_paper_assets.py
uv run python scripts/audit_paper_integrity.py --require-full-block1

# 3. Full end-to-end re-execution from public downloads (optional)
make fetch-block2     # Downloads OpenSourceAP 2026.10 & Kenneth French FF6 (~60 MB)
make run-block2       # Reproduces Block 2 (2A, 2B, 2C, causal gate, vol-matched stress)
# For Block 1, place public Numerai v6.0 parquet files in data/numerai/ then run:
make protocol-hash    # Verifies exact SHA-256 checksums of Numerai v6.0 files
make run-block1       # Reproduces Block 1 purged walk-forward (W1..W5, era_stride=8)
```

## License

Released under the [MIT License](LICENSE).
