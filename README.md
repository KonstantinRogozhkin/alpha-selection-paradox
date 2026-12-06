# The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Reproducibility: Frozen Protocol + Addendum](https://img.shields.io/badge/Protocol-SHA--256%20Verified-2ca02c.svg)](PROTOCOL.md)

Open-source, fully reproducible research package and 28-page manuscript (**Version 3**, December 2026) accompanying:

> **Konstantin Rogozhkin**, *"The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance"* (December 2026).  
> 📄 **Full Manuscript PDF (EN, 28 pp.):** [`paper/main.pdf`](paper/main.pdf) | 🇷🇺 **Русская версия PDF (RU, 30 pp.):** [`paper/main_ru.pdf`](paper/main_ru.pdf)  
> 🔒 **Frozen Protocol:** [`PROTOCOL.md`](PROTOCOL.md) | 🧾 **Deviation Register & Confirmatory/Exploratory Ledger:** [`PROTOCOL_ADDENDUM.md`](PROTOCOL_ADDENDUM.md)

Every figure (`paper/figures/`), LaTeX table (`paper/tables/`), and numerical claim in the manuscript is generated programmatically from verified JSON receipts under `results/`, backed by a strict point-in-time (PIT) audit, 10,000-trial Monte Carlo verification, machine-epsilon scorer parity (`< 3e-16`), and 35 automated unit & contract tests.

---

## Core Scientific Findings (Version 3 — Strict PIT & Referee-Verified)

1. **Proposition 1 — Exact Cross-Cohort Attenuation Hurdle & Top-K Dispersion Limits:**  
   Whenever within-cohort covariance $`C_W > 0`$, cohort centering strictly raises linear Pearson predictive correlation over naive pooling if and only if between-cohort covariance satisfies $`C_B < C_B^{\star} \equiv C_W(\sqrt{1 + V_{S,B}/V_{S,W}} - 1) \ge 0`$ (undefined when $`C_W \le 0`$). Blind normalization discards genuine cross-cohort skill whenever $`C_B > C_B^{\star}`$. Crucially, an explicit 6-point heteroskedastic counterexample and 10,000-trial simulation (`MC1`) show that improving global Pearson $`r`$ under mean centering can still degrade Top-$`K`$ outcomes in `82.2%` of improved draws when cohort score dispersions diverge, whereas within-cohort z-scoring restores scale comparability.

2. **Proposition 2 — Cross-Sectional Noise Scaling vs. Time-Series $`R^2`$-Invariance:**  
   - *Cross-Sectional ML:* Partial slope ($`\hat{\alpha}_\perp`$), unnormalized incremental IC ($`\widehat{\mathrm{BMC}}`$), and partial correlation ($`r_{y^\perp, s^\perp}`$) share **identical** single-candidate finite-sample $`\mathrm{SNR} \propto \sqrt{1-\rho^2}`$ (`MC2`: spread $`\le 0.0024`$ at $`\rho=0.90`$), yet diverge sharply in cross-candidate noise SD at $`\rho=0.98`$ (`5.02x` explosion for $`\hat{\alpha}_\perp`$, `0.20x` compression for $`\widehat{\mathrm{BMC}}`$, `1.01x` flat for $`r_{y^\perp, s^\perp}`$). On real Numerai Public v6.0 `W5` high-$`\rho`$ blends ($`\rho \in [0.12, 1.00]`$), $`\hat{\alpha}_\perp`$ selects near-identical benchmark clones ($`\bar{\rho} = 1.00`$) and collapses to Top-5 OOS BMC Sharpe **`-0.76`** (`raw_corr: -1.53`, $`\widehat{\mathrm{BMC}}`$: `+0.33`), whereas noise-stabilized $`r_{y^\perp, s^\perp}`$ delivers **`+1.86`**.
   - *Time-Series Equity Factors:* $`\mathrm{AVar}(\widehat{\mathrm{IR}}_{\mathrm{FF6}}) = (1 + \mu_F^\top \Sigma_F^{-1} \mu_F + \tfrac{1}{2}\mathrm{IR}_{\mathrm{FF6}}^2)/T`$ is asymptotically $`R^2`$-invariant at fixed true IR (`MC3`: `0.0000` SD spread across $`R^2 \in [0.10, 0.90]`$). Empirical T3 degradation against unscaled OOS $`\alpha`$ stems from target-scale mismatch and 5-df 12-month OLS noise — verified via **36-month OOS regressions (23–29 df)** and **0-df DEV-$`\beta`$-hedged** evaluations (`Table 6`).

3. **Proposition 3 — Outcome-Supervised Continuous Shrinkage ($`\hat{\lambda}_t`$) vs. DEV-Only Hierarchical Empirical Bayes:**  
   Within $`S_i(\lambda) = (S_i - \bar{S}_{c(i)}) + \lambda(\bar{S}_{c(i)} - \bar{S})`$, linear predictive correlation is uniquely maximized at $`\lambda^\star = \mathrm{clip}\bigl(C_B V_{S,W}/(C_W V_{S,B}), 0, 1\bigr)`$. Comparing a strictly causal, uniform outcome-supervised estimator $`\hat{\lambda}_t`$ (`Eq. 9`, $`\lambda_0=0.5, \kappa=300`$; SNR-damped variant `Eq. 10`; outcome-supervised JS-EB `Eq. 11`) against DEV-only Hierarchical Empirical Bayes (`Eq. 12`) exposes a clean structural dichotomy:
   - In estimation-noise regimes ($`C_B \ge 0`$, Designs `2A`/`2B`), DEV-only EB excels (Net@15bp SR `1.70` / `1.51` ex-microcap, `1.30` / `0.98` `VW-Force`), and outcome-supervised `Adaptive Shrinkage (Res)` tracks closely (`1.62` / `1.33` ex-microcap; **`1.34`** in `VW-Force 2A`, beating `Naive Pooled Residual` at Ledoit–Wolf $`p = 0.0103`$).
   - In strict-PIT value-weighted Design `2C` (newly published pitches vs. strictly post-publication live factors, removing **653–658 unpublished factor-years**; calendar-year-demeaned $`C_B = -8.03\times 10^{-4}`$), DEV-only EB never observes lagged pitch decay, allocates **62–76%** of capital to decaying pitches, and collapses to SR **`0.21–0.33`** (significantly *worse* than `1/N`'s `0.72`, Ledoit–Wolf $`p = 0.036\text{--}0.038`$; Monte Carlo `MC4` regret **`0.377`** at $`C_B/C_W = -1.5`$). Outcome-supervised `Adaptive Shrinkage (Res)` shrinks $`\bar{\lambda} = 0.41`$, cuts pitch share to **37–46%**, recovers `+0.14` to `+0.25` Sharpe (`0.46–0.47`), and slashes DEV-only EB's Monte Carlo regret **`5.4x`** (`0.01839` vs. `0.09860`, and `0.00234` under SNR damping `Eq. 10` — best across all 7 regimes). Still, simple `1/N` (`0.72`) remains undefeated in strict post-publication `VW-Force 2C`.

4. **Strict PIT Hygiene, Realized OOS Diversification, Autocorrelation Deflation, & Reconciled DSR Verdict:**
   - **Realized OOS Diversification Transfer (H5):** Pre-embargo correlation-cluster caps ($`\rho_{\max} = 0.85`$ in Block 1; `0.65` in Block 2) reliably lift realized OOS $`N_{\mathrm{eff}}^{\mathrm{OOS}}`$ from `4.0 -> 6.0` (Meucci PCA ENB `2.5 -> 3.0`) in ex-microcap `2B` and `6.1 -> 7.2` (ENB `3.2 -> 3.5`) in `VW-Force 2B`.
   - **Overlap Autocorrelation & Purged PBO (Block 1):** Numerai's 60-day target generates lag-1 autocorrelation $`\rho_1 = +0.788`$ (Ljung–Box $`Q_{12} = 514.0`$), inflating naive $`\sqrt{52}`$ Sharpes by **`2.49x–2.65x`** (median `2.56x` via Lo 2002 NW-12); 12-era symmetric purging lifts model PBO `0.123 -> 0.270` and selector-level PBO to **`0.544`** (`K=5`). Complete Design `1B` tables (`K=5` and `K=10`, where all 12 rules go negative) and a zero-retraining 35-model counterfactual (`+0.00166 -> +0.00084` staggered pooled, `+0.00144` centered recovery) are reported verbatim.
   - **Causal Friction Stress & Multi-Trial DSR (Block 2):** Under annual Jan-1 causal 36m vol targeting (10% vol, leverage `[0.5x, 4.0x]`) and turnover-differentiated friction drag (`0.5 + Mo. Rebal Share`, `200 bps/yr` base):
     - On **ex-microcap (`ME > NYSE 20th pct`)**, `Adaptive Shrinkage (Res)` beats `1/N` significantly (`TD@200`: `1.31` vs `0.86`, $`p = 0.0465`$ in 2A; `1.25` vs `0.84`, $`p = 0.0331`$ in 2B; `CVT@200`: $`p = 0.0186, 0.0188`$). Under full-grid $`\mathrm{DSR}^\ast`$ ($`N=7{,}632`$), **5 rules** clear `0.95` in 2A and **2 rules** in 2B at `CVT@200` (`1` in 2A and `2` in 2B at `TD@200`; all active selectors clear `0.99` under effective independent trials $`\mathrm{DSR}_{\mathrm{eff,TD}}`$ and selector-grid $`\mathrm{DSR}_{\mathrm{SG,TD}}`$).
     - Across **all `VW-Force`** (`2A`, `2B`, `2C`) and **all `2C`** registries, **zero rules** clear `0.95` under full-grid `CVT@200` or `TD@200` (max $`\le 0.026`$ in `2C`), and no active selector beats `1/N` at 5% after turnover-differentiated drag.

---

## Visual Overview

| Cross-Cohort Bias & Pitch-Chasing (Fig. 1) | Strict-PIT Equities & Causal Stress (Fig. 3) |
| :---: | :---: |
| ![Simpson Mechanism and Pitch Chasing](paper/figures/fig1_simpson_mechanism.png) | ![Block 2 Strict PIT Real Market](paper/figures/fig3_block2_real_market.png) |

| 36m OOS Prop. 2 & OOS Diversification (Fig. 4) | 10,000-Trial Monte Carlo Verification (Fig. 5) |
| :---: | :---: |
| ![Prop 2 36m OOS and Realized OOS Neff](paper/figures/fig4_prop2_vif_and_neff.png) | ![Monte Carlo Verification of Prop 2 and Prop 3](paper/figures/fig5_monte_carlo_and_shrinkage.png) |

---

## Repository Structure

```text
alpha-selection-paradox/
├── PROTOCOL.md                           # Frozen internal protocol (SHA-256 verified, unmodified)
├── PROTOCOL_ADDENDUM.md                  # Deviations D1–D10 & Confirmatory vs. Exploratory ledger
├── Makefile                              # End-to-end verification, fetch, run, and check targets
├── pyproject.toml                        # Python 3.11+ dependencies (uv / pip)
├── src/alpha_selection/
│   ├── metrics.py                        # Vectorized CORR & BMC scorer (< 3e-16 parity vs. numerai-tools)
│   ├── statistics.py                     # Propositions 1 & 3, Lo (2002), Meucci ENB, Purged CSCV, DSR, LW HAC
│   ├── selection.py                      # 12 frozen confirmatory selectors + cluster deduplication
│   ├── models.py                         # Open 36-model deterministic grid (5 families + LightGBM anchor)
│   ├── block1_numerai.py                 # Purged walk-forward ML engine (13-era embargo, Designs 1A & 1B)
│   └── block2_factors.py                 # Strict-PIT U.S. equity factor engine (2A/2B/2C, shrinkage, EB, stress)
├── scripts/
│   ├── verify_block0_parity.py           # Machine-epsilon scorer parity audit vs. numerai-tools v0.7.2
│   ├── fetch_block2_data.py              # Downloads public OSAP 2026.10 & Kenneth French FF6 + SHA-256
│   ├── run_block1_numerai.py             # Runs Block 1 (smoke or full 5-window walk-forward)
│   ├── run_block1_diagnostics.py         # Runs Fixed-Model counterfactual, W5 high-rho, Lo NW-12, Purged PBO
│   ├── run_block2_factors.py             # Runs strict-PIT Block 2 + before/after PIT diff audit
│   ├── run_monte_carlo.py                # Runs 10,000-trial MC1–MC4 verification (seed=20261205)
│   ├── generate_paper_assets.py          # Generates all 5 figures, 7 LaTeX tables, and numbers_manifest.json
│   └── audit_paper_integrity.py          # Enforces protocol SHA-256 parity, receipts, and hygiene checks
├── results/                              # Tracked canonical JSON receipts (Block 0, 1, 2, PIT diff, MC)
├── paper/
│   ├── main.tex / main.pdf               # Complete 28-page Version 3 English manuscript + Appendix proofs
│   ├── main_ru.tex / main_ru.pdf         # Complete 30-page Russian translation (XeTeX / PT Serif)
│   ├── references.bib                    # 25 BibTeX references
│   ├── figures/                          # 5 publication-grade PDF + PNG figures
│   ├── tables/                           # 7 auto-generated English LaTeX tables (tab1..tab7)
│   ├── tables_ru/                        # 7 localized Russian LaTeX tables (tab1..tab7)
│   └── numbers_manifest.json             # Machine-readable audit manifest for every reported table/figure
└── tests/                                # 35 automated unit, PIT-causality, MC, and contract tests
```

---

## Quick Reproduction

All computations rely exclusively on freely downloadable public datasets (Numerai Public v6.0, Open Source Asset Pricing Release `2026.10`, and the Kenneth R. French Data Library) and open-source Python packages.

```bash
# 1. Install locked Python 3.11+ environment
uv sync --extra dev --python 3.11

# 2. Run linter (ruff), all 35 automated tests, and strict integrity audit
make check
uv run python scripts/audit_paper_integrity.py --require-full-block1

# 3. Reproduce 10,000-trial Monte Carlo verification (~30–60s)
uv run python scripts/run_monte_carlo.py

# 4. Regenerate all 5 figures, 7 LaTeX tables, and compile English & Russian PDFs
uv run python scripts/generate_paper_assets.py
cd paper && tectonic -X compile main.tex && tectonic -X compile main_ru.tex

# 5. (Optional) Re-download public Block 2 market data and re-run full strict-PIT Block 2
make fetch-block2
make run-block2

# 6. (Optional) Re-run Block 1 (requires Numerai Public v6.0 parquet files in data/numerai/)
make run-block1
uv run python scripts/run_block1_diagnostics.py
```

---

## Citation

```bibtex
@unpublished{rogozhkin2026alphaselection,
  author = {Rogozhkin, Konstantin},
  title  = {The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance},
  year   = {2026},
  month  = {December},
  note   = {Version 3. Open reproducible package: \url{https://github.com/KonstantinRogozhkin/alpha-selection-paradox}}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
