# The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Reproducibility: Frozen Protocol + Addendum](https://img.shields.io/badge/Protocol-SHA--256%20Verified-2ca02c.svg)](PROTOCOL.md)

Open-source, fully reproducible research package and manuscript (**Version 4**, December 2026) accompanying:

> **Konstantin Rogozhkin**, *"The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance"* (December 2026).  
> 📄 **Full Manuscript PDF (EN, 33 pp.):** [`paper/main.pdf`](paper/main.pdf) | 🇷🇺 **Русская версия PDF (RU, 34 pp.):** [`paper/main_ru.pdf`](paper/main_ru.pdf)  
> 🔒 **Frozen Internal Protocol:** [`PROTOCOL.md`](PROTOCOL.md) | 🧾 **Deviation Register (D1–D14) & Confirmatory/Exploratory Ledger:** [`PROTOCOL_ADDENDUM.md`](PROTOCOL_ADDENDUM.md)

Every figure (`paper/figures/`), LaTeX table (`paper/tables/`), and numerical claim in the manuscript is generated programmatically from verified JSON receipts under `results/`, backed by a strict point-in-time (PIT) audit separating backfilled *Execution-PIT* from strictly post-publication *Full Publication-PIT*, 10,000-trial Monte Carlo verification, machine-epsilon scorer parity (`< 3e-16`), and automated unit & contract tests.

---

## Core Scientific Findings (Version 4 — Publication-PIT & Referee-Audited)

1. **Honest Confirmatory Ledger (None of the 5 Frozen Hypotheses Meet Strict Confirmatory Bars):**  
   Testing the twelve frozen rules from our internal protocol ([`PROTOCOL.md`](PROTOCOL.md), unchanged SHA-256) reveals that **none of the five frozen confirmatory hypotheses meet their strict confirmatory criteria across designs**: `H1` clears 95% block-bootstrap CIs in only `1/5` Block 1A windows (`W4`), frozen `Proposed Full` trails `Naive Pooled` in `1A`, `1B`, and `2A` (and trails `No Cluster Cap` on Sharpe in `1A` $`K=10`$, `2A`, and `VW-Force 2B`), and universal `H2`/`H3`/`H4` fail. In an exploratory `VW-Force 2A` comparison, jointly applying benchmark (`0.85`) and pairwise (`0.65`) correlation caps (`Naive Pooled Res + Cluster`, $`\lambda \equiv 1`$) increased net Sharpe at 15 bps from `1.09` to `1.33` (nominal Ledoit–Wolf $`p = 0.0126`$). This comparison does not isolate clustering or establish support for the frozen H5 criterion, though joint correlation caps reliably lift realized OOS $`N_{\mathrm{eff}}^{\mathrm{OOS}}`$ from `4.0 -> 6.0` (Meucci ENB `2.5 -> 3.0`) in ex-microcap `2B` and `6.1 -> 7.2` (`3.2 -> 3.5`) in `VW-Force 2B`.

2. **Proposition 1 — Exact Cross-Cohort Attenuation Hurdle & Top-K Dispersion Limits:**  
   Whenever within-cohort covariance $`C_W > 0`$, cohort centering strictly raises linear Pearson predictive correlation over naive pooling if and only if $`C_B < C_B^{\star} \equiv C_W(\sqrt{1 + V_{S,B}/V_{S,W}} - 1) \ge 0`$ (undefined when $`C_W \le 0`$). Blind normalization discards genuine cross-cohort skill whenever $`C_B > C_B^{\star}`$. An explicit 6-point heteroskedastic counterexample and 10,000-trial simulation (`MC1`) show that improving global Pearson $`r`$ under mean centering can still degrade Top-$`K`$ outcomes in `82.2%` of improved draws when cohort score dispersions diverge, whereas within-cohort z-scoring restores scale comparability.

3. **Proposition 2 — Unified Frisch–Waugh–Lovell Geometry (Both Domains):**  
   - *Cross-Sectional ML & Time-Series Equities Under One Geometry:* Parameterizing orthogonal skill on unit-variance scale ($`s_i = \rho_i b + \sqrt{1-\rho_i^2}\,u_i`$ with fixed partial correlation $`\gamma_i`$, the exact cross-sectional counterpart of fixed true $`\mathrm{IR}_i = \alpha_i/\sigma_{u,i}`$) makes single-candidate finite-sample SNR **collinearity-invariant in both domains** ($`\approx \gamma_i\sqrt{N}`$ in cross-sections; $`\mathrm{AVar}(\widehat{\mathrm{IR}}_i) = (1 + \mu_F^\top\Sigma_F^{-1}\mu_F + \tfrac{1}{2}\mathrm{IR}_i^2)/T`$ in time series, `MC3`: `0.0000` SD spread across $`R^2 \in [0.10, 0.90]`$), while holding unnormalized slope $`\alpha_{\perp,i}`$ fixed yields $`\sqrt{1-\rho_i^2}`$ dilution (`MC2`: spread $`\le 0.0024`$). Under *either* parameterization, cross-candidate noise SD diverges identically: unnormalized $`\hat{\alpha}_\perp`$ explodes as $`(1-\rho_i^2)^{-1/2}`$ (`5.02x` at $`\rho=0.98`$) so high-$`\rho`$ clones hijack Top-$`K`$, whereas scale-normalized $`r_{y^\perp, s^\perp}`$ and $`\widehat{\mathrm{IR}}_{\mathrm{FF6}}`$ stay flat at $`\propto 1`$.
   - *All-Window Numerai High-$`\rho`$ (260 Weeks, `W1–W5`, Lo NW-12 Deflated) & 36m OOS Diagnostics:* Testing all 5 windows across 3 blend families (`scripts/colab_run_block1_high_rho_all_windows.py`) confirms that $`\hat{\alpha}_\perp`$ hijacks Top-5 with clones ($`\bar{\rho}=0.96\text{--}1.00`$) in `5/5` windows and collapses raw OOS BMC **`22x`** (`+0.00006` vs. **`+0.00137`** for $`\widehat{\mathrm{BMC}}`$ at $`\bar{\rho}=0.54`$), while $`r_{y^\perp,s^\perp}`$ wins cross-sectional Spearman (`+0.100` to `+0.107`) in every family — yet honestly shows that v3's single-window `W5` Sharpe inversion does *not* generalize to 260w Sharpe (`Lo-SR +0.67/+0.73` for $`\hat{\alpha}_\perp`$ vs. `+0.31/+0.07` for $`r_{y^\perp,s^\perp}`$) because clone volatility shrinks as $`\sqrt{1-\rho^2}`$. Time-series Block 2 verifies target-scale mismatch and 5-df OLS noise via 36-month OOS regressions (23–29 df) and 0-df DEV-$`\beta`$-hedged evaluations (`Table 7`).

4. **Proposition 3 — Temporal Demeaning, Cohort-Intercept Z-OLS, vs. DEV-Only Hierarchical EB:**  
   Within $`S_i(\lambda) = (S_i - \bar{S}_{c(i)}) + \lambda(\bar{S}_{c(i)} - \bar{S})`$, linear correlation is uniquely maximized at $`\lambda^\star = \mathrm{clip}\bigl(C_B V_{S,W}/(C_W V_{S,B}), 0, 1\bigr)`$. Removing temporal macro-regime confounding (a "second Simpson's paradox") via calendar-year cross-sectional demeaning inside Tikhonov SNR-damped `CS-Demeaned SNR (Eq. 10)` and evaluating scale-standardized long-only `Cohort-Intercept Z-OLS (Eq. 13)` exposes a clean structural boundary:
   - In backfilled *Execution-PIT* ex-microcap `2A–2B` ($`C_B \ge 0`$, and `2B` variance-heterogeneity regime with $`V_{S,B}/V_{S,W} = 0.02\%`$), `DEV-Only Hier. EB` outperforms mean-centering shrinkage (`TD@200` SR `1.38 / 1.32`, $`\mathrm{DSR}^\ast = 0.962 / 0.952`$ vs. `CS-SNR` `1.27 / 1.26`; `EB` vs. `CS-SNR` in `2B`: $`p = 0.0429`$), while `Cohort-Intercept Z-OLS` leads `2B` (`CVT@200 = 1.41`, `TD@200 = 1.36`, $`\mathrm{DSR}^\ast = 0.972`$, LW vs. `1/N` $`p = 0.0041`$).
   - In *Full Publication-PIT* `VW-Force 2C` (year-demeaned $`C_B = -8.03\times 10^{-4}`$, removing **653–658 unpublished factor-years**), `DEV-Only EB` allocates **62–76%** of capital to decaying pitches and trails `1/N` significantly (`SR@15bp` `0.21–0.33` vs. `0.72`; `NMV10@200` `0.00–0.01` vs. `0.58`, LW $`p = 0.0114\text{--}0.0210`$; `MC4` regret `0.377`). Calendar-year-demeaned `CS-Demeaned SNR (Eq. 10)` cuts pitch share to **42%** (`SR@15bp = 0.54`, `+0.17` over `Naive Pooled Res + Cluster` `0.37`, $`p = 0.0917`$), and `Cohort-Intercept Z-OLS` cuts pitch share to **10%**. Yet passive `1/N` (`0.72`) remains undefeated.

5. **Full Publication-PIT ($`\mathrm{pub\_y} < t`$), 10:1 Novy-Marx–Velikov + Netting Costs, & Active-Only PBO:**  
   - **Zero Active Rules Survive Full Publication-PIT or `NMV10@200`:** Under realistic 10:1 monthly-vs.-annual transaction costs scaled by causal 36m vol-targeting leverage (`1.83x–3.36x`) with 50% cross-factor netting for `1/N` (`NMV10@200`: `169–187 bps/yr` effective drag for `1/N` vs. `274–633 bps/yr` for `K=10` active selectors) **OR** in **ANY** *Full Publication-PIT* ($`\mathrm{pub\_y} < t`$) panel (`2A`, `2B`, `2C`), **zero of 23 active rules** clear full-grid $`\mathrm{DSR}^\ast > 0.95`$ ($`N = 7{,}632`$). Parameter-free `1/N` (properly evaluated at $`N=1`$, $`\mathrm{DSR}^{\ast\dagger} = 0.998\text{--}1.000`$) beats every active selector outright in Full Pub-PIT `ME>NYSE20 2A` (`0.65 / 0.57` vs. `0.56 / 0.32`), `VW-Force 2B` (`0.78 / 0.69` vs. `0.71 / 0.62`), and all four `2C` panels (`0.58 / 0.50` vs. `0.23 / 0.08`).
   - **Active-Only Purged CSCV PBO:** Excluding the undefeated `1/N` anchor from the 23-rule CSCV matrix raises purged selector PBO in `VW-Force 2C` from `0.16 / 0.25` to **`0.44 / 0.51`**, reaching **`0.64`** in `VW-Force 2A` and **`0.87`** in `VW-Force 2B`.
   - **Overlap Autocorrelation & Purged PBO (Block 1):** Numerai's 60-day target generates lag-1 autocorrelation $`\rho_1 = +0.788`$ (Ljung–Box $`Q_{12} = 514.0`$), inflating naive $`\sqrt{52}`$ Sharpes by **`2.49x–2.65x`** (median `2.56x` via Lo 2002 NW-12); 12-era symmetric purging lifts model PBO `0.123 -> 0.270` and selector-level PBO to **`0.544`** (`K=5`).

---

## Visual Overview

| Cross-Cohort Bias & Pitch-Chasing (Fig. 1) | Execution-PIT Equities & Causal Stress (Fig. 3) |
| :---: | :---: |
| ![Simpson Mechanism and Pitch Chasing](paper/figures/fig1_simpson_mechanism.png) | ![Block 2 Execution PIT Real Market](paper/figures/fig3_block2_real_market.png) |

| 36m OOS Prop. 2 & OOS Diversification (Fig. 4) | 10,000-Trial Monte Carlo Verification (Fig. 5) |
| :---: | :---: |
| ![Prop 2 36m OOS and Realized OOS Neff](paper/figures/fig4_prop2_vif_and_neff.png) | ![Monte Carlo Verification of Prop 2 and Prop 3](paper/figures/fig5_monte_carlo_and_shrinkage.png) |

---

## Repository Structure

```text
alpha-selection-paradox/
├── PROTOCOL.md                           # Frozen internal protocol (SHA-256 verified, unmodified)
├── PROTOCOL_ADDENDUM.md                  # Deviations D1–D14 & Confirmatory vs. Exploratory ledger
├── Makefile                              # End-to-end verification, fetch, run, and check targets
├── pyproject.toml                        # Python 3.11+ dependencies (uv / pip)
├── src/alpha_selection/
│   ├── metrics.py                        # Vectorized CORR & BMC scorer (< 3e-16 parity vs. numerai-tools)
│   ├── statistics.py                     # Propositions 1 & 3, Lo (2002), Meucci ENB, Purged CSCV, DSR, LW HAC
│   ├── selection.py                      # 12 frozen confirmatory selectors + cluster deduplication
│   ├── models.py                         # Open 36-model deterministic grid (5 families + LightGBM anchor)
│   ├── block1_numerai.py                 # Purged walk-forward ML engine (13-era embargo, Designs 1A & 1B)
│   └── block2_factors.py                 # Exec-PIT & Pub-PIT equity engine (23 rules, CS-SNR, Z-OLS, NMV10)
├── scripts/
│   ├── verify_block0_parity.py           # Machine-epsilon scorer parity audit vs. numerai-tools v0.7.2
│   ├── fetch_block2_data.py              # Downloads public OSAP 2026.10 & Kenneth French FF6 + SHA-256
│   ├── run_block1_numerai.py             # Runs Block 1 (smoke or full 5-window walk-forward)
│   ├── run_block1_diagnostics.py         # Runs Fixed-Model counterfactual, W5 high-rho, Lo NW-12, Purged PBO
│   ├── colab_run_block1_high_rho_all_windows.py # 1-click Colab/CLI all-window W1–W5 high-rho + 260w CIs
│   ├── run_block2_factors.py             # Runs Exec-PIT & Full Pub-PIT Block 2 + before/after PIT diff audit
│   ├── run_monte_carlo.py                # Runs 10,000-trial MC1–MC4 verification (seed=20261205)
│   ├── generate_paper_assets.py          # Generates all 5 figures, 8 LaTeX tables, and numbers_manifest.json
│   └── audit_paper_integrity.py          # Enforces protocol SHA-256 parity, receipts, and hygiene checks
├── results/                              # Tracked canonical JSON receipts (Block 0, 1, 2, PIT diff, MC)
├── paper/
│   ├── main.tex / main.pdf               # Complete Version 4 English manuscript + Appendix proofs
│   ├── main_ru.tex / main_ru.pdf         # Complete Version 4 Russian translation (XeTeX / PT Serif)
│   ├── references.bib                    # 25 BibTeX references
│   ├── figures/                          # 5 publication-grade PDF + PNG figures
│   ├── tables/                           # 8 auto-generated English LaTeX tables (tab1, tab1b, tab2..tab7)
│   ├── tables_ru/                        # 8 localized Russian LaTeX tables (tab1, tab1b, tab2..tab7)
│   └── numbers_manifest.json             # Machine-readable audit manifest for every reported table/figure
└── tests/                                # 37 automated unit, PIT-causality, MC, and v4 contract tests
```

---

## Quick Reproduction

All computations rely exclusively on freely downloadable public datasets (Numerai Public v6.0, Open Source Asset Pricing Release `2026.10`, and the Kenneth R. French Data Library) and open-source Python packages.

```bash
# 1. Install locked Python 3.11+ environment
uv sync --extra dev --python 3.11

# 2. Run linter (ruff), all 37 automated tests, and strict integrity audit
make check
uv run python scripts/audit_paper_integrity.py --require-full-block1

# 3. Reproduce 10,000-trial Monte Carlo verification (~30–60s)
uv run python scripts/run_monte_carlo.py

# 4. Regenerate all 5 figures, 8 LaTeX tables, and compile English & Russian PDFs
uv run python scripts/generate_paper_assets.py
cd paper && tectonic -X compile main.tex && tectonic -X compile main_ru.tex

# 5. (Optional) Re-download public Block 2 market data and re-run full Block 2 (Exec-PIT & Pub-PIT)
make fetch-block2
make run-block2

# 6. (Optional) Re-run Block 1 W1–W5 high-rho & 260w bootstrap CIs on Google Colab (zero local RAM)
python scripts/colab_run_block1_high_rho_all_windows.py --out results/block1/full/block1_v4_all_windows_high_rho.json
```

---

## Citation

```bibtex
@unpublished{rogozhkin2026alphaselection,
  author = {Rogozhkin, Konstantin},
  title  = {The Alpha Selection Paradox: Cross-Cohort Ranking Bias and Adaptive Score Calibration in Quantitative Finance},
  year   = {2026},
  month  = {December},
  note   = {Version 4. Open reproducible package: \url{https://github.com/KonstantinRogozhkin/alpha-selection-paradox}}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
