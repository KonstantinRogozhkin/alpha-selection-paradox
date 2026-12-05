# Pre-Registered Research Protocol

**Working Paper Title:** *When Better Backtests Pick Worse Models: Simpson's Paradox, Benchmark-Error Overfitting, and Robust Alpha Selection in Quantitative Finance*  
**Protocol Version:** `v1.0.0-frozen`  
**Freeze Date:** `2026-12-05`  
**Status:** Frozen prior to executing Block 1 and Block 2 out-of-sample evaluations. Any post-freeze amendment must be recorded in a versioned addendum (`PROTOCOL_ADDENDUM.md`) and disclosed verbatim in the manuscript.

---

## 1. Scientific Objective and IP Boundary

This study investigates why conventional historical performance rankings systematically mis-select quantitative models across heterogeneous research cohorts, and tests a transparent, reproducible selection framework designed to eliminate ranking inversion and benchmark-error overfitting.

### Strict IP Separation
- **Public / Reproducible Core (Blocks 1 & 2):** Implemented entirely in this standalone open repository using public datasets and standard open-source model families (`Ridge`, `HistGradientBoosting`, `LightGBM`, `CatBoost`, `MLP`). Zero proprietary code, prompts, private datasets, or production weights are referenced or required to reproduce every main claim, figure, and table.
- **Motivating Industrial Natural Experiment (Section 3 only):** Aggregated historical diagnostics from an internal research registry (`1,281` candidates; `269` unique predictions across programs `v15–v19`) serve solely as real-world motivation. All formal hypothesis tests and economic claims stand independently on Blocks 1 and 2.

---

## 2. Hypotheses (`H1–H5`)

| ID | Hypothesis | Primary Test Metric | Pre-Registered Support Criterion |
| :--- | :--- | :--- | :--- |
| **H1** | **Cross-Cohort Simpson's Reversal:** Pooling candidates evaluated across heterogeneous historical cohorts (different training horizons / validation periods / benchmark regimes) can invert the rank correlation between historical scores (`DEV BMC` and `DEV CORR`) and subsequent benchmark-relative performance (`OOS BMC`), even when within-cohort correlations are positive. | Pooled vs. within-cohort Spearman $\rho$ and exact covariance decomposition $C_W$ vs. $C_B$ | $C_B < 0$ dominates $C_W > 0$ ($\rho_{\text{pooled}} < \bar{\rho}_{\text{within}}$; sign reversal observed in controlled multi-cohort pools) with 95% time-block bootstrap CI for $\rho_{\text{within}} - \rho_{\text{pooled}}$ strictly $> 0$. |
| **H2** | **Within-Cohort Normalization:** Replacing raw pooled scores with control-centered ($\Delta s_{i,g} = s_{i,g} - s_{0,g}$), within-cohort standardized ($z_{i,g}$), or within-cohort percentile scores removes the cross-cohort shift $C_B$ and improves OOS ranking quality. | OOS Spearman $\rho$ & Top-$K$ mean OOS BMC / Net Sharpe | Normalized selectors beat naive pooled Top-$K$ in $\ge 4/5$ walk-forward windows (Block 1) and show positive net Sharpe gain (Block 2). |
| **H3** | **Benchmark-Error Overfitting (`CORR` vs. `BMC`):** Within any cohort, raw predictive accuracy (`DEV CORR`) predicts future benchmark-relative contribution (`OOS BMC`) more accurately than historical residual contribution (`DEV BMC`) when candidate-benchmark correlation $\rho_{f,b}$ is high, due to residual variance inflation $\propto 1 / (1 - \rho_{f,b}^2)$. | Within-cohort $\rho(\text{DEV CORR}, \text{OOS BMC}) - \rho(\text{DEV BMC}, \text{OOS BMC})$ | Difference strictly $> 0$ across $\ge 4/5$ walk-forward windows and 95% time-block CI $> 0$; empirically verified monotonic degradation of `DEV BMC` SNR in higher $\rho_{f,b}$ quantiles. |
| **H4** | **Sequential Stability Gate:** Filtering candidates for temporal stability (`H1 > 0` and `H2 > 0` across split development halves) reduces false-positive rate (fraction of selected models with negative OOS performance). | False-positive selection rate & downside OOS tail | Lower false-positive rate and improved OOS information ratio vs. ungated ablation (`proposed_no_stability`). |
| **H5** | **Correlation-Aware Cluster Selection:** Greedy correlation-capped diversification ($\rho_{\max} = 0.85$) raises effective independent bets $N_{\text{eff}} = 1/(w^\top R w)$ and improves OOS risk-adjusted performance over naive Top-$K$ at fixed $K$. | OOS BMC Sharpe / Net Portfolio Sharpe & $N_{\text{eff}}$ | Higher $N_{\text{eff}}$ and higher OOS Sharpe than `proposed_no_cluster` and naive Top-$K$ at identical $K \in \{5, 10\}$. |

---

## 3. Theoretical Framework

### Proposition 1 (Exact Sign-Reversal Condition under Heterogeneous Cohorts)
Let candidate $i$ belong to evaluation cohort $g \in \{1, \dots, G\}$ with development score $s_{i,g}$ and subsequent out-of-sample benchmark-relative performance $y_{i,g}$. By the Law of Total Covariance:
$$\operatorname{Cov}(s, y) = \underbrace{\mathbb{E}_g\big[\operatorname{Cov}(s, y \mid g)\big]}_{C_W\text{ (within-cohort signal)}} + \underbrace{\operatorname{Cov}_g\big(\mu_{s,g}, \mu_{y,g}\big)}_{C_B\text{ (between-cohort shift)}}.$$
When benchmark difficulty or alpha decay creates negative cross-cohort association between historical cohort mean $\mu_{s,g}$ and forward mean $\mu_{y,g}$, pooled ranking reverses sign whenever $C_B < -C_W < 0$. Normalizing relative to a fixed cohort control $s_{0,g}$ ($\Delta s_{i,g} = s_{i,g} - s_{0,g}$) or standardizing within cohort ($z_{i,g} = (s_{i,g} - \hat{\mu}_{s,g}) / \hat{\sigma}_{s,g}$) drives $\operatorname{Cov}_g(\mathbb{E}[\tilde{s}\mid g], \mu_{y,g}) \to 0$, recovering the true within-cohort signal $C_W$.

### Proposition 2 (Residual Variance Inflation and Benchmark-Error Overfitting)
Let standardized candidate prediction $f$ project onto standardized benchmark $b$ as $f = \rho b + \sqrt{1 - \rho^2}\, u_\perp$, where $\operatorname{Corr}(b, u_\perp) = 0$, $\operatorname{Var}(u_\perp) = 1$, and $|\rho| < 1$. In finite samples with estimation error $\hat{\rho} = \rho + \delta_\rho$ and cross-regime drift $\Delta\rho_t$, the unit-scaled orthogonalized residual $\hat{u}_\perp = (f - \hat{\rho} b) / \sqrt{1 - \rho^2}$ suffers noise variance inflation:
$$\operatorname{Var}(\hat{u}_\perp - u_\perp) = \frac{\operatorname{Var}(\delta_\rho) + \operatorname{Var}(\Delta\rho_t)}{1 - \rho^2}.$$
Consequently, as candidate-benchmark correlation $|\rho| \to 1$, the signal-to-noise ratio of historical residual contribution (`DEV BMC` / residual alpha) collapses relative to raw predictive accuracy (`DEV CORR`), causing Top-$K$ selection on historical `BMC` to overfit transient benchmark errors (*benchmark-error overfitting*).

---

## 4. Public Scoring Formulas (Verified Parity)

All metrics are computed per cross-sectional period (weekly era $t$ in Block 1; monthly period $t$ in Block 2) and aggregated across time:

1. **Cross-Sectional Tail-Weighted Correlation (`CORR` — official public Numerai v6 `numerai_corr`):**
   - Tie-averaged percentile ranks $u_j = (\operatorname{rank}_{\text{avg}}(f_j) - 0.5) / N_t$, Gaussianized $z_j = \Phi^{-1}(u_j)$.
   - Target centered $\tilde{y}_j = y_j - \bar{y}_t$.
   - Signed $1.5$-power transform $z^{(1.5)}_j = \operatorname{sgn}(z_j)|z_j|^{1.5}$, $\tilde{y}^{(1.5)}_j = \operatorname{sgn}(\tilde{y}_j)|\tilde{y}_j|^{1.5}$.
   - $\text{CORR}_t = \operatorname{PearsonCorr}(z^{(1.5)}, \tilde{y}^{(1.5)})$.
2. **Benchmark Model Contribution (`BMC` — official public `numerai_tools.scoring.correlation_contribution`):**
   - Tie-averaged Gaussianized predictions $p$ and benchmark $m$ (normalized to unit standard deviation).
   - Orthogonalization: $p_\perp = p - \frac{m^\top p}{m^\top m} m$.
   - Centered/scaled target $y^*_j = 4(y_j - 0.5)$ (matching Numerai's `[-2, 2]` target scale for targets in `[0, 1]`, or centered $y_j - \bar{y}_t$ when verified directly against `numerai_tools.scoring.correlation_contribution` to $< 10^{-12}$ in `tests/test_metrics.py`).
   - $\text{BMC}_t = \frac{1}{N_t} (y^*)^\top p_\perp$.
3. **Effective Number of Bets (`N_eff`):**
   - For weight vector $w \in \Delta^{K-1}$ and pairwise Spearman prediction-correlation matrix $R$:
     $$N_{\text{eff}}(w, R) = \frac{1}{w^\top R w}, \qquad N_{\text{eig}}(R) = \frac{\left(\sum_k \lambda_k\right)^2}{\sum_k \lambda_k^2}.$$

---

## 5. Block 1 — Controlled Cross-Sectional Benchmark (Numerai Public `v6.0`)

### 5.1 Input Dataset Checksums (Public Numerai `v6.0` API Snapshot, `2026-10-21`)
| File | Coverage | SHA-256 |
| :--- | :--- | :--- |
| `train.parquet` | `2003-01-03` – `2018-12-28` (`835` eras) | `bbfd61b4ea6cd0c050d3960162388a5b110bb0ec8ea3895c9c12157fcd38bd4f` |
| `validation.parquet` | `2019-01-04` – `2026-07-17` non-null `target` (`394` eras) | `c1a8bbf2e50c9076ddc2c856d5908dccb6013f7a957e8b7f9b0f816eec78bb56` |
| `validation_benchmark_models.parquet` | `lgbm_jupiter_60`, `2019-01-04` – `2026-10-16` (`407` eras) | `5ac763949ab9233df9d17ceabfccad7a23b0611781977ff7ddf406a003dfaf5a` |
| `features.json` | `small` (`101`), `medium` (`351`), `all` (`1040`) | `ee6c00bc9d5cb78aaab986630138512945301a3c588865ad61da5d0dea5ff634` |

### 5.2 Purging, Embargo, and 5 Independent Sequential OOS Windows
- Evaluation target: official `target` (`target_jupiter_60`, 60 trading days $\approx 12$ weekly eras).
- **Mandatory Embargo:** **13 weekly eras** between every training end and DEV start, and **13 weekly eras** between every DEV end and OOS start (hard runtime assertion; zero target horizon overlap).
- **5 Non-Overlapping Annual OOS Test Windows (52 weekly eras each):**
  - `W1`: `2021-07-23` → `2022-07-15` (embargo cutoff: `2021-04-23`)
  - `W2`: `2022-07-22` → `2023-07-14` (embargo cutoff: `2022-04-22`)
  - `W3`: `2023-07-21` → `2024-07-12` (embargo cutoff: `2023-04-21`)
  - `W4`: `2024-07-19` → `2025-07-11` (embargo cutoff: `2024-04-19`)
  - `W5`: `2025-07-25` → `2026-07-17` (embargo cutoff: `2025-04-25` — exact official `last-52` window)

### 5.3 Controlled Experimental Designs
- **Design 1A — Multi-Cohort Registry Pooling (Tests H1, H2, H3, H4, H5):**
  For each OOS window $W_k$ with embargo cutoff $T_k^{\text{cut}}$, the candidate registry pools models from **three heterogeneous cohorts**, all scored strictly against the official `lgbm_jupiter_60` benchmark:
  1. `cohort_recent`: trained on the most recent `208` eras (4 years) before its DEV split; evaluated on the recent `52`-era DEV window ending at $T_k^{\text{cut}}$.
  2. `cohort_deep_expanding`: trained on deep history starting `2003-01-03` up to `13` eras before its DEV split; evaluated on the full expanding benchmark window `[2019-01-04, T_k^{\text{cut}}]` (for `W1`, `[2019-01-04, 2021-04-23]`).
  3. `cohort_legacy_vintage`: models trained on `2003-01-03..2018-12-28` and archived in the registry after evaluation on the early benchmark cohort `[2019-04-05, 2021-04-02]` (`104` eras, `13`-era embargo after `2018-12-28`; active for `W2..W5`, and `[2019-04-05, 2020-04-03]` for `W1`).
- **Design 1B — Aligned-DEV Horizon & Target Ablation (Zero DEV-Date Confounder):**
  Evaluates models trained on three horizons (`156` eras = 3y, `364` eras = 7y, full `2003+`) and three targets (`target`, `target_factor_neutral_60`, `target_raw_return_60`) on the **exact same `52`-era DEV window** ending at $T_k^{\text{cut}}$ and the **exact same OOS window** $W_k$. Isolates training-horizon decay and residual variance inflation (Proposition 2) without any DEV-date discrepancy.

### 5.4 Open Candidate Model Grid (Deterministic Seeds)
- **Fixed Control Model ($s_{0,g}$):** `LightGBM` (`max_depth=5`, `num_leaves=31`, `learning_rate=0.02`, `n_estimators=400`, `colsample_bytree=0.2`, `min_child_samples=500`, `feature_set=medium`, `target=target`, `seed=42`).
- **Full Candidate Grid (`36` open deterministic specifications per cohort → `108` models per window, `540` total evaluations across `W1..W5`; Smoke grid: `8` specifications across `3` cohorts on `W5`):**
  - **Linear (`Ridge` — 6 specs):** `small` / `medium` $\times$ $\alpha \in \{10^2, 10^3, 10^4\}$ on `target` and `target_factor_neutral_60`.
  - **Gradient Boosted Trees (`LightGBM` — 18 specs):** grid over `feature_set` $\in \{\text{small}, \text{medium}, \text{all}\}$, `max_depth` $\in \{3, 5, 7\}$, `colsample_bytree` $\in \{0.1, 0.3\}$, `min_child_samples` $\in \{200, 1000\}$, and training targets `target`, `target_factor_neutral_60`, `target_raw_return_60`.
  - **Oblivious Trees (`CatBoost` — 4 specs):** `depth` $\in \{4, 6\}$, `l2_leaf_reg` $\in \{5.0, 25.0\}$, `small` / `medium`.
  - **Scikit-Learn Trees (`HistGradientBoosting` — 4 specs):** `max_depth` $\in \{4, 6\}$, `l2_regularization` $\in \{1.0, 10.0\}$, `small` / `medium`.
  - **Neural Network (`MLPRegressor` — 4 specs):** `StandardScaler` + hidden layers `(64, 32)` / `(128, 64)`, `alpha` $\in \{0.1, 1.0\}$, `small` / `medium` (provides genuinely orthogonal non-tree predictions).

### 5.5 Selection Rules and Ablation Matrix (`K = 5` and `K = 10`)
Every rule operates **exclusively on pre-embargo DEV predictions and DEV metrics**:
1. `random_k`: analytical / Monte Carlo (`2,000` draws) expectation of random $K$-subset.
2. `equal_all`: equal-weighted blend of all candidates.
3. `naive_pooled_bmc`: Top-$K$ by raw pooled `DEV BMC`.
4. `naive_pooled_corr`: Top-$K$ by raw pooled `DEV CORR`.
5. `cohort_delta_bmc`: Top-$K$ by control-centered $\Delta\text{DEV BMC} = \text{BMC}_{i,g} - \text{BMC}_{0,g}$.
6. `cohort_delta_corr`: Top-$K$ by control-centered $\Delta\text{DEV CORR} = \text{CORR}_{i,g} - \text{CORR}_{0,g}$.
7. `cohort_zscore_corr`: Top-$K$ by within-cohort z-score of `DEV CORR`.
8. `cohort_pct_corr`: Top-$K$ by within-cohort percentile rank of `DEV CORR`.
9. `proposed_full`: **4-Stage Robust Selector** — (i) within-cohort z-score of `DEV CORR`, (ii) temporal stability gate (`H1 CORR > 0` and `H2 CORR > 0` across first/second half of DEV), (iii) benchmark-collinearity filter (`corr(pred, benchmark) <= 0.92` on DEV), (iv) greedy correlation-cluster selection capping pairwise Spearman correlation between selected peers at $\rho_{\max} = 0.85$ (fallback to lowest-correlated remaining candidate if fewer than $K$ satisfy the strict cap).
10. **Ablations:** `ablation_no_norm` (raw pooled `DEV CORR` + stages ii–iv), `ablation_use_bmc` (within-cohort z-score of `DEV BMC` + stages ii–iv), `ablation_no_stability` (drop stage ii), `ablation_no_cluster` (drop stage iv).

---

## 6. Block 2 — Real-Market Economic Replication (Public Factor Panel)

- **Primary Dataset:** **JKP Global Factor Data** (`jkpfactors.com`, `bkelly-lab/jkp-data`, CC BY-NC 4.0) — 153 U.S. value-weighted long-short equity factors, monthly returns (`1963–2025`), free of survivorship bias. Secondary check: **Open Source Asset Pricing** (`openassetpricing.com`, Chen & Zimmermann). Exact vintage date and SHA-256 will be recorded in `results/block2/data_manifest.json` upon download prior to running OOS evaluation.
- **Multi-Cohort Allocator Design:** At each annual rebalancing date $t \in \{1995, \dots, 2025\}$ (`30+` out-of-sample years), candidate factor sleeves enter the allocator's pool from three trailing evaluation cohorts (`3y`, `7y`, `15y` lookbacks) scored by raw Sharpe (`CORR` analog) versus FF5/CAPM benchmark-residual alpha (`BMC` analog).
- **Economic Metrics:** Gross & Net CAGR, annualized volatility, Net Sharpe ratio, Sortino, Max Drawdown, Calmar, annual one-way turnover, transaction cost sweep (`0, 5, 10, 15, 20, 50` bps per unit turnover), and break-even transaction cost.

---

## 7. Statistical Inference and Honesty Rules

1. **Time-Block Bootstrap (Primary Uncertainty Quantification):** Politis–Romano stationary block bootstrap (`B = 5,000`, mean block length `L = 6` eras/months) resampling **time periods** to preserve cross-sectional correlation across models evaluated on identical dates and serial autocorrelation from overlapping 60-day horizons.
2. **Portfolio Sharpe Inference:** Ledoit–Wolf (2008) HAC-robust test for difference in Sharpe ratios.
3. **Multiple Testing & Overfitting Diagnostics:** Deflated Sharpe Ratio (DSR; Bailey & López de Prado, 2014) and CSCV Probability of Backtest Overfitting (PBO; Bailey et al., 2017).
4. **No Post-Hoc Threshold Tuning:** If a pre-registered hypothesis yields null or mixed results on untouched OOS windows, the manuscript will report the exact negative/mixed evidence verbatim without modifying thresholds, grids, or windows after viewing OOS.
