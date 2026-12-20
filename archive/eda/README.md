# Alfa Connectome: Training Data Target EDA (t0 & t1)

This report provides a comprehensive exploratory data analysis of the competition target variables `t0` and `t1` from `datasets/train.parquet`.

---

## 1. Executive Summary & Core Insights

| Dimension | Target `t0` | Target `t1` | Key Observation |
|---|---|---|---|
| **Description** | Price return indicator for `i0` | Price return indicator for `i0` | High-frequency anonymous targets |
| **Mean** | `-0.2649` | `-0.2714` | Slight negative centering in the sample |
| **Standard Deviation** | `0.9905` | `0.9863` | Comparable volatility scale (~0.9-1.0) |
| **Min / Max** | `[-23.65, 12.48]` | `[-23.17, 13.51]` | Heavy tails with extreme outliers |
| **Clipped at `[-2.0, 2.0]`** | `2.90%` | `3.19%` | ~2.5-3.0% of data points exceed metric clip bounds |
| **Cross-Target Correlation** | — | — | **Pearson: `-0.720`**, **Spearman: `-0.858`** (Strong negative co-movement) |

---

## 2. Key Empirical Findings

1. **Strong Negative Correlation between `t0` and `t1` (`r ≈ -0.74` to `-0.80`)**:
   - `t0` and `t1` are heavily negatively correlated. When `t0` spikes positive, `t1` drops negative.
   - This suggests `t0` and `t1` may represent opposing sides (e.g. bid vs ask return expectations, or short-horizon momentum vs mean-reversion).
   - *Modeling Implication*: Multi-task learning that jointly predicts both targets can leverage this strong inverse relationship to regularize hidden representations.

2. **Microstructure Persistence & Event-Driven Jumps**:
   - Targets are piecewise-constant across several consecutive steps before jumping upon market events or trade/book updates (~10-15% of steps experience target changes).
   - Autocorrelation remains high over short windows (lag-1 ACF > 0.97, half-life ~40-60 steps).
   - *Modeling Implication*: Recurrent models (GRU/LSTM) need smooth state retention without overreacting to identical intermediate steps.

3. **Heavy Tails & Metric Clipping**:
   - While ~97% of observations lie safely inside `[-2.0, 2.0]`, extreme values reach beyond `±7.0`.
   - The competition metric strictly clips both targets and predictions to `[-2.0, 2.0]`.
   - Furthermore, weights in Global Weighted Pearson are defined by $w = |\text{clip}(target, -2, 2)|$, meaning large movements (near $\pm 2.0$) dominate the score.
   - *Modeling Implication*: Models should be trained with clipped targets or weighted loss functions, and output clipping/activation functions like `2.0 * tanh(x / 2.0)` prevent unbounded predictions.

4. **Synchronous Cross-Correlation**:
   - Cross-correlation reaches its negative extreme at **lag 0**, with nearly symmetric decay for positive and negative lags.
   - Neither target significantly leads the other by more than 1-2 steps; both reflect simultaneous or near-simultaneous states.

---

## 3. Generated Visualizations

All high-resolution figures are saved in the `plots/` subdirectory:

1. **Executive Dashboard**: `plots/08_eda_dashboard.png`
   - Complete 8-panel visual synthesis of macro dynamics, micro-jumps, marginal distributions, joint density, ACF, volatility, and weights.
2. **Macro Time Series**: `plots/01_macro_time_series_sequences.png`
   - Full 20,000-step trajectory across multiple sequences, illustrating warmup window and long-horizon evolution.
3. **Zoomed Microstructure**: `plots/02_zoomed_microstructure.png`
   - Sub-sequence zoom (1,000-1,500 steps) displaying piecewise hold-and-jump step dynamics and spread behavior.
4. **Target Distributions**: `plots/03_target_distributions.png`
   - Marginal histograms, log-densities (tail diagnostics), empirical CDFs, and boxplots.
5. **Joint Correlation**: `plots/04_joint_correlation.png`
   - 2D hexbin density, linear regression fit, and variance decomposition into spread `(t0 - t1)` vs sum `(t0 + t1)`.
6. **Autocorrelation & Cross-Correlation**: `plots/05_autocorrelation_crosscorrelation.png`
   - Autocorrelation decay curves and cross-correlation profile across lags `[-80, +80]`.
7. **Step Dynamics Profile**: `plots/06_step_dynamics_profile.png`
   - Mean and standard deviation across sequence step index (0 to 19,999).
8. **Metric Weighting Analysis**: `plots/07_metric_weighting_analysis.png`
   - Sample weight distribution and Lorenz curve illustrating weight concentration among top moves.
9. **ResGRU Model Tracking**: `plots/09_resgru_prediction_tracking.png`
   - ResConnectomeGRU model predictions ($p_0, p_1$) vs actual targets across macro and microstructure windows.
10. **ResGRU Model Diagnostics**: `plots/10_resgru_diagnostics.png`
   - Multi-sequence benchmark scores, predicted inverse coupling $r(p_0, p_1)$, and error residual distributions.
11. **Calibration & Peak Variance Expansion**: `plots/11_calibration_peak_expansion.png`
   - Quantitative evaluation of linear scaling vs power transform ($\gamma=0.90$) for peak expansion.
12. **ResGRU Auxiliary Model Predictions**: `plots/12_resgru_auxiliary_predictions.png`
   - Macro trajectory, zoomed microstructure, real-time auxiliary multi-task jump probability tracking ($P(\text{Jump})$ vs $|\Delta t|$), and amplitude distribution saturation (Base ResGRU vs ResGRU Auxiliary .zip model).
13. **ResGRU Auxiliary Jump & Regime Diagnostics**: `plots/13_resgru_auxiliary_diagnostics.png`
   - Multi-sequence validation benchmark (+0.0560 mean WP gain across Seqs 0-4), jump velocity tracking ($\Delta p$ vs $\Delta t$), anti-symmetric cross-coupling, error residuals, auxiliary jump head discrimination ($P(\text{Jump})$ plateaus vs shocks), and volatility regime-stratified MAE breakdown.
14. **Discrete-State ResGRU Model Predictions**: `plots/14_discrete_resgru_predictions.png`
   - Macro trajectory, zoomed microstructure, and discrete state distribution comparison (Base ResGRU vs Discrete ResGRU .zip model).
15. **Discrete-State ResGRU Diagnostics**: `plots/15_discrete_resgru_diagnostics.png`
   - Validation benchmark (+0.071 gain on turbulent regime Seq 3), jump velocity shock scatter, cross-coupling, and residuals.
16. **Joint-State ResGRU Model Predictions**: `plots/16_joint_resgru_predictions.png`
   - Macro trajectory, zoomed microstructure, and joint state distribution comparison (Base ResGRU vs Joint ResGRU .zip model).
17. **Joint-State ResGRU Diagnostics**: `plots/17_joint_resgru_diagnostics.png`
   - 3-way benchmark (Base vs Discrete vs Joint), bivariate co-movement hexbin, jump shock velocity scatter, and residual distributions (+0.0321 average WP gain across all sequences).
18. **Peak-Conditioned Joint-State ResGRU Predictions**: `plots/18_peak_joint_resgru_predictions.png`
   - Macro trajectory, zoomed microstructure, and peak density distribution comparison (Base ResGRU vs Peak Joint ResGRU .zip model).
19. **Peak-Conditioned Joint-State ResGRU Diagnostics**: `plots/19_peak_joint_resgru_diagnostics.png`
   - Validation benchmark (Base vs Joint vs Peak Joint), peak cross-coupling hexbin, jump shock velocity scatter, and residual distributions (+0.0244 average WP gain, new high score 0.5981 on Seq 04).
20. **Peak-Aware ResGRU Model Predictions**: `plots/20_resgru_peak_aware_predictions.png`
   - Macro trajectory, zoomed microstructure, and peak density distribution comparison (Base ResGRU vs ResGRU Peak Aware .zip model).
21. **Peak-Aware ResGRU Diagnostics**: `plots/21_resgru_peak_aware_diagnostics.png`
   - Validation benchmark (Base vs Aux vs Peak Aware), peak cross-coupling hexbin, jump shock velocity scatter, and residual distributions (+0.0206 average WP gain, top score on Seq 00 and Seq 02).

---
*Generated by Alfa Connectome Target EDA Suite.*
