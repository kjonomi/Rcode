# Hierarchical Digital-Twin Framework for Adaptive Causal-Physics Learning and Risk-Constrained Robotic Grasping

## Authors

- **Jong-Min Kim**  
  Division of Science and Mathematics, University of Minnesota Morris, Morris, Minnesota, USA  
  EGADE Business School, Tecnológico de Monterrey, Ave. Rufino Tamayo, Monterrey 66269, Mexico
- **Jaeshin Park** (Corresponding Author)  
  Korea Military Academy, Seoul, South Korea  
  Email: `jaeshin@kma.ac.kr`

---

## Overview

Reliable robotic grasping requires adaptive grip-force selection under uncertain friction, dynamic physical conditions, and episode-level heterogeneity. This project presents a **hierarchical digital-twin framework** that integrates:

1. **Structural Causal Modeling (SCM):** Distinguishes interventional grip-force effects from observational confounding while accounting for object mass, surface friction, velocity, previous slip, and the force–friction interaction.
2. **Dynamic Physical-State Modeling:** Captures sequential evolution of friction and velocity under measurement noise and episode-level heterogeneity.
3. **Hierarchical Digital-Twin Calibration:** Separates universal parameters from episode-specific effects via a generalized linear mixed model (with an empirical-Bayes fallback) and predicts episode-specific effects for new episodes from observable context.
4. **Risk-Constrained Adaptive Control:** Selects the minimum grip force satisfying a prespecified per-period model-based slip-risk constraint ($\delta = 0.05$ over $T = 30$ steps).

---

## Simulation Study & Reproducibility

All experiments are implemented in **R** using a fixed random seed (`42`) and common exogenous shocks across competing control policies.

| Setting | Value |
| :--- | :--- |
| Static SCM observational sample size ($N$) | 5,000 |
| Static SCM Monte Carlo reference ($N_{\mathrm{truth}}$) | 20,000 |
| Historical calibration episodes ($N_{\mathrm{calib}}$) | 200 |
| Held-out dynamic evaluation episodes ($N_{\mathrm{dynamic}}$) | 1,000 |
| Decision periods per episode ($T$) | 30 |
| Episode-level bootstrap resamples ($B$) | 500 |
| Friction disturbance SD ($\sigma_\mu$) | `0.010, 0.025 (baseline), 0.050, 0.100` |
| Episode-level risk threshold ($\delta$) | `0.05` |
| Candidate grip-force grid ($\mathcal{F}$) | `5` to `40` (step `0.5`) |

---

## Key Results

### 1. Static Causal Intervention Error

| Estimator | MAE | RMSE |
| :--- | :---: | :---: |
| Naive observational | 0.2947 | 0.3424 |
| Adjusted additive | 0.0585 | 0.0871 |
| Adjusted interaction | **0.0064** | **0.0074** |

### 2. Hierarchical Digital-Twin Calibration

| Method | Probability MAE | Probability RMSE | $\mathrm{RMSE}_b$ |
| :--- | :---: | :---: | :---: |
| Pooled (no episode effect) | 0.0363 | 0.0620 | 0.8205 |
| Hierarchical DT | **0.0333** | **0.0572** | **0.7465** |

### 3. Dynamic Policy Performance ($\sigma_\mu = 0.025$)

| Policy | $\widehat{\mathrm{SR}}$ (Success) | $\widehat{\mathrm{ASR}}$ (Any Slip) | $\widehat{\mathrm{NS}}$ (Mean Slips) | $\widehat{\mathrm{MF}}$ (Mean Force, N) | $\widehat{\mathrm{FC}}$ (Force Cost) | $\widehat{\mathrm{CR}}$ (Cum. Risk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed | 0.339 | 0.701 | 3.663 | 22.00 | 14,520 | 0.714 |
| Reactive | 0.269 | 0.883 | 2.497 |
