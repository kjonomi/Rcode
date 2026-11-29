# An Affine Transformer--CNN--BiLSTM Framework with Adaptive Experience Replay for Yield-Curve Forecasting and Financial Decision Making

**Jong-Min Kim**`<sup>`{=html}1,2`</sup>`{=html}

`<sup>`{=html}1`</sup>`{=html} Division of Science and Mathematics,
University of Minnesota Morris, Morris, Minnesota, USA\
`<sup>`{=html}2`</sup>`{=html} EGADE Business School, Tecnológico de
Monterrey, Ave. Rufino Tamayo, Monterrey 66269, Mexico

## Abstract

Forecasting the U.S. Treasury yield curve and translating predictive
signals into profitable fixed-income allocations requires capturing
nonlinear cross-maturity dynamics while controlling for estimation
noise, serial correlation, and portfolio turnover frictions. This paper
develops an integrated affine-factor Transformer--CNN--BiLSTM framework
that jointly forecasts latent term-structure level, slope, and curvature
factors and reconstructs maturity-specific yields across six Treasury
tenors (DTB3, DGS2, DGS5, DGS7, DGS10, DGS30) using 1,327 raw
observations from June 18, 2021, through September 10, 2026 (1,307
effective sequences after rolling window construction of length 20;
(T\_{`\mathrm{test}`{=tex}} = 197) out-of-sample observations from
November 28, 2025, through September 10, 2026). Holding the neural
architecture fixed, we isolate the impact of sequential observation
selection by comparing Uniform Experience Replay (Uniform),
Entropy-Regularized Experience Replay (Entropy), and Prioritized
Experience Replay (PER) against Random Walk (RW) and Diebold--Li Dynamic
Nelson--Siegel (DNS) benchmarks. We further map out-of-sample yield
forecasts onto a duration-managed portfolio allocation rule across Short
(0.25 years), Intermediate (4.50 years), and Long (17.50 years) maturity
segments subject to 10 bps switching costs, evaluated against passive
buy-and-hold benchmarks using Newey--West heteroskedasticity- and
autocorrelation-consistent (HAC) inference, 5,000-resample stationary
moving-block bootstrap confidence intervals, and Benjamini--Hochberg
false-discovery-rate adjustments. Empirical results demonstrate that
while deep learning architectures substantially reduce point-forecast
errors relative to classical benchmarks (average RMSE approximately
0.246--0.249% versus approximately 0.482--0.498%), predictive and return
differentials across the adaptive replay schemes themselves are
statistically indistinguishable from uniform sampling
((p\_{`\mathrm{BH}`{=tex}} `\ge 0.8794`{=tex})). In economic evaluation,
Entropy is the sole active strategy to avoid collapsing into passive
Fixed Long replication, achieving the highest standalone annualized net
return (3.91%), highest Certainty Equivalent Return (CER = 3.79%), and
top composite economic ranking among active models (EconomicScore =
3.40), whereas lower-volatility Fixed Intermediate attains the highest
overall composite score (EconomicScore = 2.80) and Sharpe ratio (SR =
0.1008). These findings underscore that entropy regularization prevents
policy degeneracy in sequential financial decision-making, while
benchmark-relative economic dominance remains bounded by cross-maturity
correlation and unhedged duration exposure.

## Keywords

Yield-curve forecasting; Affine term-structure models;
Transformer--CNN--BiLSTM; Adaptive experience replay; Entropy
regularization; Duration-managed portfolio allocation; Economic
significance.
