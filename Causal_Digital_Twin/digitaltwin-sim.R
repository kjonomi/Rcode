# ==============================================================================
# Monte Carlo Simulation Benchmark: Causal Digital Twin vs. Competing Estimators
# Addresses Referee Comments:
#   1. Multi-replication Monte Carlo design (M = 500 replications, N = 2000)
#   2. Linear vs. Non-Linear / Misspecified DGPs (testing extrapolation bias)
#   3. Full Estimand Harmonization: DR-ATO, Causal Forest, & Entropy Balancing
#      all harmonized to the exact Overlap Population (ATO) target
#   4. Cross-method PEHE (Overall & Overlap-Weighted) across all learners
#   5. Individual-level ITE 95% Confidence Intervals & Heterogeneity Power Tests
# ==============================================================================

suppressPackageStartupMessages({
  library(WeightIt)    # ATO Weighting & Entropy Balancing
  library(tmle)        # Targeted Maximum Likelihood Estimation
  library(tidyverse)   # Data manipulation & visualization
  library(broom)       # Model tidy summary
  library(grf)         # Causal Forest & Calibration Test
  library(sandwich)    # Robust HC3 standard errors for weighted models
  library(lmtest)      # Robust Wald F-tests for interaction heterogeneity
})

# ------------------------------------------------------------------------------
# 0. Global Simulation Parameters
# ------------------------------------------------------------------------------
set.seed(42)
N_SAMPLE <- 2000
N_SIM    <- 500   # Set to 500-1000 for publication; use 50 for quick testing
DGPS     <- c("Linear", "Nonlinear_Misspecified")

cat(sprintf("=== STARTING MONTE CARLO STUDY: %d REPLICATIONS x %d DGPs (N = %d) ===\n",
            N_SIM, length(DGPS), N_SAMPLE))

# ------------------------------------------------------------------------------
# 1. Data Generating Process (DGP) Function
# ------------------------------------------------------------------------------
generate_data <- function(N, dgp_type = "Linear") {
  X1 <- rnorm(N, mean = 0, sd = 1)
  X2 <- rnorm(N, mean = 0, sd = 1)
  X3 <- rbinom(N, size = 1, prob = 0.5)
  
  if (dgp_type == "Linear") {
    # True propensity score (linear logit)
    logit_p <- -0.2 + 0.5 * X1 - 0.4 * X2 + 0.3 * X3
    p_true  <- plogis(logit_p)
    treat   <- rbinom(N, size = 1, prob = p_true)
    
    # True linear ITE & homoscedastic outcome
    true_ite <- 2.5 + 1.2 * X1 - 0.8 * X2
    Y0       <- 10 + 2.0 * X1 + 1.5 * X2 + 3.0 * X3 + rnorm(N, sd = 1.0)
    
  } else if (dgp_type == "Nonlinear_Misspecified") {
    # Non-linear propensity score with stronger tail separation
    logit_p <- -0.3 + 0.7 * X1 - 0.6 * X2 + 0.4 * (X1 * X2) + 0.5 * X3
    p_true  <- plogis(logit_p)
    treat   <- rbinom(N, size = 1, prob = p_true)
    
    # Non-linear ITE (sinusoidal + quadratic) & heteroscedastic noise
    true_ite <- 2.5 + 1.5 * sin(pi * X1) + 0.6 * (X2^2 - 1) - 0.9 * (X1 * X3)
    sigma_i  <- 0.8 + 0.4 * abs(X1)
    Y0       <- 10 + 2.0 * exp(0.4 * X1) + 1.5 * (X2^2) + 3.0 * X3 + rnorm(N, sd = sigma_i)
  }
  
  Y1    <- Y0 + true_ite
  Y_obs <- ifelse(treat == 1, Y1, Y0)
  
  # True overlap weights: w_ATO = e(x) * (1 - e(x))
  w_ato_true <- p_true * (1 - p_true)
  
  tibble(
    id         = 1:N,
    treat      = treat,
    outcome    = Y_obs,
    X1         = X1,
    X2         = X2,
    X3         = X3,
    p_true     = p_true,
    w_ato_true = w_ato_true,
    Y0_true    = Y0,
    Y1_true    = Y1,
    true_ite   = true_ite
  )
}

# ------------------------------------------------------------------------------
# 2. Single Replication Estimator Suite
# ------------------------------------------------------------------------------
run_one_replication <- function(sim_id, N, dgp_type) {
  df <- generate_data(N, dgp_type)
  X_mat <- as.matrix(df[, c("X1", "X2", "X3")])
  ps_formula <- treat ~ X1 + X2 + X3
  
  # --- Ground-Truth Population Estimands ---
  true_ate <- mean(df$true_ite)
  true_ato <- sum(df$w_ato_true * df$true_ite) / sum(df$w_ato_true)
  
  # ============================================================================
  # METHOD 1: Doubly Robust Overlap Weighting (DR-ATO Digital Twin)
  # ============================================================================
  w_ato_obj <- weightit(ps_formula, data = df, method = "ps", estimand = "ATO")
  df$ato_weight <- w_ato_obj$weights
  w_norm <- df$ato_weight / sum(df$ato_weight)
  
  twin_ato_lm <- lm(outcome ~ treat * (X1 + X2 + X3), data = df, weights = ato_weight)
  
  # Design matrices for counterfactual predictions (Y1 vs Y0) to get exact ITE SEs
  df0 <- mutate(df, treat = 0)
  df1 <- mutate(df, treat = 1)
  X0_des <- model.matrix(delete.response(terms(twin_ato_lm)), data = df0)
  X1_des <- model.matrix(delete.response(terms(twin_ato_lm)), data = df1)
  X_diff <- X1_des - X0_des  # Contrast matrix for individual ITE: tau_i = (X1 - X0) * beta
  
  beta_hat <- coef(twin_ato_lm)
  vcov_hc3 <- vcovHC(twin_ato_lm, type = "HC3")
  
  ite_dr_ato    <- as.vector(X_diff %*% beta_hat)
  ite_dr_ato_se <- sqrt(rowSums((X_diff %*% vcov_hc3) * X_diff))
  
  # Individual 95% Confidence Interval Coverage for ITE
  ite_ci_low  <- ite_dr_ato - 1.96 * ite_dr_ato_se
  ite_ci_high <- ite_dr_ato + 1.96 * ite_dr_ato_se
  ite_cov_95  <- mean(df$true_ite >= ite_ci_low & df$true_ite <= ite_ci_high)
  
  # Exact Overlap-Weighted ATO Estimate (Eq. 17)
  est_dr_ato <- sum(w_norm * ite_dr_ato)
  x_bar_diff <- as.vector(t(w_norm) %*% X_diff)
  se_dr_ato  <- sqrt(as.numeric(t(x_bar_diff) %*% vcov_hc3 %*% x_bar_diff))
  cov_dr_ato <- as.numeric(abs(est_dr_ato - true_ato) <= 1.96 * se_dr_ato)
  
  pehe_dr_ato     <- sqrt(mean((ite_dr_ato - df$true_ite)^2))
  w_pehe_dr_ato   <- sqrt(sum(w_norm * (ite_dr_ato - df$true_ite)^2))
  
  # Omnibus HC3 Joint Wald F-test for interaction heterogeneity
  int_terms   <- grep("^treat:", names(beta_hat), value = TRUE)
  wald_res    <- waldtest(twin_ato_lm, Terms = int_terms, vcov = vcov_hc3)
  dr_het_pval <- wald_res$`Pr(>F)`[2]
  
  # ============================================================================
  # METHOD 2: Causal Forest (GRF - Overlap Target & Calibration Test)
  # ============================================================================
  cf_fit <- causal_forest(X = X_mat, Y = df$outcome, W = df$treat, num.trees = 500)
  
  cf_ato_obj <- average_treatment_effect(cf_fit, target.sample = "overlap")
  est_cf_ato <- unname(cf_ato_obj["estimate"])
  se_cf_ato  <- unname(cf_ato_obj["std.err"])
  cov_cf_ato <- as.numeric(abs(est_cf_ato - true_ato) <= 1.96 * se_cf_ato)
  
  ite_cf        <- predict(cf_fit)$predictions
  pehe_cf       <- sqrt(mean((ite_cf - df$true_ite)^2))
  w_pehe_cf     <- sqrt(sum(w_norm * (ite_cf - df$true_ite)^2))
  
  cal_test      <- test_calibration(cf_fit)
  cf_het_pval   <- cal_test["differential.forest.prediction", "Pr(>t)"]
  
  # ============================================================================
  # METHOD 3: Entropy Balancing Harmonized to ATO (Overlap Population)
  # ============================================================================
  w_ebal_obj <- weightit(
    ps_formula,
    data      = df,
    method    = "ebal",
    estimand  = "ATE",
    s.weights = df$ato_weight
  )
  ebal_lm <- lm(outcome ~ treat * (X1 + X2 + X3), data = df, weights = w_ebal_obj$weights)
  
  ite_ebal      <- as.vector(X_diff %*% coef(ebal_lm))
  pehe_ebal     <- sqrt(mean((ite_ebal - df$true_ite)^2))
  w_pehe_ebal   <- sqrt(sum(w_norm * (ite_ebal - df$true_ite)^2))
  
  est_ebal_ato  <- sum(w_norm * ite_ebal)
  vcov_ebal     <- vcovHC(ebal_lm, type = "HC3")
  se_ebal_ato   <- sqrt(as.numeric(t(x_bar_diff) %*% vcov_ebal %*% x_bar_diff))
  cov_ebal_ato  <- as.numeric(abs(est_ebal_ato - true_ato) <= 1.96 * se_ebal_ato)
  
  # ============================================================================
  # METHOD 4: TMLE (ATE Target + T-Learner ITE Benchmark)
  # ============================================================================
  tmle_fit <- suppressMessages(tmle(
    Y = df$outcome,
    A = df$treat,
    W = X_mat,
    Q.SL.library = c("SL.glm", "SL.step", "SL.mean"),
    g.SL.library = c("SL.glm", "SL.step")
  ))
  est_tmle <- tmle_fit$estimates$ATE$psi
  se_tmle  <- sqrt(tmle_fit$estimates$ATE$var.psi)
  cov_tmle <- as.numeric(abs(est_tmle - true_ate) <= 1.96 * se_tmle)
  
  ite_tmle    <- tmle_fit$Qinit$Q[, "Q1W"] - tmle_fit$Qinit$Q[, "Q0W"]
  pehe_tmle   <- sqrt(mean((ite_tmle - df$true_ite)^2))
  w_pehe_tmle <- sqrt(sum(w_norm * (ite_tmle - df$true_ite)^2))
  
  # ============================================================================
  # METHOD 5: Overlap-Weighted OLS (Homogeneous Effect ATO Baseline)
  # ============================================================================
  ols_ato  <- lm(outcome ~ treat + X1 + X2 + X3, data = df, weights = ato_weight)
  est_ols  <- coef(ols_ato)["treat"]
  se_ols   <- sqrt(vcovHC(ols_ato, type = "HC3")["treat", "treat"])
  cov_ols  <- as.numeric(abs(est_ols - true_ato) <= 1.96 * se_ols)
  
  pehe_ols   <- sqrt(mean((est_ols - df$true_ite)^2))
  w_pehe_ols <- sqrt(sum(w_norm * (est_ols - df$true_ite)^2))
  
  # Return tidy rows for this replication
  tibble(
    sim_id       = sim_id,
    dgp          = dgp_type,
    Method       = c("1. DR-ATO Digital Twin",
                     "2. Causal Forest (GRF)",
                     "3. Entropy Balancing (ATO)",
                     "4. TMLE (SuperLearner)",
                     "5. Weighted OLS (Constant)"),
    Estimand     = c("ATO", "ATO", "ATO", "ATE", "ATO"),
    True_Target  = c(true_ato, true_ato, true_ato, true_ate, true_ato),
    Estimate     = c(est_dr_ato, est_cf_ato, est_ebal_ato, est_tmle, est_ols),
    Bias         = Estimate - True_Target,
    Abs_Bias     = abs(Bias),
    Sq_Error     = Bias^2,
    CI_Cov_95    = c(cov_dr_ato, cov_cf_ato, cov_ebal_ato, cov_tmle, cov_ols),
    PEHE_Overall = c(pehe_dr_ato, pehe_cf, pehe_ebal, pehe_tmle, pehe_ols),
    PEHE_Overlap = c(w_pehe_dr_ato, w_pehe_cf, w_pehe_ebal, w_pehe_tmle, w_pehe_ols),
    ITE_Cov_95   = c(ite_cov_95, NA, NA, NA, NA),
    Het_Pval     = c(dr_het_pval, cf_het_pval, NA, NA, NA)
  )
}

# ------------------------------------------------------------------------------
# 3. Execute Monte Carlo Loop Across All DGPs
# ------------------------------------------------------------------------------
mc_raw_results <- map_dfr(DGPS, function(dgp_name) {
  cat(sprintf("\nRunning DGP: %s (%d replications)...\n", dgp_name, N_SIM))
  map_dfr(1:N_SIM, function(s) {
    if (s %% 50 == 0) cat(sprintf("  Completed %d / %d\n", s, N_SIM))
    run_one_replication(s, N_SAMPLE, dgp_name)
  })
})

# ------------------------------------------------------------------------------
# 4. Aggregate Monte Carlo Performance Metrics (Table 1 Replacement)
# ------------------------------------------------------------------------------
mc_summary <- mc_raw_results %>%
  group_by(dgp, Method, Estimand) %>%
  summarise(
    Mean_Truth       = mean(True_Target),
    Mean_Estimate    = mean(Estimate),
    Mean_Bias        = mean(Bias),
    Empirical_SD     = sd(Estimate),
    Estimand_RMSE    = sqrt(mean(Sq_Error)),
    Cov_95_Pct       = mean(CI_Cov_95) * 100,
    Mean_PEHE_All    = mean(PEHE_Overall),
    Mean_PEHE_ATO    = mean(PEHE_Overlap),
    ITE_Cov_95_Pct   = mean(ITE_Cov_95, na.rm = TRUE) * 100,
    Het_Detect_Rate  = mean(Het_Pval < 0.05, na.rm = TRUE) * 100,
    .groups = "drop"
  ) %>%
  mutate(across(where(is.numeric), ~ round(.x, 4)))

cat("\n=== MONTE CARLO SUMMARY TABLE (HARMONIZED ESTIMANDS & FULL PEHE) ===\n")
print(mc_summary, n = 20)

write_csv(mc_raw_results, "mc_raw_replications.csv")
write_csv(mc_summary, "mc_summary_table1.csv")

# ------------------------------------------------------------------------------
# 5. Export Publication-Ready Figures (Bias/Variance & PEHE Across DGPs)
# ------------------------------------------------------------------------------
cat("\n=== EXPORTING MONTE CARLO FIGURES ===\n")

# Figure 1: Finite-Sample Bias Distribution Across Replications
p_bias <- ggplot(mc_raw_results, aes(x = Method, y = Bias, fill = Method)) +
  geom_boxplot(alpha = 0.75, outlier.alpha = 0.25) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black", linewidth = 0.8) +
  facet_wrap(~ dgp, scales = "free_y") +
  coord_flip() +
  labs(
    title    = sprintf("Monte Carlo Estimand Bias Across %d Replications (N = %d)", N_SIM, N_SAMPLE),
    subtitle = "Evaluated against harmonized ground-truth estimands (ATO for DR-ATO/CF/E-Bal/OLS; ATE for TMLE)",
    x        = NULL,
    y        = "Estimation Bias (Estimate - True Target Estimand)"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

ggsave("fig1_mc_estimand_bias.pdf", plot = p_bias, width = 10, height = 5)

# Figure 2: Cross-Method Overlap-Weighted PEHE Comparison (Linear vs. Misspecified)
p_pehe <- ggplot(mc_raw_results, aes(x = Method, y = PEHE_Overlap, fill = Method)) +
  geom_boxplot(alpha = 0.75, outlier.alpha = 0.25) +
  facet_wrap(~ dgp, scales = "free_y") +
  coord_flip() +
  labs(
    title    = "Overlap-Weighted ITE Accuracy (PEHE) Across Competing Methods",
    subtitle = "Comparing Linear DGP vs. Non-Linear Misspecified DGP (Lower PEHE = Better Recovery)",
    x        = NULL,
    y        = "Overlap-Weighted PEHE RMSE"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

ggsave("fig2_mc_pehe_comparison.pdf", plot = p_pehe, width = 10, height = 5)

# Figure 3: Single-Run Diagnostic Visualization (Representative ITE + 95% CIs)
df_diag <- generate_data(N_SAMPLE, "Linear")
w_diag  <- weightit(treat ~ X1 + X2 + X3, data = df_diag, method = "ps", estimand = "ATO")
m_diag  <- lm(outcome ~ treat * (X1 + X2 + X3), data = df_diag, weights = w_diag$weights)
X_d_mat <- model.matrix(delete.response(terms(m_diag)), mutate(df_diag, treat = 1)) -
           model.matrix(delete.response(terms(m_diag)), mutate(df_diag, treat = 0))
v_diag  <- vcovHC(m_diag, type = "HC3")

df_diag <- df_diag %>%
  mutate(
    ITE_hat = as.vector(X_d_mat %*% coef(m_diag)),
    ITE_se  = sqrt(rowSums((X_d_mat %*% v_diag) * X_d_mat)),
    CI_low  = ITE_hat - 1.96 * ITE_se,
    CI_high = ITE_hat + 1.96 * ITE_se
  ) %>%
  arrange(true_ite) %>%
  mutate(rank = row_number()) %>%
  slice(seq(1, N_SAMPLE, by = 20)) # Subsample 100 units for visual clarity

p_ci <- ggplot(df_diag, aes(x = rank)) +
  geom_errorbar(aes(ymin = CI_low, ymax = CI_high), color = "#95a5a6", alpha = 0.7, width = 0.4) +
  geom_point(aes(y = ITE_hat, color = "Estimated ITE (DR-ATO)"), size = 1.8) +
  geom_point(aes(y = true_ite, color = "True ITE"), size = 1.8, shape = 17) +
  scale_color_manual(values = c("Estimated ITE (DR-ATO)" = "#2b5c8f", "True ITE" = "#27ae60")) +
  labs(
    title    = "Individual-Level Counterfactual Uncertainty Quantification (95% CIs)",
    subtitle = "Sorted by True ITE (100 representative test units shown with HC3 confidence intervals)",
    x        = "Unit Rank (Ordered by True Treatment Effect)",
    y        = "Individual Treatment Effect (ITE)",
    color    = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

ggsave("fig3_ite_uncertainty_intervals.pdf", plot = p_ci, width = 9, height = 5)

cat("\n=== MONTE CARLO SIMULATION COMPLETED SUCCESSFULLY ===\n")
