############################################################
# EDUCATION & WELFARE POLICY TARGETING MODEL (REVISED)
# Addresses Reviewer #3 Comments:
# 1. Strict Budget Cap B (Critical Override + Remaining Slots)
# 2. Consistent Uncertainty-Aware Ranking (UCB vs. Point vs. LCB)
# 3. Cross-Validated Out-of-Sample DR CATE Prediction
# 4. Sensitivity Comparison Table for Robustness Reporting
############################################################

# ==========================================================
# 0. ENVIRONMENT SETUP & POLICY PARAMETERS
# ==========================================================

Sys.setenv(CUDA_VISIBLE_DEVICES = "-1")
Sys.setenv(TF_CPP_LOG_LEVEL = "2")

needed <- c("dplyr", "tidyr", "ggplot2", "cluster", "knitr")

for (p in needed) {
  if (!requireNamespace(p, quietly = TRUE)) {
    install.packages(p, quiet = TRUE)
  }
  library(p, character.only = TRUE)
}

set.seed(42)

# Explicit Policy Parameters (Addresses Comments 3 & 4)
TOTAL_BUDGET_FRAC <- 0.50      # Hard budget cap: max 50% of population treated
MIN_EFFECT_SIZE   <- 0.05      # Minimum viable treatment effect (+5%p)
CONF_Z_SCORE      <- 1.28      # 80% one-sided normal quantile (Phi^-1(0.80))
RANKING_METRIC    <- "upper"   # Options: "upper" (UCB/exploratory), "point" (raw CATE), "lower" (risk-averse)

# ==========================================================
# 1. REALISTIC SYNTHETIC DATA GENERATION
# ==========================================================

cat("Generating Realistic Education & Welfare Policy dataset (N = 1,000)...\n")

N <- 1000

income_level <- sample(1:5, N, replace = TRUE, prob = c(0.2, 0.25, 0.3, 0.15, 0.1))
region_env   <- sample(c("Urban", "Suburban", "Rural"), N, replace = TRUE, prob = c(0.5, 0.3, 0.2))
past_score   <- round(rnorm(N, mean = 60, sd = 16))
past_score   <- pmax(pmin(past_score, 100), 0)
family_type  <- sample(c("SingleParent", "TwoParent", "Multicultural", "Grandparent"), 
                       N, replace = TRUE, prob = c(0.25, 0.55, 0.1, 0.1))

# Propensity Score P(W=1|X)
ps_logit         <- -0.6 * income_level - 0.015 * past_score + 1.2
propensity_score <- 1 / (1 + exp(-ps_logit))
W                <- rbinom(N, size = 1, prob = propensity_score)

# Heterogeneous CATE DGP (Step-function structure)
true_cate <- case_when(
  income_level >= 4 & past_score >= 70 ~ 0.01, # Self-sufficient (minimal effect)
  income_level >= 4                    ~ 0.03, # High-income general
  past_score < 35                      ~ 0.35, # Lowest-score high-sensitivity group
  income_level <= 2 & past_score <= 70 ~ 0.22, # Low-income improvement group
  TRUE                                 ~ 0.08  # General population
)

base_prob <- 1 / (1 + exp(-(-1.2 + 0.35 * income_level + 0.03 * past_score)))
y_prob    <- pmax(pmin(base_prob + W * true_cate, 0.95), 0.05)
Y         <- rbinom(N, size = 1, prob = y_prob)

df_welfare <- data.frame(
  student_id   = 1:N,
  income_level = income_level,
  region_env   = factor(region_env),
  past_score   = past_score,
  family_type  = factor(family_type),
  true_cate    = true_cate,
  W            = W,
  Y            = Y
)

# Ex-ante Equity / Safety-Net Priority Group (Lowest income + Single/Grandparent household)
df_welfare <- df_welfare %>%
  mutate(
    critical_override = as.numeric(income_level == 1 & family_type %in% c("SingleParent", "Grandparent"))
  )

train_frac <- 0.70
idx_tr     <- sample(seq_len(N), floor(train_frac * N))
idx_te     <- setdiff(seq_len(N), idx_tr)

df_tr <- df_welfare[idx_tr, ]
df_te <- df_welfare[idx_te, ]

# ==========================================================
# 2. DOUBLY ROBUST (DR) CATE ESTIMATION (OUT-OF-SAMPLE FIT)
# ==========================================================

cat("\nEstimating Nuisance Functions & Doubly Robust CATE...\n")

# Step 2a: Fit nuisance models on training split
prop_model <- glm(W ~ income_level + past_score + region_env + family_type, data = df_tr, family = binomial())
m1_y       <- glm(Y ~ income_level + past_score + region_env, data = df_tr %>% filter(W == 1), family = binomial())
m0_y       <- glm(Y ~ income_level + past_score + region_env, data = df_tr %>% filter(W == 0), family = binomial())

# Step 2b: Construct DR pseudo-outcomes on training split to train CATE projection model
# (Avoids overfitting second-stage CATE regression directly on test outcomes)
e_hat_tr   <- pmax(pmin(predict(prop_model, newdata = df_tr, type = "response"), 0.90), 0.10)
mu1_hat_tr <- predict(m1_y, newdata = df_tr, type = "response")
mu0_hat_tr <- predict(m0_y, newdata = df_tr, type = "response")

df_tr$dr_pseudo <- (mu1_hat_tr - mu0_hat_tr) +
  (df_tr$W * (df_tr$Y - mu1_hat_tr) / e_hat_tr) -
  ((1 - df_tr$W) * (df_tr$Y - mu0_hat_tr) / (1 - e_hat_tr))

cate_model <- lm(dr_pseudo ~ income_level + past_score + I(past_score^2), data = df_tr)

# Step 2c: Predict CATE and uncertainty bounds on held-out evaluation split (df_te)
cate_preds <- predict(cate_model, newdata = df_te, se.fit = TRUE)

df_te$cate_est   <- as.numeric(cate_preds$fit)
df_te$cate_se    <- as.numeric(cate_preds$se.fit)
df_te$cate_upper <- df_te$cate_est + CONF_Z_SCORE * df_te$cate_se  # 80% Upper Bound (Exploratory/UCB)
df_te$cate_lower <- df_te$cate_est - CONF_Z_SCORE * df_te$cate_se  # 80% Lower Bound (Conservative/Risk-Averse)

# Select active ranking score consistently across pipeline (Minor Comment fix)
df_te$ranking_score <- switch(
  RANKING_METRIC,
  "upper" = df_te$cate_upper,
  "point" = df_te$cate_est,
  "lower" = df_te$cate_lower
)

# ==========================================================
# 3. STRICTLY BUDGET-CONSTRAINED LEXICOGRAPHIC TARGETING
#    (Addresses Comment 3: Override Respects Total Budget B)
# ==========================================================

cat(sprintf("\nApplying Strictly Budget-Constrained Targeting (Budget = %.0f%% | Metric = %s)...\n",
            TOTAL_BUDGET_FRAC * 100, RANKING_METRIC))

allocate_under_budget <- function(df, score_col, budget_frac = 0.50, min_effect = 0.05) {
  n_total      <- nrow(df)
  budget_slots <- floor(n_total * budget_frac)
  
  # Sort candidates:
  # Tier 1: Critical override group (ordered by ranking score within tier)
  # Tier 2: General population (ordered by ranking score)
  df_ordered <- df %>%
    arrange(desc(critical_override), desc(.data[[score_col]])) %>%
    mutate(
      priority_rank = row_number(),
      # Eligible if in critical group OR meets minimum effect size threshold
      is_eligible   = (critical_override == 1) | (.data[[score_col]] >= min_effect),
      # Allocate strictly up to budget_slots among eligible candidates
      cum_eligible  = cumsum(is_eligible),
      treated       = as.numeric(is_eligible & cum_eligible <= budget_slots),
      alloc_reason  = case_when(
        treated == 1 & critical_override == 1 ~ "1. Critical Safety-Net Override",
        treated == 1 & critical_override == 0 ~ "2. CATE-Ranked Allocation",
        is_eligible & treated == 0            ~ "0. Excluded (Budget Exhausted)",
        TRUE                                  ~ "0. Excluded (Below Min Effect)"
      )
    ) %>%
    select(-cum_eligible)
  
  return(df_ordered)
}

df_te <- allocate_under_budget(
  df          = df_te,
  score_col   = "ranking_score",
  budget_frac = TOTAL_BUDGET_FRAC,
  min_effect  = MIN_EFFECT_SIZE
)

# Verify strict budget compliance
budget_cap     <- floor(nrow(df_te) * TOTAL_BUDGET_FRAC)
n_override_trt <- sum(df_te$treated == 1 & df_te$critical_override == 1)
n_cate_trt     <- sum(df_te$treated == 1 & df_te$critical_override == 0)

cat(sprintf("Total Budget Slots (B): %d | Critical Override Funded: %d | Remaining CATE Slots Filled: %d | Total Treated: %d\n",
            budget_cap, n_override_trt, n_cate_trt, sum(df_te$treated)))

# ==========================================================
# 4. SENSITIVITY ANALYSIS ACROSS UNCERTAINTY RULES
#    (Addresses Comment 2 & Comment 4: UCB vs. Point vs. LCB)
# ==========================================================

run_policy_benchmark <- function(df, score_col, label) {
  res <- allocate_under_budget(df, score_col, TOTAL_BUDGET_FRAC, MIN_EFFECT_SIZE)
  data.frame(
    Rule_Variant          = label,
    Total_Treated         = sum(res$treated),
    Budget_Utilization    = sprintf("%.1f%%", mean(res$treated) * 100),
    Critical_Covered_Pct  = sprintf("%.1f%%", mean(res$treated[res$critical_override == 1]) * 100),
    Expected_Welfare_Gain = round(sum(res$treated * res$true_cate), 2),
    Mean_True_CATE_Treat  = round(mean(res$true_cate[res$treated == 1]) * 100, 2)
  )
}

sensitivity_table <- bind_rows(
  run_policy_benchmark(df_te, "cate_upper", "1. Exploratory Upper Bound (80% UCB + Override)"),
  run_policy_benchmark(df_te, "cate_est",   "2. Point Estimate CATE (Raw CATE + Override)"),
  run_policy_benchmark(df_te, "cate_lower", "3. Conservative Lower Bound (80% LCB + Override)")
)

cat("\n============= SENSITIVITY ANALYSIS (COMMENT 4) ============\n")
print(knitr::kable(sensitivity_table))
cat("===========================================================\n")

# ==========================================================
# 5. BENEFICIARY CLUSTERING ANALYSIS
# ==========================================================

cat("\nSegmenting Target Beneficiaries via K-Means Clustering...\n")

cluster_features <- cbind(
  scale(df_te$past_score),
  scale(df_te$income_level),
  scale(df_te$ranking_score)
)

km_res        <- kmeans(cluster_features, centers = 4, nstart = 25)
df_te$cluster <- factor(km_res$cluster)

# Global rank strictly based on the chosen ranking_score for consistent plotting
df_te <- df_te %>%
  arrange(desc(ranking_score)) %>%
  mutate(student_rank = row_number())

# ==========================================================
# 6. VISUALIZATIONS & REPORT GENERATION
# ==========================================================

cat("\nGenerating Visualizations and Saving Files...\n")

# Figure 1: PCA Cluster Map
pca_res <- prcomp(cluster_features)
pca_var <- pca_res$sdev^2 / sum(pca_res$sdev^2)
pca_df  <- data.frame(PC1 = pca_res$x[, 1], PC2 = pca_res$x[, 2], Cluster = df_te$cluster)

p_pca <- ggplot(pca_df, aes(x = PC1, y = PC2, color = Cluster)) +
  geom_point(alpha = 0.8, size = 2.5) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Welfare Beneficiary Segmentation via DR CATE & Features (K = 4)",
    subtitle = sprintf("PC1: %.1f%% variance | PC2: %.1f%% variance", pca_var[1] * 100, pca_var[2] * 100),
    x = "PC1 (Academic & Income Profile)", 
    y = "PC2 (CATE Treatment Sensitivity)"
  ) +
  scale_color_brewer(palette = "Set1")

ggsave("welfare_policy_pca_cluster_revised.pdf", plot = p_pca, width = 8, height = 6)

# Figure 2: Budget-Constrained Policy Allocation Breakdown
p_policy <- ggplot(df_te, aes(x = student_rank, y = ranking_score * 100, fill = alloc_reason)) +
  geom_bar(stat = "identity", width = 1) +
  geom_hline(yintercept = MIN_EFFECT_SIZE * 100, linetype = "dashed", color = "red", linewidth = 0.8) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Budget-Constrained Allocation: DR CATE Ranking & Priority Override",
    subtitle = sprintf("Strict Budget Cap: %d / %d Students (%.0f%%) | Override: %d | CATE-Ranked: %d", 
                       sum(df_te$treated), nrow(df_te), TOTAL_BUDGET_FRAC * 100, n_override_trt, n_cate_trt),
    x = sprintf("Students (Ranked by %s CATE Score)", toupper(RANKING_METRIC)),
    y = "CATE Ranking Score (%p)",
    fill = "Allocation Status"
  ) +
  scale_fill_manual(
    values = c(
      "1. Critical Safety-Net Override" = "#D95F02",
      "2. CATE-Ranked Allocation"       = "#2E9FDF",
      "0. Excluded (Budget Exhausted)"  = "gray50",
      "0. Excluded (Below Min Effect)"  = "gray85"
    )
  )

ggsave("welfare_policy_cutoff_revised.pdf", plot = p_policy, width = 8, height = 6)

# Combined PDF Report
pdf("welfare_policy_report_revised.pdf", width = 8, height = 6)
print(p_pca)
print(p_policy)
dev.off()

# ==========================================================
# 7. SUMMARY TABLES & CSV EXPORT
# ==========================================================

cluster_summary <- df_te %>%
  group_by(cluster) %>%
  summarise(
    Student_Count           = n(),
    Avg_Income_Level        = round(mean(income_level), 2),
    Avg_Past_Score          = round(mean(past_score), 1),
    CATE_Point_Mean_Pct     = round(mean(cate_est) * 100, 2),
    CATE_Upper_Mean_Pct     = round(mean(cate_upper) * 100, 2),
    Critical_Override_Count = sum(critical_override),
    Override_Treated_Count  = sum(treated == 1 & critical_override == 1),
    CATE_Treated_Count      = sum(treated == 1 & critical_override == 0),
    Total_Support_Pct       = round(mean(treated) * 100, 1)
  ) %>%
  ungroup()

write.csv(cluster_summary, "welfare_policy_cluster_summary_revised.csv", row.names = FALSE)
write.csv(sensitivity_table, "welfare_policy_sensitivity_revised.csv", row.names = FALSE)
write.csv(df_te, "welfare_policy_test_predictions_revised.csv", row.names = FALSE)

cat("\n=================== FINAL SUMMARY TABLE ===================\n")
print(knitr::kable(cluster_summary))
cat("===========================================================\n")
