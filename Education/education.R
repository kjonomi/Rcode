############################################################
# REAL DATA EDUCATION & WELFARE POLICY TARGETING MODEL (REVISED)
# Addresses Reviewer #3 Comments:
# 1. Strict Budget Cap B (Critical Override + Remaining Slots)
# 2. Consistent Uncertainty-Aware Ranking (UCB vs. Point vs. LCB)
# 3. Out-of-Sample DR CATE & Quantile Threshold Estimation (No Leakage)
# 4. Empirical Robustness Table via AIPW Value Estimation
############################################################

# ==========================================================
# 0. ENVIRONMENT SETUP & POLICY PARAMETERS
# ==========================================================

Sys.setenv(CUDA_VISIBLE_DEVICES = "-1")
Sys.setenv(TF_CPP_LOG_LEVEL = "2")

needed <- c("dplyr", "tidyr", "ggplot2", "cluster", "knitr", "AER")

for (p in needed) {
  if (!requireNamespace(p, quietly = TRUE)) {
    install.packages(p, quiet = TRUE)
  }
  library(p, character.only = TRUE)
}

set.seed(42)

# Explicit Policy Parameters (Consistent with Simulation Script)
TOTAL_BUDGET_FRAC <- 0.50      # Hard budget cap: max 50% of evaluation sample treated
MIN_EFFECT_SIZE   <- 0.00      # Minimum viable treatment effect (> 0%p)
CONF_Z_SCORE      <- 1.28      # 80% one-sided normal quantile (Phi^-1(0.80))
RANKING_METRIC    <- "upper"   # Options: "upper" (UCB/exploratory), "point" (raw CATE), "lower" (risk-averse)

cat("Loading Public Real Dataset: Tennessee STAR Study...\n")
data("STAR", package = "AER")

# Clean covariates and treatment/outcome variables
df_real_raw <- STAR %>%
  filter(!is.na(stark), !is.na(readk), !is.na(math1), !is.na(lunchk)) %>%
  mutate(
    student_id   = row_number(),
    W            = ifelse(stark == "small", 1, 0),
    past_score   = as.numeric(readk),
    income_level = ifelse(lunchk == "free", 1, 3), # 1: Free Lunch (Low-income), 3: Non-free
    ethnicity    = ifelse(ethnicity == "afam", "AfAm", "Other"),
    school_type  = as.character(schoolk)
  )

# Train / Test Split (Performed BEFORE computing sample quantiles to prevent leakage)
train_frac <- 0.70
idx_tr     <- sample(seq_len(nrow(df_real_raw)), floor(train_frac * nrow(df_real_raw)))

df_tr <- df_real_raw[idx_tr, ]
df_te <- df_real_raw[-idx_tr, ]

# Compute outcome threshold (75th pct math1) and priority cutoff (20th pct readk) on TRAINING split
math_q75  <- quantile(df_tr$math1, 0.75, na.rm = TRUE)
score_q20 <- quantile(df_tr$past_score, 0.20, na.rm = TRUE)

df_tr <- df_tr %>%
  mutate(
    Y                 = ifelse(math1 >= math_q75, 1, 0),
    critical_override = as.numeric(income_level == 1 & past_score <= score_q20)
  )

df_te <- df_te %>%
  mutate(
    Y                 = ifelse(math1 >= math_q75, 1, 0),
    critical_override = as.numeric(income_level == 1 & past_score <= score_q20)
  )

cat(sprintf("Real Data Cleaned: N_train = %d | N_test = %d students.\n", nrow(df_tr), nrow(df_te)))

# ==========================================================
# 1. DOUBLY ROBUST (DR) CATE ESTIMATION (OUT-OF-SAMPLE FIT)
# ==========================================================

cat("\nEstimating Propensity Scores & DR CATE on Real Data...\n")

# 1) Fit Nuisance Models on Training Split
prop_model <- glm(W ~ income_level + past_score + ethnicity + school_type, data = df_tr, family = binomial())
m1_y       <- glm(Y ~ income_level + past_score + ethnicity, data = df_tr %>% filter(W == 1), family = binomial())
m0_y       <- glm(Y ~ income_level + past_score + ethnicity, data = df_tr %>% filter(W == 0), family = binomial())

# 2) Construct DR Pseudo-Outcomes on Training Split to Fit Second-Stage CATE Model
e_hat_tr   <- pmax(pmin(predict(prop_model, newdata = df_tr, type = "response"), 0.90), 0.10)
mu1_hat_tr <- predict(m1_y, newdata = df_tr, type = "response")
mu0_hat_tr <- predict(m0_y, newdata = df_tr, type = "response")

df_tr$dr_pseudo <- (mu1_hat_tr - mu0_hat_tr) + 
  (df_tr$W * (df_tr$Y - mu1_hat_tr) / e_hat_tr) - 
  ((1 - df_tr$W) * (df_tr$Y - mu0_hat_tr) / (1 - e_hat_tr))

cate_model <- lm(dr_pseudo ~ income_level + past_score + I(past_score^2), data = df_tr)

# 3) Also compute evaluation DR pseudo-outcomes on test set for unbiased empirical value benchmarking
e_hat_te   <- pmax(pmin(predict(prop_model, newdata = df_te, type = "response"), 0.90), 0.10)
mu1_hat_te <- predict(m1_y, newdata = df_te, type = "response")
mu0_hat_te <- predict(m0_y, newdata = df_te, type = "response")

df_te$dr_pseudo_eval <- (mu1_hat_te - mu0_hat_te) + 
  (df_te$W * (df_te$Y - mu1_hat_te) / e_hat_te) - 
  ((1 - df_te$W) * (df_te$Y - mu0_hat_te) / (1 - e_hat_te))

# 4) Predict CATE and Uncertainty Bounds on Held-Out Evaluation Split (df_te)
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
# 2. STRICTLY BUDGET-CONSTRAINED LEXICOGRAPHIC TARGETING
#    (Addresses Comment 3: Override Respects Total Budget B)
# ==========================================================

cat(sprintf("\nApplying Strictly Budget-Constrained Targeting (Budget = %.0f%% | Metric = %s)...\n",
            TOTAL_BUDGET_FRAC * 100, RANKING_METRIC))

allocate_under_budget <- function(df, score_col, budget_frac = 0.50, min_effect = 0.00) {
  n_total      <- nrow(df)
  budget_slots <- floor(n_total * budget_frac)
  
  df_ordered <- df %>%
    arrange(desc(critical_override), desc(.data[[score_col]])) %>%
    mutate(
      priority_rank = row_number(),
      is_eligible   = (critical_override == 1) | (.data[[score_col]] > min_effect),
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

budget_cap     <- floor(nrow(df_te) * TOTAL_BUDGET_FRAC)
n_override_trt <- sum(df_te$treated == 1 & df_te$critical_override == 1)
n_cate_trt     <- sum(df_te$treated == 1 & df_te$critical_override == 0)

cat(sprintf("Total Budget Slots (B): %d | Critical Override Funded: %d | Remaining CATE Slots Filled: %d | Total Treated: %d\n",
            budget_cap, n_override_trt, n_cate_trt, sum(df_te$treated)))

# ==========================================================
# 3. EMPIRICAL SENSITIVITY ANALYSIS ACROSS UNCERTAINTY RULES
#    (Addresses Comment 2 & Comment 4: UCB vs. Point vs. LCB)
# ==========================================================

run_empirical_benchmark <- function(df, score_col, label) {
  res <- allocate_under_budget(df, score_col, TOTAL_BUDGET_FRAC, MIN_EFFECT_SIZE)
  data.frame(
    Rule_Variant          = label,
    Total_Treated         = sum(res$treated),
    Budget_Utilization    = sprintf("%.1f%%", mean(res$treated) * 100),
    Critical_Covered_Pct  = sprintf("%.1f%%", mean(res$treated[res$critical_override == 1]) * 100),
    Low_Income_Share_Pct  = sprintf("%.1f%%", mean(res$income_level[res$treated == 1] == 1) * 100),
    Est_DR_Gain_Per_Treat = round(mean(res$dr_pseudo_eval[res$treated == 1]) * 100, 2)
  )
}

star_sensitivity_table <- bind_rows(
  run_empirical_benchmark(df_te, "cate_upper", "1. Exploratory Upper Bound (80% UCB + Override)"),
  run_empirical_benchmark(df_te, "cate_est",   "2. Point Estimate CATE (Raw CATE + Override)"),
  run_empirical_benchmark(df_te, "cate_lower", "3. Conservative Lower Bound (80% LCB + Override)")
)

cat("\n========== REAL DATA SENSITIVITY ANALYSIS (COMMENT 4) ==========\n")
print(knitr::kable(star_sensitivity_table))
cat("================================================================\n")

# ==========================================================
# 4. K-MEANS CLUSTERING & REAL DATA SEGMENTATION
# ==========================================================

cat("\nSegmenting Real Data Beneficiaries via K-Means Clustering...\n")

cluster_features <- cbind(
  scale(df_te$past_score),
  scale(df_te$income_level),
  scale(df_te$ranking_score)
)

km_res        <- kmeans(cluster_features, centers = 4, nstart = 25)
df_te$cluster <- factor(km_res$cluster)

# Global rank strictly based on the active ranking_score for consistent plotting
df_te <- df_te %>%
  arrange(desc(ranking_score)) %>%
  mutate(student_rank = row_number())

# ==========================================================
# 5. REAL DATA SUMMARY & EXPORT
# ==========================================================

cluster_summary <- df_te %>%
  group_by(cluster) %>%
  summarise(
    Student_Count           = n(),
    Low_Income_Ratio        = round(mean(income_level == 1) * 100, 1),
    Avg_Past_Read_Score     = round(mean(past_score), 1),
    CATE_Point_Mean_Pct     = round(mean(cate_est) * 100, 2),
    CATE_Upper_Mean_Pct     = round(mean(cate_upper) * 100, 2),
    Critical_Override_Count = sum(critical_override),
    Override_Treated_Count  = sum(treated == 1 & critical_override == 1),
    CATE_Treated_Count      = sum(treated == 1 & critical_override == 0),
    Total_Support_Pct       = round(mean(treated) * 100, 1)
  ) %>%
  ungroup()

# Figure: Budget-Constrained Allocation Breakdown
p_policy <- ggplot(df_te, aes(x = student_rank, y = ranking_score * 100, fill = alloc_reason)) +
  geom_bar(stat = "identity", width = 1) +
  geom_hline(yintercept = MIN_EFFECT_SIZE * 100, linetype = "dashed", color = "red", linewidth = 0.8) +
  theme_minimal(base_size = 12) +
  labs(
    title = "STAR Real Data Allocation: DR CATE Ranking & Priority Override",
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

ggsave("real_star_welfare_policy_cutoff_revised.pdf", plot = p_policy, width = 8, height = 6)
write.csv(cluster_summary, "real_star_cluster_summary_revised.csv", row.names = FALSE)
write.csv(star_sensitivity_table, "real_star_sensitivity_revised.csv", row.names = FALSE)
write.csv(df_te, "real_star_test_predictions_revised.csv", row.names = FALSE)

cat("\n=================== REAL DATA SUMMARY TABLE ===================\n")
print(knitr::kable(cluster_summary))
cat("===============================================================\n")
