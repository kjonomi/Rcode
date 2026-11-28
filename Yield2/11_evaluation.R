###############################################################
#
# Project:
# An Affine Transformer--CNN--BiLSTM Framework with
# Adaptive Experience Replay for Yield-Curve Forecasting 
# and Financial Decision Making
#
# File:
# 11_evaluation.R
#
# Purpose:
#   1. Audit & reconcile sample observations using SEQUENCE_CONFIG
#   2. Verify canonical 6-maturity structure from 04_sequence_generation.R
#   3. Auto-verify target scale (Yield Levels vs. Yield Changes) across all models
#   4. Audit numerical adjustments (explicitly log any non-finite/extreme values)
#   5. Fit calibrated Random Walk & Diebold-Li DNS benchmarks on LEVELS
#   6. Calculate zero-min baseline RMSE Regret, Theil's U, & Directional Accuracy
#   7. Conduct time-aligned Diebold--Mariano tests with Newey-West HAC
#   8. Export verified current_yield (y_{t-1}) and forecasts for 15_financial_decision.R
#
###############################################################

rm(list = ls())
options(stringsAsFactors = FALSE)
set.seed(123)

cat("\n============================================================\n")
cat("11_evaluation.R\n")
cat("Yield Curve Forecast Evaluation & Benchmark Verification\n")
cat("============================================================\n")


###############################################################
# 1. REQUIRED PACKAGES
###############################################################

required_packages <- c(
  "tidyverse",
  "ggplot2",
  "forecast",
  "sandwich",
  "lmtest"
)

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}


###############################################################
# 2. FILE LOCATIONS
###############################################################

DATA_FILE    <- "04_SequenceData.RData"
UNIFORM_FILE <- "08_uniform_predictions.RData"
ENTROPY_FILE <- "09_entropy_predictions.RData"
PER_FILE     <- "10_PER_predictions.RData"

OUTPUT_FILE          <- "11_Evaluation_Results.RData"
DETAILED_OUTPUT_FILE <- "11_Detailed_Test_Forecasts.RData"
OUTPUT_DIR           <- "Evaluation_Results"

if (!dir.exists(OUTPUT_DIR)) {
  dir.create(OUTPUT_DIR, recursive = TRUE)
}


###############################################################
# 3. GLOBAL DEFINITIONS & MATURITIES
###############################################################

YIELD_NAMES <- c("DTB3", "DGS2", "DGS5", "DGS7", "DGS10", "DGS30")

MATURITIES_YEARS <- c(
  DTB3  = 0.25,
  DGS2  = 2.0,
  DGS5  = 5.0,
  DGS7  = 7.0,
  DGS10 = 10.0,
  DGS30 = 30.0
)

# Diebold-Li (2006) decay parameter:
# lambda = 0.0609 for maturities in MONTHS -> 0.0609 * 12 = 0.7308 in YEARS
DNS_LAMBDA_YEARS <- 0.0609 * 12

FACTOR_NAMES    <- c("EconomicLevel", "EconomicSlope", "EconomicCurvature")
VOLATILITY_NAME <- "Volatility"

N_YIELDS  <- length(YIELD_NAMES)
N_FACTORS <- length(FACTOR_NAMES)


###############################################################
# 4. LOAD & AUDIT SEQUENCE DATA (04_sequence_generation.R)
###############################################################

if (!file.exists(DATA_FILE)) {
  stop(paste("Required sequence data file not found:", DATA_FILE))
}

cat("\nLoading sequence data and verifying canonical structure...\n")
load(DATA_FILE)

required_seq_objects <- c(
  "Y_yield_train", "Y_yield_valid", "Y_yield_test",
  "Y_yield_prev_train", "Y_yield_prev_valid", "Y_yield_prev_test",
  "Y_factor_train", "Y_factor_valid", "Y_factor_test",
  "Y_vol_train", "Y_vol_valid", "Y_vol_test",
  "DATES_train", "DATES_valid", "DATES_test"
)

missing_seq <- setdiff(required_seq_objects, ls())
if (length(missing_seq) > 0L || ncol(as.matrix(Y_yield_train)) != N_YIELDS) {
  stop(paste0(
    "STALE OR INCOMPATIBLE 04_SequenceData.RData DETECTED!\n",
    "Y_yield_train currently has ", ncol(as.matrix(Y_yield_train)), " columns (expected 6), ",
    "and missing canonical objects: ", paste(missing_seq, collapse = ", "), ".\n",
    "ACTION REQUIRED: Run 04_sequence_generation.R first to regenerate 04_SequenceData.RData."
  ))
}

n_tr <- nrow(Y_yield_train)
n_va <- nrow(Y_yield_valid)
n_te <- nrow(Y_yield_test)
total_seq_obs <- n_tr + n_va + n_te

win_size <- if (exists("WINDOW_SIZE")) as.integer(WINDOW_SIZE) else 20L
horizon  <- if (exists("FORECAST_HORIZON")) as.integer(FORECAST_HORIZON) else 1L
lags_dropped <- win_size + horizon - 1L
raw_obs <- total_seq_obs + lags_dropped

sample_audit <- data.frame(
  Raw_Observations      = raw_obs,
  Window_Size           = win_size,
  Forecast_Horizon      = horizon,
  Initial_Obs_Dropped   = lags_dropped,
  Effective_Sequences   = total_seq_obs,
  Train_Obs             = n_tr,
  Valid_Obs             = n_va,
  Test_Obs              = n_te,
  Train_Start           = as.character(min(DATES_train)),
  Train_End             = as.character(max(DATES_train)),
  Valid_Start           = as.character(min(DATES_valid)),
  Valid_End             = as.character(max(DATES_valid)),
  Test_Start            = as.character(min(DATES_test)),
  Test_End              = as.character(max(DATES_test)),
  stringsAsFactors      = FALSE
)

cat(sprintf(
  "Sample Audit: Raw=%d | Initial Dropped=%d (Window=%d, h=%d) | Effective=%d (Train=%d, Valid=%d, Test=%d)\n",
  raw_obs, lags_dropped, win_size, horizon, total_seq_obs, n_tr, n_va, n_te
))
cat(sprintf(
  "Date Ranges: Train [%s to %s] | Valid [%s to %s] | Test [%s to %s]\n",
  sample_audit$Train_Start, sample_audit$Train_End,
  sample_audit$Valid_Start, sample_audit$Valid_End,
  sample_audit$Test_Start,  sample_audit$Test_End
))


###############################################################
# 5. CONVERT TARGET OBJECTS & VERIFY LEVEL/CHANGE MATRICES
###############################################################

to_numeric_matrix <- function(x, expected_cols, target_colnames, obj_label) {
  if (is.null(x)) stop(paste("Object is NULL:", obj_label))
  if (is.data.frame(x)) {
    if (all(target_colnames %in% names(x))) {
      x <- x[, target_colnames, drop = FALSE]
    } else {
      is_num <- vapply(x, is.numeric, logical(1))
      x <- x[, is_num, drop = FALSE]
    }
    mat <- as.matrix(x)
  } else if (is.vector(x) && !is.list(x)) {
    mat <- matrix(as.numeric(x), ncol = 1L)
  } else {
    mat <- as.matrix(x)
  }
  storage.mode(mat) <- "double"
  if (ncol(mat) != expected_cols) {
    stop(sprintf("Dimension mismatch in %s: got %d cols, expected %d.",
                 obj_label, ncol(mat), expected_cols))
  }
  colnames(mat) <- target_colnames
  mat
}

# Yield LEVELS at target time t (y_t)
Y_level_train_matrix <- to_numeric_matrix(Y_yield_train, N_YIELDS, YIELD_NAMES, "Y_yield_train")
Y_level_valid_matrix <- to_numeric_matrix(Y_yield_valid, N_YIELDS, YIELD_NAMES, "Y_yield_valid")
Y_level_test_matrix  <- to_numeric_matrix(Y_yield_test,  N_YIELDS, YIELD_NAMES, "Y_yield_test")

# Yield LEVELS at input end time t-1 (y_{t-1})
Y_prev_train_matrix  <- to_numeric_matrix(Y_yield_prev_train, N_YIELDS, YIELD_NAMES, "Y_yield_prev_train")
Y_prev_valid_matrix  <- to_numeric_matrix(Y_yield_prev_valid, N_YIELDS, YIELD_NAMES, "Y_yield_prev_valid")
Y_prev_test_matrix   <- to_numeric_matrix(Y_yield_prev_test,  N_YIELDS, YIELD_NAMES, "Y_yield_prev_test")

# Realized 1-step yield CHANGES (Delta y_t = y_t - y_{t-1})
Y_diff_train_matrix  <- Y_level_train_matrix - Y_prev_train_matrix
Y_diff_valid_matrix  <- Y_level_valid_matrix - Y_prev_valid_matrix
Y_diff_test_matrix   <- Y_level_test_matrix  - Y_prev_test_matrix

# Factor & Volatility targets
Y_factor_train_matrix <- to_numeric_matrix(Y_factor_train, N_FACTORS, FACTOR_NAMES, "Y_factor_train")
Y_factor_valid_matrix <- to_numeric_matrix(Y_factor_valid, N_FACTORS, FACTOR_NAMES, "Y_factor_valid")
Y_factor_test_matrix  <- to_numeric_matrix(Y_factor_test,  N_FACTORS, FACTOR_NAMES, "Y_factor_test")

Y_vol_train_matrix <- to_numeric_matrix(Y_vol_train, 1L, VOLATILITY_NAME, "Y_vol_train")
Y_vol_valid_matrix <- to_numeric_matrix(Y_vol_valid, 1L, VOLATILITY_NAME, "Y_vol_valid")
Y_vol_test_matrix  <- to_numeric_matrix(Y_vol_test,  1L, VOLATILITY_NAME, "Y_vol_test")


###############################################################
# 6. LOAD MODEL PREDICTIONS & AUTO-VERIFY LEVEL VS. CHANGE SCALE
###############################################################

cat("\nLoading model prediction files and auditing numerical bounds...\n")
if (!file.exists(UNIFORM_FILE)) stop(paste("Missing prediction file:", UNIFORM_FILE))
if (!file.exists(ENTROPY_FILE)) stop(paste("Missing prediction file:", ENTROPY_FILE))
if (!file.exists(PER_FILE))     stop(paste("Missing prediction file:", PER_FILE))

load(UNIFORM_FILE)
load(ENTROPY_FILE)
load(PER_FILE)

numeric_audit_log <- data.frame()

extract_prediction_component <- function(prediction_object, model_label, component_name,
                                         expected_rows, expected_cols, target_colnames,
                                         max_bound = NULL) {
  if (is.null(prediction_object)) {
    stop(paste("Prediction object is NULL for:", component_name))
  }
  possible_names <- c(component_name, tolower(component_name), toupper(component_name))
  found_name <- intersect(possible_names, names(prediction_object))
  
  if (length(found_name) > 0) {
    raw_val <- prediction_object[[found_name[1]]]
  } else {
    stop(paste("Could not find prediction component:", component_name))
  }
  
  value <- to_numeric_matrix(raw_val, expected_cols, target_colnames,
                             paste0(model_label, ":", component_name))
  
  if (nrow(value) != expected_rows) {
    stop(sprintf(
      "%s (%s) has %d rows, but Y_yield_test has %d rows. Re-run training/prediction scripts on current 04_SequenceData.RData.",
      model_label, component_name, nrow(value), expected_rows
    ))
  }
  
  n_nonfinite <- sum(!is.finite(value))
  if (n_nonfinite > 0) {
    warning(sprintf("[%s - %s] Replaced %d non-finite values with 0.",
                    model_label, component_name, n_nonfinite))
    value[!is.finite(value)] <- 0
  }
  
  n_clipped <- 0L
  if (!is.null(max_bound) && is.finite(max_bound)) {
    n_clipped <- sum(abs(value) > max_bound)
    if (n_clipped > 0) {
      message(sprintf("[%s - %s] Capped %d entries exceeding +/-%.2f.",
                      model_label, component_name, n_clipped, max_bound))
      value <- pmax(pmin(value, max_bound), -max_bound)
    }
  }
  
  numeric_audit_log <<- rbind(
    numeric_audit_log,
    data.frame(
      Model          = model_label,
      Component      = component_name,
      Total_Cells    = length(value),
      NonFinite_Fix  = n_nonfinite,
      Outliers_Fixed = n_clipped,
      Min_Val        = min(value),
      Max_Val        = max(value),
      stringsAsFactors = FALSE
    )
  )
  
  value
}

n_test_rows <- nrow(Y_level_test_matrix)

raw_uniform_yield <- extract_prediction_component(prediction_uniform, "Uniform", "Affine_Pricing", n_test_rows, N_YIELDS, YIELD_NAMES)
uniform_factor    <- extract_prediction_component(prediction_uniform, "Uniform", "Affine_Factors", n_test_rows, N_FACTORS, FACTOR_NAMES)
uniform_vol       <- extract_prediction_component(prediction_uniform, "Uniform", "Volatility",     n_test_rows, 1L, VOLATILITY_NAME)

raw_entropy_yield <- extract_prediction_component(prediction_entropy, "Entropy", "Affine_Pricing", n_test_rows, N_YIELDS, YIELD_NAMES)
entropy_factor    <- extract_prediction_component(prediction_entropy, "Entropy", "Affine_Factors", n_test_rows, N_FACTORS, FACTOR_NAMES)
entropy_vol       <- extract_prediction_component(prediction_entropy, "Entropy", "Volatility",     n_test_rows, 1L, VOLATILITY_NAME)

raw_PER_yield     <- extract_prediction_component(prediction_PER,     "PER",     "Affine_Pricing", n_test_rows, N_YIELDS, YIELD_NAMES)
PER_factor        <- extract_prediction_component(prediction_PER,     "PER",     "Affine_Factors", n_test_rows, N_FACTORS, FACTOR_NAMES)
PER_vol           <- extract_prediction_component(prediction_PER,     "PER",     "Volatility",     n_test_rows, 1L, VOLATILITY_NAME)

# Detect whether Affine_Pricing outputs yield LEVELS (y_hat_t) or yield CHANGES (Delta_y_hat_t)
# Note: Forecast error (y_t - y_hat_t) == (Delta_y_t - Delta_y_hat_t) when y_hat_t = y_{t-1} + Delta_y_hat_t
align_to_level_and_diff <- function(pred_mat, y_prev_mat, y_level_mat, y_diff_mat, label) {
  err_as_level <- sqrt(mean((y_level_mat - pred_mat)^2))
  err_as_diff  <- sqrt(mean((y_diff_mat  - pred_mat)^2))
  if (err_as_level <= err_as_diff) {
    cat(sprintf("  [%s] Detected LEVEL forecasts (Level RMSE=%.4f vs Diff RMSE=%.4f)\n",
                label, err_as_level, err_as_diff))
    list(level = pred_mat, diff = pred_mat - y_prev_mat)
  } else {
    cat(sprintf("  [%s] Detected CHANGE forecasts (Diff RMSE=%.4f vs Level RMSE=%.4f)\n",
                label, err_as_diff, err_as_level))
    list(level = y_prev_mat + pred_mat, diff = pred_mat)
  }
}

cat("\nVerifying forecast target scale (Levels vs. Changes):\n")
uniform_aligned <- align_to_level_and_diff(raw_uniform_yield, Y_prev_test_matrix, Y_level_test_matrix, Y_diff_test_matrix, "Uniform")
entropy_aligned <- align_to_level_and_diff(raw_entropy_yield, Y_prev_test_matrix, Y_level_test_matrix, Y_diff_test_matrix, "Entropy")
PER_aligned     <- align_to_level_and_diff(raw_PER_yield,     Y_prev_test_matrix, Y_level_test_matrix, Y_diff_test_matrix, "PER")

print(numeric_audit_log)


###############################################################
# 7. FIT RIGOROUS BENCHMARKS (RANDOM WALK & DIEBOLD-LI DNS)
###############################################################

cat("\nFitting Classical Benchmarks (Random Walk & Diebold-Li DNS on Yield Levels)...\n")

# Benchmark 1: Random Walk (No-change forecast: hat_y_t = y_{t-1}, hat_Delta_y_t = 0)
rw_level <- Y_prev_test_matrix
rw_diff  <- matrix(0, nrow = n_test_rows, ncol = N_YIELDS)
colnames(rw_level) <- colnames(rw_diff) <- YIELD_NAMES

# Benchmark 2: Diebold & Li (2006) Dynamic Nelson-Siegel (DNS)
# Estimated strictly on pre-test yield LEVELS (Train + Valid) via OLS cross-sections + VAR(1)
fit_dns_benchmark <- function(Y_lvl_hist, Y_lvl_prev_test, mats_years = MATURITIES_YEARS,
                              lambda = DNS_LAMBDA_YEARS) {
  tau <- as.numeric(mats_years)
  x   <- lambda * tau
  l1  <- rep(1, length(tau))
  l2  <- (1 - exp(-x)) / x
  l3  <- l2 - exp(-x)
  L   <- cbind(l1, l2, l3)
  
  beta_hist <- t(apply(Y_lvl_hist, 1, function(y) {
    as.numeric(qr.solve(L, y))
  }))
  
  n_h <- nrow(beta_hist)
  X_var <- cbind(1, beta_hist[1:(n_h - 1), , drop = FALSE])
  Y_var <- beta_hist[2:n_h, , drop = FALSE]
  fit_var <- lm.fit(x = X_var, y = Y_var)
  coef_mat <- fit_var$coefficients
  
  pred_level <- matrix(0, nrow = nrow(Y_lvl_prev_test), ncol = ncol(Y_lvl_prev_test))
  
  for (i in seq_len(nrow(Y_lvl_prev_test))) {
    y_curr <- Y_lvl_prev_test[i, ]
    beta_curr <- as.numeric(qr.solve(L, y_curr))
    beta_next_hat <- as.numeric(c(1, beta_curr) %*% coef_mat)
    pred_level[i, ] <- as.numeric(L %*% beta_next_hat)
  }
  
  pred_level[!is.finite(pred_level)] <- Y_lvl_prev_test[!is.finite(pred_level)]
  colnames(pred_level) <- colnames(Y_lvl_prev_test)
  list(level = pred_level, diff = pred_level - Y_lvl_prev_test)
}

Y_level_in_sample <- rbind(Y_level_train_matrix, Y_level_valid_matrix)

dns_aligned <- fit_dns_benchmark(
  Y_lvl_hist      = Y_level_in_sample,
  Y_lvl_prev_test = Y_prev_test_matrix,
  mats_years      = MATURITIES_YEARS,
  lambda          = DNS_LAMBDA_YEARS
)


###############################################################
# 8. AGGREGATE PREDICTION LISTS (LEVELS & CHANGES)
###############################################################

# Note: Because y_t - y_hat_t == Delta_y_t - Delta_y_hat_t, RMSE and MAE are identical
# whether evaluated on levels or changes; directional accuracy is evaluated on changes.
yield_level_predictions <- list(
  Uniform    = uniform_aligned$level,
  Entropy    = entropy_aligned$level,
  PER        = PER_aligned$level,
  RandomWalk = rw_level,
  DNS        = dns_aligned$level
)

yield_diff_predictions <- list(
  Uniform    = uniform_aligned$diff,
  Entropy    = entropy_aligned$diff,
  PER        = PER_aligned$diff,
  RandomWalk = rw_diff,
  DNS        = dns_aligned$diff
)

factor_predictions <- list(
  Uniform = uniform_factor,
  Entropy = entropy_factor,
  PER     = PER_factor
)

vol_predictions <- list(
  Uniform = uniform_vol,
  Entropy = entropy_vol,
  PER     = PER_vol
)


###############################################################
# 9. METRIC COMPUTATION FUNCTIONS (NA-SAFE & ROBUST)
###############################################################

RMSE <- function(actual, predicted) {
  keep <- is.finite(actual) & is.finite(predicted)
  if (!any(keep)) return(NA_real_)
  sqrt(mean((actual[keep] - predicted[keep])^2))
}

MAE <- function(actual, predicted) {
  keep <- is.finite(actual) & is.finite(predicted)
  if (!any(keep)) return(NA_real_)
  mean(abs(actual[keep] - predicted[keep]))
}

DirAcc <- function(actual_diff, predicted_diff) {
  keep <- is.finite(actual_diff) & is.finite(predicted_diff) & (abs(actual_diff) > 1e-8)
  if (!any(keep)) return(NA_real_)
  mean(sign(actual_diff[keep]) == sign(predicted_diff[keep])) * 100
}

Bias <- function(actual, predicted) {
  keep <- is.finite(actual) & is.finite(predicted)
  if (!any(keep)) return(NA_real_)
  mean(predicted[keep] - actual[keep])
}

safe_mean <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) == 0) return(NA_real_)
  mean(x)
}


###############################################################
# 10. EVALUATE YIELD FORECASTS & COMPUTE RMSE REGRET / THEIL U
###############################################################

cat("\nEvaluating Yield Forecasts, RMSE Regret, and Theil's U...\n")

results_yield <- data.frame()

for (model_name in names(yield_level_predictions)) {
  pred_lvl_mat  <- yield_level_predictions[[model_name]]
  pred_diff_mat <- yield_diff_predictions[[model_name]]
  
  for (j in seq_len(N_YIELDS)) {
    act_lvl   <- Y_level_test_matrix[, j]
    pred_lvl  <- pred_lvl_mat[, j]
    act_diff  <- Y_diff_test_matrix[, j]
    pred_diff <- pred_diff_mat[, j]
    rw_lvl    <- rw_level[, j]
    
    rmse_val <- RMSE(act_lvl, pred_lvl)
    rw_rmse  <- RMSE(act_lvl, rw_lvl)
    
    results_yield <- rbind(
      results_yield,
      data.frame(
        Model       = model_name,
        Maturity    = YIELD_NAMES[j],
        RMSE        = rmse_val,
        MAE         = MAE(act_lvl, pred_lvl),
        Theil_U     = rmse_val / rw_rmse,
        Dir_Acc_Pct = DirAcc(act_diff, pred_diff),
        Bias        = Bias(act_lvl, pred_lvl),
        stringsAsFactors = FALSE
      )
    )
  }
}

results_yield <- results_yield %>%
  dplyr::group_by(Maturity) %>%
  dplyr::mutate(RMSE_Regret = RMSE - min(RMSE, na.rm = TRUE)) %>%
  dplyr::ungroup()


###############################################################
# 11. EVALUATE FACTOR & VOLATILITY FORECASTS
###############################################################

results_factor <- data.frame()
for (model_name in names(factor_predictions)) {
  pred_mat <- factor_predictions[[model_name]]
  for (j in seq_len(N_FACTORS)) {
    act  <- Y_factor_test_matrix[, j]
    pred <- pred_mat[, j]
    results_factor <- rbind(
      results_factor,
      data.frame(
        Model  = model_name,
        Factor = FACTOR_NAMES[j],
        RMSE   = RMSE(act, pred),
        MAE    = MAE(act, pred),
        Bias   = Bias(act, pred),
        stringsAsFactors = FALSE
      )
    )
  }
}

results_vol <- data.frame()
for (model_name in names(vol_predictions)) {
  pred_mat <- vol_predictions[[model_name]]
  act  <- as.numeric(Y_vol_test_matrix[, 1])
  pred <- as.numeric(pred_mat[, 1])
  results_vol <- rbind(
    results_vol,
    data.frame(
      Model = model_name,
      RMSE  = RMSE(act, pred),
      MAE   = MAE(act, pred),
      Bias  = Bias(act, pred),
      stringsAsFactors = FALSE
    )
  )
}


###############################################################
# 12. AFFINE CONSISTENCY & SHAPE FIDELITY
###############################################################

cat("\nEvaluating Affine Consistency & Yield Curve Shape Fidelity...\n")

Affine_Consistency_Results <- data.frame()
for (model_name in c("Uniform", "Entropy", "PER")) {
  f_pred <- factor_predictions[[model_name]]
  y_pred <- yield_level_predictions[[model_name]]
  
  f_sig <- rowMeans(abs(f_pred), na.rm = TRUE)
  y_sig <- rowMeans(abs(y_pred), na.rm = TRUE)
  corr_val <- suppressWarnings(cor(f_sig, y_sig, use = "complete.obs"))
  
  act_slope  <- Y_level_test_matrix[, "DGS30"] - Y_level_test_matrix[, "DTB3"]
  pred_slope <- y_pred[, "DGS30"] - y_pred[, "DTB3"]
  slope_corr <- suppressWarnings(cor(act_slope, pred_slope, use = "complete.obs"))
  
  Affine_Consistency_Results <- rbind(
    Affine_Consistency_Results,
    data.frame(
      Model                      = model_name,
      Factor_Yield_Correlation   = ifelse(is.finite(corr_val), corr_val, NA_real_),
      Slope_Fidelity_Correlation = ifelse(is.finite(slope_corr), slope_corr, NA_real_),
      stringsAsFactors = FALSE
    )
  )
}


###############################################################
# 13. DIEBOLD--MARIANO TESTS (TIME-ALIGNED NW HAC)
###############################################################

cat("\nRunning Diebold-Mariano Tests (Newey-West NW HAC, lag=5)...\n")

DM_test_series <- function(d_vec, h = 5) {
  d <- as.numeric(d_vec[is.finite(d_vec)])
  if (length(d) < 10) return(data.frame(DM = NA_real_, p_value = NA_real_))
  
  fit <- lm(d ~ 1)
  var_nw <- tryCatch(
    as.numeric(sandwich::NeweyWest(fit, lag = h, prewhite = FALSE, adjust = TRUE)),
    error = function(e) NA_real_
  )
  
  if (!is.finite(var_nw) || var_nw <= 0) {
    return(data.frame(DM = NA_real_, p_value = NA_real_))
  }
  
  dm_stat <- mean(d) / sqrt(var_nw)
  p_val   <- 2 * stats::pnorm(-abs(dm_stat))
  data.frame(DM = dm_stat, p_value = p_val)
}

model_pairs <- list(
  c("PER", "Uniform"),
  c("PER", "Entropy"),
  c("PER", "RandomWalk"),
  c("PER", "DNS"),
  c("Uniform", "RandomWalk"),
  c("Uniform", "DNS")
)

DM_summary_list <- list()
for (i in seq_along(model_pairs)) {
  m1 <- model_pairs[[i]][1]
  m2 <- model_pairs[[i]][2]
  
  e1_mat <- Y_level_test_matrix - yield_level_predictions[[m1]]
  e2_mat <- Y_level_test_matrix - yield_level_predictions[[m2]]
  
  d_panel <- rowMeans(e1_mat^2 - e2_mat^2, na.rm = TRUE)
  res <- DM_test_series(d_panel, h = 5)
  res$Maturity <- "Panel_Mean"
  res$Model_1  <- m1
  res$Model_2  <- m2
  DM_summary_list[[length(DM_summary_list) + 1]] <- res
  
  for (j in seq_len(N_YIELDS)) {
    d_mat <- e1_mat[, j]^2 - e2_mat[, j]^2
    res_j <- DM_test_series(d_mat, h = 5)
    res_j$Maturity <- YIELD_NAMES[j]
    res_j$Model_1  <- m1
    res_j$Model_2  <- m2
    DM_summary_list[[length(DM_summary_list) + 1]] <- res_j
  }
}

DM_summary <- dplyr::bind_rows(DM_summary_list) %>%
  dplyr::select(Maturity, Model_1, Model_2, DM, p_value)


###############################################################
# 14. DETAILED TEST FORECASTS & VERIFIED CURRENT YIELDS
###############################################################

cat("\nConstructing Detailed Forecasts and Verified Current Yield Objects...\n")

test_dates <- as.Date(DATES_test)

make_yield_prediction_table <- function(model_name, actual_level_mat, pred_level_mat,
                                        actual_diff_mat, pred_diff_mat, dates) {
  n <- nrow(actual_level_mat)
  output <- data.frame(
    TestIndex = seq_len(n),
    Date      = dates,
    Model     = model_name,
    stringsAsFactors = FALSE
  )
  for (j in seq_len(N_YIELDS)) {
    output[[paste0("Actual_", YIELD_NAMES[j])]]          <- actual_diff_mat[, j]
    output[[paste0("Predicted_", YIELD_NAMES[j])]]       <- pred_diff_mat[, j]
    output[[paste0("Actual_Level_", YIELD_NAMES[j])]]    <- actual_level_mat[, j]
    output[[paste0("Predicted_Level_", YIELD_NAMES[j])]] <- pred_level_mat[, j]
  }
  output
}

test_yield_predictions <- dplyr::bind_rows(
  lapply(names(yield_level_predictions), function(m) {
    make_yield_prediction_table(
      m,
      Y_level_test_matrix,
      yield_level_predictions[[m]],
      Y_diff_test_matrix,
      yield_diff_predictions[[m]],
      test_dates
    )
  })
)

# Verified pre-decision yield levels at t-1 (Y_yield_prev_test) for 15_financial_decision.R
current_yield <- data.frame(
  TestIndex = seq_len(n_test_rows),
  Date      = test_dates,
  Y_prev_test_matrix,
  stringsAsFactors = FALSE
)

Y_yield_test_matrix <- Y_diff_test_matrix


###############################################################
# 15. SAVE EVALUATION ARTIFACTS
###############################################################

cat("\nSaving verified evaluation artifacts to disk...\n")

Final_Table <- results_yield %>%
  dplyr::group_by(Model) %>%
  dplyr::summarise(
    Mean_RMSE       = safe_mean(RMSE),
    Mean_MAE        = safe_mean(MAE),
    Mean_Theil_U    = safe_mean(Theil_U),
    Mean_DirAcc_Pct = safe_mean(Dir_Acc_Pct),
    Mean_Bias       = safe_mean(Bias),
    Mean_Regret     = safe_mean(RMSE_Regret),
    .groups         = "drop"
  ) %>%
  dplyr::arrange(Mean_RMSE)

print(Final_Table)

save(
  sample_audit,
  numeric_audit_log,
  results_yield,
  results_factor,
  results_vol,
  Affine_Consistency_Results,
  DM_summary,
  Final_Table,
  file = file.path(OUTPUT_DIR, OUTPUT_FILE)
)

save(
  test_yield_predictions,
  current_yield,
  Y_yield_test_matrix,
  Y_level_test_matrix,
  Y_prev_test_matrix,
  test_dates,
  file = file.path(OUTPUT_DIR, DETAILED_OUTPUT_FILE)
)

write.csv(sample_audit,      file.path(OUTPUT_DIR, "11_Sample_Audit.csv"),          row.names = FALSE)
write.csv(numeric_audit_log, file.path(OUTPUT_DIR, "11_Numeric_Audit_Log.csv"),     row.names = FALSE)
write.csv(results_yield,     file.path(OUTPUT_DIR, "11_Yield_RMSE_by_Maturity.csv"), row.names = FALSE)
write.csv(Final_Table,       file.path(OUTPUT_DIR, "11_Model_Performance.csv"),     row.names = FALSE)
write.csv(DM_summary,        file.path(OUTPUT_DIR, "11_DM_Tests_NW.csv"),           row.names = FALSE)

cat("\n============================================================\n")
cat("11_evaluation.R COMPLETED SUCCESSFULLY\n")
cat("Results saved to:", file.path(OUTPUT_DIR, OUTPUT_FILE), "\n")
cat("Detailed forecasts saved to:", file.path(OUTPUT_DIR, DETAILED_OUTPUT_FILE), "\n")
cat("============================================================\n")
