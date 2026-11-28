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
#   1. Audit & reconcile sample observations (742 raw vs 739 effective)
#   2. Audit numerical adjustments (explicitly log any non-finite/extreme values)
#   3. Evaluate out-of-sample yield forecasts across six maturities
#   4. Evaluate affine-factor and volatility predictions
#   5. Fit properly calibrated Random Walk & Diebold-Li DNS benchmarks on LEVELS
#   6. Calculate zero-min baseline RMSE Regret & Directional Accuracy
#   7. Conduct properly aligned Diebold--Mariano tests (per-maturity & panel NW HAC)
#   8. Reconstruct verified test-period yield levels (no silent 4.00% fallback)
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

# Explicit maturities in YEARS for Nelson-Siegel factor loadings
MATURITIES_YEARS <- c(
  DTB3  = 0.25,
  DGS2  = 2.0,
  DGS5  = 5.0,
  DGS7  = 7.0,
  DGS10 = 10.0,
  DGS30 = 30.0
)

# Standard Diebold-Li (2006) decay parameter:
# lambda = 0.0609 when maturity is in MONTHS -> 0.0609 * 12 = 0.7308 when in YEARS
# (Maximizes curvature loading at 30 months = 2.5 years)
DNS_LAMBDA_YEARS <- 0.0609 * 12

FACTOR_NAMES    <- c("EconomicLevel", "EconomicSlope", "EconomicCurvature")
VOLATILITY_NAME <- "Volatility"

N_YIELDS  <- length(YIELD_NAMES)
N_FACTORS <- length(FACTOR_NAMES)


###############################################################
# 4. LOAD & AUDIT SEQUENCE DATA (Addressing 742 vs 739 Split)
###############################################################

if (!file.exists(DATA_FILE)) {
  stop(paste("Required sequence data file not found:", DATA_FILE))
}

cat("\nLoading sequence data and auditing sample size...\n")
load(DATA_FILE)

n_tr  <- if (exists("Y_yield_train")) nrow(Y_yield_train) else 0
n_va  <- if (exists("Y_yield_valid")) nrow(Y_yield_valid) else 0
n_te  <- if (exists("Y_yield_test"))  nrow(Y_yield_test)  else 0
total_seq_obs <- n_tr + n_va + n_te

# Detect sequence lookback length L if saved in X_seq_train, otherwise default L = 3
L_lags <- if (exists("X_seq_train") && length(dim(X_seq_train)) == 3) {
  dim(X_seq_train)[2]
} else {
  3L
}

raw_monthly_obs <- total_seq_obs + L_lags

sample_audit <- data.frame(
  Raw_Monthly_Records   = raw_monthly_obs,
  Lookback_Lags_Dropped = L_lags,
  Effective_Sequences   = total_seq_obs,
  Train_Obs             = n_tr,
  Valid_Obs             = n_va,
  Test_Obs              = n_te,
  stringsAsFactors      = FALSE
)

cat(sprintf("Sample Audit: Raw=%d | Dropped (L=%d)=%d | Effective Sum = %d (Train=%d, Valid=%d, Test=%d)\n",
            raw_monthly_obs, L_lags, L_lags, total_seq_obs, n_tr, n_va, n_te))


###############################################################
# 5. CONVERT TARGET OBJECTS & FORCE NUMERIC
###############################################################

to_matrix <- function(x) {
  if (is.null(x)) return(NULL)
  if (is.vector(x) && !is.list(x)) return(matrix(as.numeric(x), ncol = 1))
  if (is.data.frame(x)) return(as.matrix(x))
  if (is.matrix(x)) return(x)
  if (is.array(x)) {
    d <- dim(x)
    if (length(d) == 2) return(as.matrix(x))
    if (length(d) == 3) return(matrix(x, nrow = d[1], ncol = prod(d[-1])))
  }
  as.matrix(x)
}

Y_factor_train_matrix <- to_matrix(Y_factor_train)
Y_factor_valid_matrix <- to_matrix(Y_factor_valid)
Y_factor_test_matrix  <- to_matrix(Y_factor_test)

Y_yield_train_matrix  <- to_matrix(Y_yield_train)
Y_yield_valid_matrix  <- to_matrix(Y_yield_valid)
Y_yield_test_matrix   <- to_matrix(Y_yield_test)

Y_vol_train_matrix    <- to_matrix(Y_vol_train)
Y_vol_valid_matrix    <- to_matrix(Y_vol_valid)
Y_vol_test_matrix     <- to_matrix(Y_vol_test)

storage.mode(Y_factor_train_matrix) <- "numeric"
storage.mode(Y_factor_valid_matrix) <- "numeric"
storage.mode(Y_factor_test_matrix)  <- "numeric"

storage.mode(Y_yield_train_matrix)  <- "numeric"
storage.mode(Y_yield_valid_matrix)  <- "numeric"
storage.mode(Y_yield_test_matrix)   <- "numeric"

storage.mode(Y_vol_train_matrix)    <- "numeric"
storage.mode(Y_vol_valid_matrix)    <- "numeric"
storage.mode(Y_vol_test_matrix)     <- "numeric"

colnames(Y_yield_train_matrix) <- YIELD_NAMES
colnames(Y_yield_valid_matrix) <- YIELD_NAMES
colnames(Y_yield_test_matrix)  <- YIELD_NAMES

colnames(Y_factor_train_matrix) <- FACTOR_NAMES
colnames(Y_factor_valid_matrix) <- FACTOR_NAMES
colnames(Y_factor_test_matrix)  <- FACTOR_NAMES

colnames(Y_vol_train_matrix) <- VOLATILITY_NAME
colnames(Y_vol_valid_matrix) <- VOLATILITY_NAME
colnames(Y_vol_test_matrix)  <- VOLATILITY_NAME


###############################################################
# 6. RECONSTRUCT VERIFIED YIELD LEVELS (TRAIN, VALID, TEST)
###############################################################

cat("\nVerifying yield level series for DNS & financial backtesting...\n")

# Helper to find yield level matrices in 04_SequenceData.RData
find_level_matrix <- function(candidate_names, expected_rows, expected_cols) {
  for (nm in candidate_names) {
    if (exists(nm, envir = .GlobalEnv, inherits = FALSE)) {
      obj <- to_matrix(get(nm, envir = .GlobalEnv, inherits = FALSE))
      storage.mode(obj) <- "numeric"
      if (!is.null(obj) && nrow(obj) == expected_rows && ncol(obj) == expected_cols) {
        colnames(obj) <- YIELD_NAMES
        return(obj)
      }
    }
  }
  return(NULL)
}

Y_level_train <- find_level_matrix(
  c("Y_yield_train_level", "Y_train_level", "yield_level_train", "Y_level_train"),
  n_tr, N_YIELDS
)
Y_level_valid <- find_level_matrix(
  c("Y_yield_valid_level", "Y_valid_level", "yield_level_valid", "Y_level_valid"),
  n_va, N_YIELDS
)
Y_level_test <- find_level_matrix(
  c("Y_yield_test_level", "Y_test_level", "yield_level_test", "Y_level_test"),
  n_te, N_YIELDS
)

# If full raw yield level series exists (742 or 739 rows), slice consistently
if (is.null(Y_level_train) || is.null(Y_level_valid) || is.null(Y_level_test)) {
  raw_level_candidates <- c("Y_yield_level", "yield_levels", "yield_data", "df_yields", "raw_yields")
  for (nm in raw_level_candidates) {
    if (exists(nm, envir = .GlobalEnv, inherits = FALSE)) {
      raw_obj <- get(nm, envir = .GlobalEnv, inherits = FALSE)
      if (is.data.frame(raw_obj) && all(YIELD_NAMES %in% names(raw_obj))) {
        raw_mat <- as.matrix(raw_obj[, YIELD_NAMES])
      } else {
        raw_mat <- to_matrix(raw_obj)
      }
      storage.mode(raw_mat) <- "numeric"
      if (!is.null(raw_mat) && ncol(raw_mat) == N_YIELDS) {
        if (nrow(raw_mat) == raw_monthly_obs) {
          # Drop initial L_lags to align with effective sequence targets
          eff_mat <- raw_mat[(L_lags + 1):raw_monthly_obs, , drop = FALSE]
        } else if (nrow(raw_mat) == total_seq_obs) {
          eff_mat <- raw_mat
        } else {
          eff_mat <- NULL
        }
        if (!is.null(eff_mat)) {
          Y_level_train <- eff_mat[1:n_tr, , drop = FALSE]
          Y_level_valid <- eff_mat[(n_tr + 1):(n_tr + n_va), , drop = FALSE]
          Y_level_test  <- eff_mat[(n_tr + n_va + 1):total_seq_obs, , drop = FALSE]
          colnames(Y_level_train) <- colnames(Y_level_valid) <- colnames(Y_level_test) <- YIELD_NAMES
          break
        }
      }
    }
  }
}

# Reconstruct test levels sequentially from last known validation level + realized test changes
if (is.null(Y_level_test) && !is.null(Y_level_valid)) {
  last_va <- Y_level_valid[nrow(Y_level_valid), ]
  Y_level_test <- matrix(NA_real_, nrow = n_te, ncol = N_YIELDS)
  colnames(Y_level_test) <- YIELD_NAMES
  for (i in seq_len(n_te)) {
    Y_level_test[i, ] <- if (i == 1) {
      last_va + Y_yield_test_matrix[1, ]
    } else {
      Y_level_test[i - 1, ] + Y_yield_test_matrix[i, ]
    }
  }
}

# Pre-decision yield levels at time t-1 (used as base for t -> t+1 forecasts)
if (!is.null(Y_level_valid) && !is.null(Y_level_test)) {
  current_yield_matrix <- rbind(
    Y_level_valid[nrow(Y_level_valid), , drop = FALSE],
    Y_level_test[1:(n_te - 1), , drop = FALSE]
  )
  colnames(current_yield_matrix) <- YIELD_NAMES
  cat("Verified historical yield levels successfully aligned (no synthetic fallback used).\n")
} else {
  stop(paste(
    "CRITICAL AUDIT ERROR: Historical yield level matrices were not found in", DATA_FILE,
    "\nCannot compute accurate Dynamic Nelson-Siegel forecasts or bond returns without actual yield levels.",
    "\nPlease ensure 04_SequenceData.RData exports Y_yield_train_level, Y_yield_valid_level, and Y_yield_test_level."
  ))
}


###############################################################
# 7. LOAD MODEL PREDICTION FILES & AUDIT NUMERICAL ADJUSTMENTS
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
                                         expected_rows, max_bound = NULL) {
  if (is.null(prediction_object)) {
    stop(paste("Prediction object is NULL for:", component_name))
  }
  possible_names <- c(component_name, tolower(component_name), toupper(component_name))
  found_name <- intersect(possible_names, names(prediction_object))
  
  if (length(found_name) > 0) {
    value <- prediction_object[[found_name[1]]]
  } else {
    stop(paste("Could not find prediction component:", component_name))
  }
  
  value <- to_matrix(value)
  storage.mode(value) <- "numeric"
  
  if (nrow(value) != expected_rows) {
    stop(paste(component_name, "has", nrow(value), "rows but expected", expected_rows))
  }
  
  n_nonfinite <- sum(!is.finite(value))
  if (n_nonfinite > 0) {
    warning(sprintf("[%s - %s] Replaced %d non-finite values with 0.", model_label, component_name, n_nonfinite))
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

n_test_rows <- nrow(Y_yield_test_matrix)

# Extract raw unclipped predictions first so all metrics reflect true model outputs
uniform_yield  <- extract_prediction_component(prediction_uniform, "Uniform", "Affine_Pricing", n_test_rows, max_bound = NULL)
uniform_factor <- extract_prediction_component(prediction_uniform, "Uniform", "Affine_Factors", n_test_rows, max_bound = NULL)
uniform_vol    <- extract_prediction_component(prediction_uniform, "Uniform", "Volatility",     n_test_rows, max_bound = NULL)

entropy_yield  <- extract_prediction_component(prediction_entropy, "Entropy", "Affine_Pricing", n_test_rows, max_bound = NULL)
entropy_factor <- extract_prediction_component(prediction_entropy, "Entropy", "Affine_Factors", n_test_rows, max_bound = NULL)
entropy_vol    <- extract_prediction_component(prediction_entropy, "Entropy", "Volatility",     n_test_rows, max_bound = NULL)

PER_yield      <- extract_prediction_component(prediction_PER,     "PER",     "Affine_Pricing", n_test_rows, max_bound = NULL)
PER_factor     <- extract_prediction_component(prediction_PER,     "PER",     "Affine_Factors", n_test_rows, max_bound = NULL)
PER_vol        <- extract_prediction_component(prediction_PER,     "PER",     "Volatility",     n_test_rows, max_bound = NULL)

colnames(uniform_yield)  <- colnames(entropy_yield) <- colnames(PER_yield) <- YIELD_NAMES
colnames(uniform_factor) <- colnames(entropy_factor) <- colnames(PER_factor) <- FACTOR_NAMES
colnames(uniform_vol)    <- colnames(entropy_vol) <- colnames(PER_vol) <- VOLATILITY_NAME

print(numeric_audit_log)


###############################################################
# 8. FIT RIGOROUS BENCHMARKS (RANDOM WALK & DIEBOLD-LI DNS)
###############################################################

cat("\nFitting Classical Benchmarks (Random Walk & Diebold-Li DNS on Yield Levels)...\n")

# Benchmark 1: Random Walk on Yield Levels (E[y_{t+1} | F_t] = y_t => E[Delta y_{t+1}] = 0)
rw_yield <- matrix(0, nrow = n_test_rows, ncol = N_YIELDS)
colnames(rw_yield) <- YIELD_NAMES

# Benchmark 2: Diebold & Li (2006) Dynamic Nelson-Siegel (DNS)
# Fitted strictly on YIELD LEVELS (Train + Valid), forecasting 1-step-ahead level
# via VAR(1) on latent factors (beta_1, beta_2, beta_3), then converting to yield change:
#   Delta_hat_y_{t+1} = L %*% hat_beta_{t+1|t} - y_t
fit_dns_benchmark <- function(Y_lvl_hist, Y_lvl_base_test, mats_years = MATURITIES_YEARS,
                              lambda = DNS_LAMBDA_YEARS) {
  tau <- as.numeric(mats_years)
  x   <- lambda * tau
  l1  <- rep(1, length(tau))
  l2  <- (1 - exp(-x)) / x
  l3  <- l2 - exp(-x)
  L   <- cbind(l1, l2, l3)  # 6 x 3 factor loading matrix
  
  # Step 1: Extract historical DNS factors (Level, Slope, Curvature) from yield LEVELS
  beta_hist <- t(apply(Y_lvl_hist, 1, function(y) {
    as.numeric(qr.solve(L, y))
  }))
  
  # Step 2: Estimate VAR(1) on historical DNS latent factors (no test data leakage)
  n_h <- nrow(beta_hist)
  X_var <- cbind(1, beta_hist[1:(n_h - 1), , drop = FALSE])
  Y_var <- beta_hist[2:n_h, , drop = FALSE]
  fit_var <- lm.fit(x = X_var, y = Y_var)
  coef_mat <- fit_var$coefficients  # 4 x 3
  
  # Step 3: Recursive 1-step-ahead out-of-sample forecasting on test set
  pred_diff <- matrix(0, nrow = nrow(Y_lvl_base_test), ncol = ncol(Y_lvl_base_test))
  
  for (i in seq_len(nrow(Y_lvl_base_test))) {
    # Current observed yield level y_t at decision time t
    y_curr <- Y_lvl_base_test[i, ]
    beta_curr <- as.numeric(qr.solve(L, y_curr))
    
    # 1-step-ahead factor forecast: hat_beta_{t+1|t}
    beta_next_hat <- as.numeric(c(1, beta_curr) %*% coef_mat)
    
    # Reconstruct predicted yield level hat_y_{t+1|t} and implied yield change
    y_next_hat <- as.numeric(L %*% beta_next_hat)
    pred_diff[i, ] <- y_next_hat - y_curr
  }
  
  pred_diff[!is.finite(pred_diff)] <- 0
  colnames(pred_diff) <- colnames(Y_lvl_base_test)
  pred_diff
}

# Combine Train + Valid yield levels for DNS parameter estimation (strictly pre-test)
Y_level_in_sample <- if (!is.null(Y_level_train)) {
  rbind(Y_level_train, Y_level_valid)
} else {
  Y_level_valid
}

dns_yield <- fit_dns_benchmark(
  Y_lvl_hist      = Y_level_in_sample,
  Y_lvl_base_test = current_yield_matrix,
  mats_years      = MATURITIES_YEARS,
  lambda          = DNS_LAMBDA_YEARS
)


###############################################################
# 9. AGGREGATE PREDICTION LISTS
###############################################################

yield_predictions <- list(
  Uniform    = uniform_yield,
  Entropy    = entropy_yield,
  PER        = PER_yield,
  RandomWalk = rw_yield,
  DNS        = dns_yield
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
# 10. METRIC COMPUTATION FUNCTIONS (NA-SAFE & ROBUST)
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

# Directional Accuracy (%) on non-zero yield changes
DirAcc <- function(actual, predicted) {
  keep <- is.finite(actual) & is.finite(predicted) & (abs(actual) > 1e-8)
  if (!any(keep)) return(NA_real_)
  mean(sign(actual[keep]) == sign(predicted[keep])) * 100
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
# 11. EVALUATE YIELD FORECASTS & COMPUTE RMSE REGRET / THEIL U
###############################################################

cat("\nEvaluating Yield Forecasts, RMSE Regret, and Theil's U...\n")

results_yield <- data.frame()

for (model_name in names(yield_predictions)) {
  pred_mat <- yield_predictions[[model_name]]
  for (j in seq_len(N_YIELDS)) {
    act  <- Y_yield_test_matrix[, j]
    pred <- pred_mat[, j]
    rw_p <- rw_yield[, j]
    
    rmse_val <- RMSE(act, pred)
    rw_rmse  <- RMSE(act, rw_p)
    
    results_yield <- rbind(
      results_yield,
      data.frame(
        Model       = model_name,
        Maturity    = YIELD_NAMES[j],
        RMSE        = rmse_val,
        MAE         = MAE(act, pred),
        Theil_U     = rmse_val / rw_rmse,
        Dir_Acc_Pct = DirAcc(act, pred),
        Bias        = Bias(act, pred),
        stringsAsFactors = FALSE
      )
    )
  }
}

# Zero-min baseline RMSE Regret per maturity
results_yield <- results_yield %>%
  dplyr::group_by(Maturity) %>%
  dplyr::mutate(RMSE_Regret = RMSE - min(RMSE, na.rm = TRUE)) %>%
  dplyr::ungroup()


###############################################################
# 12. EVALUATE FACTOR & VOLATILITY FORECASTS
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
# 13. AFFINE CONSISTENCY & SHAPE FIDELITY
###############################################################

cat("\nEvaluating Affine Consistency & Yield Curve Shape Fidelity...\n")

Affine_Consistency_Results <- data.frame()
for (model_name in c("Uniform", "Entropy", "PER")) {
  f_pred <- factor_predictions[[model_name]]
  y_pred <- yield_predictions[[model_name]]
  
  f_sig <- rowMeans(abs(f_pred), na.rm = TRUE)
  y_sig <- rowMeans(abs(y_pred), na.rm = TRUE)
  corr_val <- suppressWarnings(cor(f_sig, y_sig, use = "complete.obs"))
  
  act_slope  <- Y_yield_test_matrix[, "DGS30"] - Y_yield_test_matrix[, "DTB3"]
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
# 14. DIEBOLD--MARIANO TESTS (TIME-ALIGNED NW HAC)
###############################################################

cat("\nRunning Diebold-Mariano Tests (Newey-West NW HAC, lag=5)...\n")

# Tests loss differential time series d_t = L(e_{1,t}) - L(e_{2,t}) without
# concatenating across maturity boundaries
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
  
  e1_mat <- Y_yield_test_matrix - yield_predictions[[m1]]
  e2_mat <- Y_yield_test_matrix - yield_predictions[[m2]]
  
  # Cross-maturity average squared error differential at each month t (preserves time order)
  d_panel <- rowMeans(e1_mat^2 - e2_mat^2, na.rm = TRUE)
  res <- DM_test_series(d_panel, h = 5)
  res$Maturity <- "Panel_Mean"
  res$Model_1  <- m1
  res$Model_2  <- m2
  DM_summary_list[[length(DM_summary_list) + 1]] <- res
  
  # Individual maturity DM tests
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
# 15. DETAILED TEST FORECASTS & CURRENT YIELD CONSTRUCTION
###############################################################

cat("\nConstructing Detailed Forecasts and Verified Current Yield Objects...\n")

find_test_dates <- function(n_expected) {
  candidate_names <- c("test_dates", "dates_test", "Date_test", "date_test", "dates")
  for (nm in candidate_names) {
    if (exists(nm, envir = .GlobalEnv, inherits = FALSE)) {
      x <- get(nm, envir = .GlobalEnv, inherits = FALSE)
      d <- suppressWarnings(as.Date(x))
      if (!is.null(d) && length(d) == n_expected && sum(!is.na(d)) > 0) return(d)
    }
  }
  stop("CRITICAL AUDIT ERROR: Exact test_dates vector not found in 04_SequenceData.RData.")
}

test_dates <- find_test_dates(n_test_rows)

make_yield_prediction_table <- function(model_name, actual_matrix, prediction_matrix, dates) {
  n <- nrow(actual_matrix)
  output <- data.frame(
    TestIndex = seq_len(n),
    Date      = dates,
    Model     = model_name,
    stringsAsFactors = FALSE
  )
  for (j in seq_len(N_YIELDS)) {
    output[[paste0("Actual_", YIELD_NAMES[j])]]    <- actual_matrix[, j]
    output[[paste0("Predicted_", YIELD_NAMES[j])]] <- prediction_matrix[, j]
  }
  output
}

test_yield_predictions <- dplyr::bind_rows(
  lapply(names(yield_predictions), function(m) {
    make_yield_prediction_table(m, Y_yield_test_matrix, yield_predictions[[m]], test_dates)
  })
)

current_yield <- data.frame(
  TestIndex = seq_len(n_test_rows),
  Date      = test_dates,
  current_yield_matrix,
  stringsAsFactors = FALSE
)


###############################################################
# 16. SAVE EVALUATION ARTIFACTS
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
  Y_level_test,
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
