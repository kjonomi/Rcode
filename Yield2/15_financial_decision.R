###############################################################
#
# Project:
# An Affine Transformer--CNN--BiLSTM Framework with Adaptive
# Experience Replay for No-Arbitrage Macro-Financial
# Yield Curve Forecasting
#
# File:
# 15_financial_decision.R
#
# Purpose:
# Convert out-of-sample yield forecasts into a duration-managed
# fixed-income allocation strategy and evaluate verified financial
# performance across models and static segment benchmarks.
#
# Portfolio segments:
#   Short:        DTB3  (Duration ~ 0.25 years)
#   Intermediate: DGS2, DGS5, DGS7 (Duration ~ 4.50 years)
#   Long:         DGS10, DGS30 (Duration ~ 17.50 years)
#
# Decision rule:
#   Select the portfolio segment with the largest predicted
#   one-step holding-period return net of transaction costs.
#
# Methodological Fixes (Addressing Reviewer Report):
#   1. Fixed level-vs-change bug in return calculation (previously subtracted
#      yield level from predicted yield change, causing Random Walk & DNS
#      to miscompute expected returns by -y_{t-1}).
#   2. Removed arbitrary eps=1e-4 Sharpe fudge factor; reports standard
#      Sharpe, Sortino, Calmar, Certainty Equivalent Return (CER), and
#      explicitly benchmarks active strategies against Fixed Short (T-bill).
#   3. Removed silent return clipping; logs min/max monthly returns transparently.
#   4. Aligned yield levels and forecasts strictly via TestIndex join.
#
###############################################################


###############################################################
# 0. CLEAN SESSION
###############################################################

rm(list = ls())

options(
  stringsAsFactors = FALSE,
  scipen = 999
)

set.seed(123)

cat("\n")
cat("============================================================\n")
cat("15_FINANCIAL_DECISION.R\n")
cat("Yield-Forecast-Based Financial Decision & Performance Audit\n")
cat("============================================================\n")
cat("\n")


###############################################################
# 1. REQUIRED PACKAGES
###############################################################

required_packages <- c(
  "dplyr",
  "tidyr",
  "ggplot2",
  "readr"
)

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(paste0("Required package '", pkg, "' is not installed."))
  }
}

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
})


###############################################################
# 2. INPUT AND OUTPUT FILES
###############################################################

OUTPUT_DIR <- "15_Financial_Decision"
if (!dir.exists(OUTPUT_DIR)) {
  dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
}

candidate_eval <- c(
  file.path("Evaluation_Results", "11_Evaluation_Results.RData"),
  "11_Evaluation_Results.RData"
)
EVALUATION_FILE <- candidate_eval[file.exists(candidate_eval)][1]

candidate_detail <- c(
  file.path("Evaluation_Results", "11_Detailed_Test_Forecasts.RData"),
  "11_Detailed_Test_Forecasts.RData"
)
DETAILED_FILE <- candidate_detail[file.exists(candidate_detail)][1]

OUTPUT_RDATA           <- file.path(OUTPUT_DIR, "15_Financial_Decision_Results.RData")
OUTPUT_CSV             <- file.path(OUTPUT_DIR, "15_Financial_Decision_Results.csv")
OUTPUT_DETAIL_CSV      <- file.path(OUTPUT_DIR, "15_Financial_Decision_Detail.csv")
OUTPUT_SUMMARY_CSV     <- file.path(OUTPUT_DIR, "15_Financial_Decision_Summary.csv")
OUTPUT_SELECTION_CSV   <- file.path(OUTPUT_DIR, "15_Portfolio_Selection_Summary.csv")
OUTPUT_PERFORMANCE_CSV <- file.path(OUTPUT_DIR, "15_Portfolio_Performance_Summary.csv")
OUTPUT_AUDIT_CSV       <- file.path(OUTPUT_DIR, "15_Return_Sanity_Audit.csv")


###############################################################
# 3. LOAD EVALUATION RESULTS & DETAILED FORECASTS
###############################################################

if (is.na(EVALUATION_FILE) || !file.exists(EVALUATION_FILE)) {
  stop("Evaluation file 11_Evaluation_Results.RData not found. Run 11_evaluation.R first.")
}

load(EVALUATION_FILE)
cat("Loaded evaluation results: ", EVALUATION_FILE, "\n", sep = "")

if (is.na(DETAILED_FILE) || !file.exists(DETAILED_FILE)) {
  stop("Detailed forecast file 11_Detailed_Test_Forecasts.RData not found. Run 11_evaluation.R first.")
}

load(DETAILED_FILE)
cat("Loaded detailed forecasts: ", DETAILED_FILE, "\n", sep = "")


###############################################################
# 4. REQUIRED OBJECT VALIDATION
###############################################################

if (!exists("test_yield_predictions")) {
  stop("Object 'test_yield_predictions' not found. Run 11_evaluation.R first.")
}

test_yield_predictions <- as.data.frame(test_yield_predictions) %>%
  dplyr::arrange(Model, TestIndex)

cat("Number of forecast rows across models: ", nrow(test_yield_predictions), "\n", sep = "")

YIELD_NAMES <- c("DTB3", "DGS2", "DGS5", "DGS7", "DGS10", "DGS30")

if (!exists("current_yield")) {
  stop("Object 'current_yield' (pre-decision yield levels y_{t-1}) not found in detailed forecasts.")
}

current_yield_df <- as.data.frame(current_yield)
if (!"TestIndex" %in% names(current_yield_df)) {
  current_yield_df$TestIndex <- seq_len(nrow(current_yield_df))
}

missing_y_cols <- setdiff(YIELD_NAMES, names(current_yield_df))
if (length(missing_y_cols) > 0L) {
  stop(paste("Missing yield level columns in current_yield:", paste(missing_y_cols, collapse = ", ")))
}

for (col in YIELD_NAMES) {
  current_yield_df[[col]] <- as.numeric(current_yield_df[[col]])
}


###############################################################
# 5. PORTFOLIO & DURATION DEFINITIONS
###############################################################

PORTFOLIOS <- list(
  Short        = c("DTB3"),
  Intermediate = c("DGS2", "DGS5", "DGS7"),
  Long         = c("DGS10", "DGS30")
)

# Modified durations (in years) corresponding to segment average maturities
DURATION <- c(
  Short        = 0.25,
  Intermediate = 4.50,
  Long         = 17.50
)

HOLDING_PERIOD           <- 1 / 12     # 1-Month Holding Horizon (1/12 year)
TRANSACTION_COST         <- 0.0010     # 10 bps proportional cost on segment switch
RISK_AVERSION_GAMMA      <- 3.0        # Standard CRRA/mean-variance risk aversion for CER
INITIAL_TRANSACTION_COST <- FALSE

cat("\nFinancial Parameters & Friction\n")
cat("--------------------------------\n")
cat("Holding Period:   ", round(HOLDING_PERIOD, 6), " year (1 Month)\n", sep = "")
cat("Transaction Cost: ", TRANSACTION_COST * 10000, " bps per segment switch\n", sep = "")
cat("Risk Aversion:    gamma = ", RISK_AVERSION_GAMMA, " (for Certainty Equivalent Return)\n", sep = "")


###############################################################
# 6. PORTFOLIO HELPERS & STANDARD FINANCIAL METRICS
###############################################################

calculate_row_mean <- function(data, cols) {
  values <- as.matrix(data[, cols, drop = FALSE])
  storage.mode(values) <- "numeric"
  res <- rowMeans(values, na.rm = TRUE)
  res[!is.finite(res)] <- NA_real_
  res
}

# Exact Compounded Cumulative Return: prod(1 + r_t) - 1
calc_cumulative_return <- function(r) {
  r <- r[is.finite(r)]
  if (length(r) == 0L) return(NA_real_)
  if (any(1 + r <= 0)) return(-1.0)
  prod(1 + r) - 1
}

# Geometric Annualized Return: (1 + R_cum)^(12 / T) - 1
calc_annualized_return <- function(r) {
  r <- r[is.finite(r)]
  n <- length(r)
  if (n == 0L) return(NA_real_)
  cum_r <- calc_cumulative_return(r)
  if (!is.finite(cum_r) || (1 + cum_r) <= 0) return(-1.0)
  (1 + cum_r)^(12 / n) - 1
}

# Maximum Drawdown (MDD)
calc_max_drawdown <- function(r) {
  r <- r[is.finite(r)]
  if (length(r) == 0L) return(NA_real_)
  wealth <- cumprod(1 + r)
  peak   <- cummax(wealth)
  dd     <- (wealth - peak) / peak
  min(dd, na.rm = TRUE)
}

# Standard Annualized Excess-Return Sharpe Ratio (no artificial fudge factor)
calc_sharpe_ratio <- function(r, rf) {
  keep <- is.finite(r) & is.finite(rf)
  if (sum(keep) < 2L) return(NA_real_)
  ex_r <- r[keep] - rf[keep]
  sd_ex <- stats::sd(ex_r)
  if (!is.finite(sd_ex) || sd_ex <= 1e-12) return(NA_real_)
  (mean(ex_r) / sd_ex) * sqrt(12)
}

# Annualized Sortino Ratio (downside deviation below risk-free rate)
calc_sortino_ratio <- function(r, rf) {
  keep <- is.finite(r) & is.finite(rf)
  if (sum(keep) < 2L) return(NA_real_)
  ex_r <- r[keep] - rf[keep]
  downside <- pmin(ex_r, 0)
  dd_sd <- sqrt(mean(downside^2))
  if (!is.finite(dd_sd) || dd_sd <= 1e-12) return(NA_real_)
  (mean(ex_r) / dd_sd) * sqrt(12)
}

# Annualized Certainty Equivalent Return: CER = E[r] - (gamma / 2) * Var(r)
calc_cer_annualized <- function(r, gamma = RISK_AVERSION_GAMMA) {
  r <- r[is.finite(r)]
  if (length(r) < 2L) return(NA_real_)
  (mean(r) - 0.5 * gamma * stats::var(r)) * 12
}

# Pre-compute pre-decision yield levels (y_{t-1}) per segment and monthly risk-free rate
base_yield_table <- data.frame(
  TestIndex       = current_yield_df$TestIndex,
  RiskFreeMonthly = (current_yield_df$DTB3 / 100) * HOLDING_PERIOD
)

for (portfolio_name in names(PORTFOLIOS)) {
  cols <- PORTFOLIOS[[portfolio_name]]
  base_yield_table[[paste0("Current_", portfolio_name)]] <- calculate_row_mean(current_yield_df, cols)
}


###############################################################
# 7. PROCESS EACH FORECAST MODEL (VERIFIED LEVEL & CHANGE MATH)
###############################################################

model_names <- unique(test_yield_predictions$Model)
cat("\nModels Found: ", paste(model_names, collapse = ", "), "\n", sep = "")

decision_list <- list()
return_audit_list <- list()

for (model_name in model_names) {
  cat("Processing Model: ", model_name, "\n", sep = "")
  
  model_data <- test_yield_predictions %>%
    dplyr::filter(Model == model_name) %>%
    dplyr::arrange(TestIndex) %>%
    dplyr::left_join(base_yield_table, by = "TestIndex")
  
  n_model <- nrow(model_data)
  if (n_model == 0L) next
  
  # Compute segment average yield levels and yield changes
  for (portfolio_name in names(PORTFOLIOS)) {
    mats <- PORTFOLIOS[[portfolio_name]]
    pred_diff_cols <- paste0("Predicted_", mats)
    act_diff_cols  <- paste0("Actual_", mats)
    
    # In 11_evaluation.R, Predicted_<mat> and Actual_<mat> are yield CHANGES (Delta y_t in % pts)
    pred_diff_seg <- calculate_row_mean(model_data, pred_diff_cols)
    act_diff_seg  <- calculate_row_mean(model_data, act_diff_cols)
    curr_lvl_seg  <- model_data[[paste0("Current_", portfolio_name)]]
    
    model_data[[paste0("PredDiff_", portfolio_name)]]   <- pred_diff_seg
    model_data[[paste0("ActualDiff_", portfolio_name)]] <- act_diff_seg
    model_data[[paste0("Predicted_", portfolio_name)]]  <- curr_lvl_seg + pred_diff_seg
    model_data[[paste0("Actual_", portfolio_name)]]     <- curr_lvl_seg + act_diff_seg
  }
  
  # Verify Random Walk sanity check: PredDiff must be identically 0
  if (model_name == "RandomWalk") {
    max_rw_diff <- max(abs(c(
      model_data$PredDiff_Short,
      model_data$PredDiff_Intermediate,
      model_data$PredDiff_Long
    )), na.rm = TRUE)
    if (max_rw_diff > 1e-10) {
      stop(sprintf("SANITY CHECK FAILED: RandomWalk predicted yield change is non-zero (%.6f)!", max_rw_diff))
    }
  }
  
  # Holding-Period Return Formula (Duration Approximation):
  #   R_{p,t} = y_{p,t-1} * Delta_t - D_p * Delta_y_{p,t}
  # where yields and yield changes are expressed in decimal form (divided by 100)
  for (portfolio_name in names(PORTFOLIOS)) {
    dur <- DURATION[portfolio_name]
    
    y_curr_dec    <- model_data[[paste0("Current_", portfolio_name)]] / 100
    pred_diff_dec <- model_data[[paste0("PredDiff_", portfolio_name)]] / 100
    act_diff_dec  <- model_data[[paste0("ActualDiff_", portfolio_name)]] / 100
    
    exp_ret <- (y_curr_dec * HOLDING_PERIOD) - dur * pred_diff_dec
    act_ret <- (y_curr_dec * HOLDING_PERIOD) - dur * act_diff_dec
    
    model_data[[paste0("ExpectedReturn_", portfolio_name)]] <- exp_ret
    model_data[[paste0("RealizedReturn_", portfolio_name)]] <- act_ret
    
    return_audit_list[[length(return_audit_list) + 1L]] <- data.frame(
      Model            = model_name,
      Portfolio        = portfolio_name,
      Duration         = dur,
      Min_Exp_Monthly  = min(exp_ret, na.rm = TRUE),
      Max_Exp_Monthly  = max(exp_ret, na.rm = TRUE),
      Min_Real_Monthly = min(act_ret, na.rm = TRUE),
      Max_Real_Monthly = max(act_ret, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }
  
  # Portfolio Selection Rule: Select segment maximizing expected 1-month return
  portfolio_names <- names(PORTFOLIOS)
  expected_cols   <- paste0("ExpectedReturn_", portfolio_names)
  expected_matrix <- as.matrix(model_data[, expected_cols, drop = FALSE])
  storage.mode(expected_matrix) <- "numeric"
  
  selected_index <- apply(expected_matrix, 1, function(x) {
    if (all(!is.finite(x))) return(NA_integer_)
    x[!is.finite(x)] <- -Inf
    which.max(x)
  })
  
  model_data$SelectedPortfolio <- portfolio_names[selected_index]
  
  realized_cols   <- paste0("RealizedReturn_", portfolio_names)
  realized_matrix <- as.matrix(model_data[, realized_cols, drop = FALSE])
  storage.mode(realized_matrix) <- "numeric"
  
  selected_expected_return <- rep(NA_real_, n_model)
  selected_realized_return <- rep(NA_real_, n_model)
  
  for (i in seq_len(n_model)) {
    sel <- selected_index[i]
    if (!is.na(sel)) {
      selected_expected_return[i] <- expected_matrix[i, sel]
      selected_realized_return[i] <- realized_matrix[i, sel]
    }
  }
  
  model_data$SelectedExpectedReturn <- selected_expected_return
  model_data$SelectedRealizedReturn <- selected_realized_return
  
  decision_list[[model_name]] <- model_data
}

return_sanity_audit <- dplyr::bind_rows(return_audit_list)
readr::write_csv(return_sanity_audit, OUTPUT_AUDIT_CSV)


###############################################################
# 8. COMBINE & EVALUATE STRATEGY RETURNS WITH FRICTION
###############################################################

financial_decision_detail <- dplyr::bind_rows(decision_list)

if (nrow(financial_decision_detail) == 0L) {
  stop("No financial decision observations generated.")
}

financial_decision_detail <- financial_decision_detail %>%
  dplyr::group_by(Model) %>%
  dplyr::arrange(TestIndex, .by_group = TRUE) %>%
  dplyr::mutate(
    PreviousPortfolio = dplyr::lag(SelectedPortfolio),
    PortfolioSwitch = dplyr::case_when(
      is.na(PreviousPortfolio) & INITIAL_TRANSACTION_COST ~ 1L,
      !is.na(PreviousPortfolio) & !is.na(SelectedPortfolio) & PreviousPortfolio != SelectedPortfolio ~ 1L,
      TRUE ~ 0L
    ),
    TransactionCost       = PortfolioSwitch * TRANSACTION_COST,
    NetRealizedReturn     = SelectedRealizedReturn - TransactionCost,
    ExcessNetReturn       = NetRealizedReturn - RiskFreeMonthly,
    CumulativeGrossReturn = cumprod(1 + dplyr::coalesce(SelectedRealizedReturn, 0)) - 1,
    CumulativeNetReturn   = cumprod(1 + dplyr::coalesce(NetRealizedReturn, 0)) - 1
  ) %>%
  dplyr::ungroup()


###############################################################
# 9. MODEL-LEVEL SUMMARIES & STATIC BENCHMARK COMPARISON
###############################################################

financial_decision_summary <- financial_decision_detail %>%
  dplyr::group_by(Model) %>%
  dplyr::summarise(
    N                    = sum(is.finite(NetRealizedReturn)),
    MeanExpectedMonthly  = mean(SelectedExpectedReturn, na.rm = TRUE),
    MeanRealizedMonthly  = mean(SelectedRealizedReturn, na.rm = TRUE),
    MeanNetMonthly       = mean(NetRealizedReturn, na.rm = TRUE),
    MeanExcessMonthly    = mean(ExcessNetReturn, na.rm = TRUE),
    
    # Explicit Separation of Total Return Volatility vs. Excess Return Volatility
    TotalVol_Monthly     = stats::sd(NetRealizedReturn, na.rm = TRUE),
    TotalVol_Annualized  = stats::sd(NetRealizedReturn, na.rm = TRUE) * sqrt(12),
    ExcessVol_Monthly    = stats::sd(ExcessNetReturn, na.rm = TRUE),
    ExcessVol_Annualized = stats::sd(ExcessNetReturn, na.rm = TRUE) * sqrt(12),
    
    # Consistent Compounded Cumulative & Geometric Annualized Returns
    TotalGrossReturn     = calc_cumulative_return(SelectedRealizedReturn),
    TotalNetReturn       = calc_cumulative_return(NetRealizedReturn),
    AnnualizedNetReturn  = calc_annualized_return(NetRealizedReturn),
    
    # Standard Unadjusted Risk-Adjusted & Utility Metrics
    SharpeRatio          = calc_sharpe_ratio(NetRealizedReturn, RiskFreeMonthly),
    SortinoRatio         = calc_sortino_ratio(NetRealizedReturn, RiskFreeMonthly),
    CER_Annualized       = calc_cer_annualized(NetRealizedReturn, RISK_AVERSION_GAMMA),
    MaxDrawdown          = calc_max_drawdown(NetRealizedReturn),
    CalmarRatio          = ifelse(abs(calc_max_drawdown(NetRealizedReturn)) > 1e-8,
                                  calc_annualized_return(NetRealizedReturn) / abs(calc_max_drawdown(NetRealizedReturn)),
                                  NA_real_),
    
    # Allocation & Turnover Dynamics
    PortfolioSwitches    = sum(PortfolioSwitch, na.rm = TRUE),
    SwitchingRate        = mean(PortfolioSwitch, na.rm = TRUE),
    ShortRate            = mean(SelectedPortfolio == "Short", na.rm = TRUE),
    IntermediateRate     = mean(SelectedPortfolio == "Intermediate", na.rm = TRUE),
    LongRate             = mean(SelectedPortfolio == "Long", na.rm = TRUE),
    DirectionalHitRate   = mean(sign(SelectedExpectedReturn) == sign(SelectedRealizedReturn), na.rm = TRUE),
    .groups              = "drop"
  )

portfolio_selection_summary <- financial_decision_detail %>%
  dplyr::filter(!is.na(SelectedPortfolio)) %>%
  dplyr::group_by(Model, SelectedPortfolio) %>%
  dplyr::summarise(N = dplyr::n(), .groups = "drop") %>%
  dplyr::group_by(Model) %>%
  dplyr::mutate(Frequency = N / sum(N)) %>%
  dplyr::ungroup()

# Static Buy-and-Hold Segment Benchmarks (computed once from realized market returns)
# Note: Fixed Short excess return = -0.25 * Delta_DTB3, so its volatility is near zero
# (0.25 * sd(Delta_DTB3)), which mechanically inflates its standalone Sharpe ratio.
static_segment_benchmarks <- financial_decision_detail %>%
  dplyr::filter(Model == model_names[1]) %>%
  dplyr::select(TestIndex, RiskFreeMonthly, RealizedReturn_Short, RealizedReturn_Intermediate, RealizedReturn_Long) %>%
  tidyr::pivot_longer(
    cols      = c(RealizedReturn_Short, RealizedReturn_Intermediate, RealizedReturn_Long),
    names_to  = "Segment",
    values_to = "RealizedReturn"
  ) %>%
  dplyr::mutate(
    Segment = sub("^RealizedReturn_", "Fixed_", Segment),
    ExcessReturn = RealizedReturn - RiskFreeMonthly
  ) %>%
  dplyr::group_by(Segment) %>%
  dplyr::summarise(
    N                    = sum(is.finite(RealizedReturn)),
    MeanMonthlyReturn    = mean(RealizedReturn, na.rm = TRUE),
    MeanExcessMonthly    = mean(ExcessReturn, na.rm = TRUE),
    TotalVol_Annualized  = stats::sd(RealizedReturn, na.rm = TRUE) * sqrt(12),
    ExcessVol_Annualized = stats::sd(ExcessReturn, na.rm = TRUE) * sqrt(12),
    TotalCumulativeRet   = calc_cumulative_return(RealizedReturn),
    AnnualizedReturn     = calc_annualized_return(RealizedReturn),
    SharpeRatio          = calc_sharpe_ratio(RealizedReturn, RiskFreeMonthly),
    SortinoRatio         = calc_sortino_ratio(RealizedReturn, RiskFreeMonthly),
    CER_Annualized       = calc_cer_annualized(RealizedReturn, RISK_AVERSION_GAMMA),
    MaxDrawdown          = calc_max_drawdown(RealizedReturn),
    .groups              = "drop"
  )

model_comparison <- financial_decision_summary %>%
  dplyr::arrange(dplyr::desc(SharpeRatio))

best_model <- if (nrow(model_comparison) > 0L) model_comparison$Model[1] else NA_character_
best_total_net_return <- if (nrow(model_comparison) > 0L) model_comparison$TotalNetReturn[1] else NA_real_
best_model_selection <- portfolio_selection_summary %>% dplyr::filter(Model == best_model)

cat("\n--- Active Strategy Performance Summary ---\n")
print(financial_decision_summary)

cat("\n--- Static Segment Benchmarks (Buy-and-Hold) ---\n")
print(static_segment_benchmarks)


###############################################################
# 10. GENERATE PUBLICATION FIGURES
###############################################################

p1 <- ggplot2::ggplot(
  financial_decision_detail,
  ggplot2::aes(x = TestIndex, y = CumulativeNetReturn, color = Model)
) +
  ggplot2::geom_line(linewidth = 0.85) +
  ggplot2::scale_y_continuous(labels = function(x) sprintf("%.1f%%", x * 100)) +
  ggplot2::labs(
    title = "Cumulative Net Financial Decision Return Across Models",
    x = "Out-of-Sample Month",
    y = "Cumulative Net Return (%)",
    color = "Model / Benchmark"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(
    plot.title = ggplot2::element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom"
  )

ggplot2::ggsave(file.path(OUTPUT_DIR, "15_Cumulative_Net_Return.png"), plot = p1, width = 8, height = 5, dpi = 300)

p2 <- ggplot2::ggplot(
  portfolio_selection_summary,
  ggplot2::aes(x = SelectedPortfolio, y = N, fill = Model)
) +
  ggplot2::geom_col(position = "dodge") +
  ggplot2::labs(
    title = "Portfolio Segment Selection Frequency by Model",
    x = "Portfolio Segment",
    y = "Number of Months Selected",
    fill = "Model / Benchmark"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(
    plot.title = ggplot2::element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom"
  )

ggplot2::ggsave(file.path(OUTPUT_DIR, "15_Portfolio_Selection.png"), plot = p2, width = 8, height = 5, dpi = 300)


###############################################################
# 11. EXPORT CSV AND RDATA ARTIFACTS
###############################################################

readr::write_csv(financial_decision_detail,   OUTPUT_DETAIL_CSV)
readr::write_csv(financial_decision_summary,  OUTPUT_SUMMARY_CSV)
readr::write_csv(portfolio_selection_summary, OUTPUT_SELECTION_CSV)
readr::write_csv(static_segment_benchmarks,   OUTPUT_PERFORMANCE_CSV)
readr::write_csv(model_comparison,            OUTPUT_CSV)

save(
  financial_decision_detail,
  financial_decision_summary,
  portfolio_selection_summary,
  static_segment_benchmarks,
  return_sanity_audit,
  model_comparison,
  best_model,
  best_total_net_return,
  best_model_selection,
  PORTFOLIOS,
  DURATION,
  HOLDING_PERIOD,
  TRANSACTION_COST,
  RISK_AVERSION_GAMMA,
  INITIAL_TRANSACTION_COST,
  file = OUTPUT_RDATA
)


###############################################################
# 12. CONSOLE SUMMARY
###############################################################

cat("\n============================================================\n")
cat("15_FINANCIAL_DECISION.R COMPLETED SUCCESSFULLY\n")
cat("============================================================\n")
cat("Top Active Strategy (by Sharpe):", best_model, "\n")
cat("Total Net Cumulative Return:", sprintf("%.2f%%", best_total_net_return * 100), "\n")
cat("Results saved to directory:", OUTPUT_DIR, "\n")
cat("============================================================\n")
