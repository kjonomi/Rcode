###############################################################
#
# Project:
# An Affine Transformer--CNN--BiLSTM Framework with
# Adaptive Experience Replay for No-Arbitrage
# Macro-Financial Yield Curve Forecasting
#
# File:
# 19_financial_strategy_economic_significance.R
#
# Purpose:
# Economic-significance analysis of financial strategies evaluated
# in Modules 15–18 with unadjusted geometric compounding, Total vs.
# Excess volatility separation, Certainty Equivalent Return (CER)
# utility gains, Newey-West HAC inference, and moving-block
# bootstrap confidence intervals.
#
# Methodological Fixes (Addressing Reviewer Report):
#   1. Aligned strategy identification with Module 17/18 clean names
#      (PER, Uniform, Entropy, RandomWalk, DNS vs. static benchmarks).
#   2. Removed arbitrary +/-50% return clipping and eps=1e-4 Sharpe
#      regularization; uses exact formulas identical to Modules 15-18.
#   3. Added Certainty Equivalent Return (CER) and Sortino gains to
#      evaluate economic utility alongside Sharpe and annualized return.
#   4. Aligned return comparisons strictly by TestIndex join and used
#      moving-block bootstrap (block = 6) + Newey-West HAC (lag = 5).
#
###############################################################

rm(list = ls())

options(
  stringsAsFactors = FALSE,
  scipen = 999
)

set.seed(20260914)


###############################################################
# 0. PACKAGES
###############################################################

required_packages <- c(
  "dplyr",
  "tidyr",
  "ggplot2",
  "readr",
  "sandwich",
  "lmtest"
)

missing_packages <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    logical(1),
    quietly = TRUE
  )
]

if (length(missing_packages) > 0L) {
  stop(
    "The following packages are required but not installed: ",
    paste(missing_packages, collapse = ", ")
  )
}

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
  library(sandwich)
  library(lmtest)
})


###############################################################
# 1. PATHS & INPUT FILE RESOLUTION
###############################################################

OUTPUT_DIR <- "19_Financial_Strategy_Economic_Significance"
if (!dir.exists(OUTPUT_DIR)) {
  dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
}

candidate_files <- c(
  file.path("18_Financial_Strategy_Inference", "18_Financial_Strategy_Inference.RData"),
  "18_Financial_Strategy_Inference.RData"
)

INPUT_FILE <- candidate_files[file.exists(candidate_files)][1]

if (is.na(INPUT_FILE) || !file.exists(INPUT_FILE)) {
  stop("Input file not found: 18_Financial_Strategy_Inference.RData. Run Module 18 first.")
}

OUTPUT_RDATA                 <- file.path(OUTPUT_DIR, "19_Financial_Strategy_Economic_Significance.RData")
OUTPUT_ECONOMIC_SIGNIFICANCE <- file.path(OUTPUT_DIR, "19_Economic_Significance.csv")
OUTPUT_BENCHMARK_RELATIVE    <- file.path(OUTPUT_DIR, "19_Benchmark_Relative_Performance.csv")
OUTPUT_MODEL_GAINS           <- file.path(OUTPUT_DIR, "19_Model_Economic_Gains.csv")
OUTPUT_STRATEGY_RANKING      <- file.path(OUTPUT_DIR, "19_Strategy_Ranking.csv")

FIGURE_GAIN_CI         <- file.path(OUTPUT_DIR, "19_Economic_Gain_Confidence_Intervals.png")
FIGURE_RANKING         <- file.path(OUTPUT_DIR, "19_Strategy_Economic_Ranking.png")
FIGURE_RELATIVE_RETURN <- file.path(OUTPUT_DIR, "19_Benchmark_Relative_Return.png")


###############################################################
# 2. LOAD MODULE 18 RESULTS IN ISOLATED ENVIRONMENT
###############################################################

results_env <- new.env(parent = emptyenv())
load(INPUT_FILE, envir = results_env)

required_objects <- c(
  "strategy_performance",
  "all_strategy_returns",
  "strategy_inference",
  "model_vs_best_inference",
  "model_vs_all_inference",
  "robustness_data",
  "newey_west_inference"
)

missing_objects <- required_objects[
  !vapply(
    required_objects,
    exists,
    logical(1),
    envir = results_env,
    inherits = FALSE
  )
]

if (length(missing_objects) > 0L) {
  stop(
    "The following objects are missing from ", INPUT_FILE, ":\n",
    paste(missing_objects, collapse = "\n")
  )
}


###############################################################
# 3. COPY OBJECTS & VALIDATE DATA STRUCTURES
###############################################################

strategy_performance    <- as.data.frame(get("strategy_performance", envir = results_env))
all_strategy_returns    <- as.data.frame(get("all_strategy_returns", envir = results_env))
strategy_inference      <- as.data.frame(get("strategy_inference", envir = results_env))
model_vs_best_inference <- as.data.frame(get("model_vs_best_inference", envir = results_env))
model_vs_all_inference  <- as.data.frame(get("model_vs_all_inference", envir = results_env))
robustness_data         <- as.data.frame(get("robustness_data", envir = results_env))
newey_west_inference    <- as.data.frame(get("newey_west_inference", envir = results_env))

best_fixed_return_benchmark <- if (exists("best_fixed_return_benchmark", envir = results_env)) {
  as.character(get("best_fixed_return_benchmark", envir = results_env))[1]
} else if (exists("best_fixed_strategy", envir = results_env)) {
  as.character(get("best_fixed_strategy", envir = results_env))[1]
} else NA_character_

best_fixed_cer_benchmark <- if (exists("best_fixed_cer_benchmark", envir = results_env)) {
  as.character(get("best_fixed_cer_benchmark", envir = results_env))[1]
} else NA_character_

fixed_strategies <- c("Fixed Short", "Fixed Intermediate", "Fixed Long", "Equal Weight")
fixed_strategies <- fixed_strategies[fixed_strategies %in% unique(all_strategy_returns$Strategy)]

if ("StrategyGroup" %in% names(all_strategy_returns)) {
  active_strategies <- unique(as.character(
    all_strategy_returns$Strategy[all_strategy_returns$StrategyGroup != "Static_Benchmark"]
  ))
} else {
  active_strategies <- setdiff(unique(as.character(all_strategy_returns$Strategy)), fixed_strategies)
}
active_strategies <- active_strategies[!is.na(active_strategies)]

if (length(active_strategies) == 0L) {
  stop("No active forecast strategies were found in all_strategy_returns.")
}


###############################################################
# 4. IDENTIFY BEST STATIC BENCHMARKS (RETURN & CER UTILITY)
###############################################################

if (is.na(best_fixed_return_benchmark) || !best_fixed_return_benchmark %in% fixed_strategies) {
  fixed_perf <- strategy_performance %>%
    dplyr::filter(Strategy %in% fixed_strategies, is.finite(CumulativeNetReturn)) %>%
    dplyr::arrange(dplyr::desc(CumulativeNetReturn))
  if (nrow(fixed_perf) == 0L) stop("Unable to identify best static benchmark.")
  best_fixed_return_benchmark <- as.character(fixed_perf$Strategy[1])
}

if ((is.na(best_fixed_cer_benchmark) || !best_fixed_cer_benchmark %in% fixed_strategies) &&
    "CER_Annualized" %in% names(strategy_performance)) {
  fixed_cer <- strategy_performance %>%
    dplyr::filter(Strategy %in% fixed_strategies, is.finite(CER_Annualized)) %>%
    dplyr::arrange(dplyr::desc(CER_Annualized))
  if (nrow(fixed_cer) > 0L) best_fixed_cer_benchmark <- as.character(fixed_cer$Strategy[1])
}

best_fixed <- best_fixed_return_benchmark

cat("\n============================================================\n")
cat("MODULE 19: FINANCIAL STRATEGY ECONOMIC SIGNIFICANCE AUDIT\n")
cat("============================================================\n")
cat("Best fixed benchmark (Return): ", best_fixed_return_benchmark, "\n", sep = "")
cat("Best fixed benchmark (CER):    ", ifelse(is.na(best_fixed_cer_benchmark), "N/A", best_fixed_cer_benchmark), "\n", sep = "")
cat("Active forecast strategies:    ", paste(active_strategies, collapse = ", "), "\n", sep = "")


###############################################################
# 5. EXACT HELPER FUNCTIONS (UNADJUSTED & NA-SAFE)
###############################################################

RISK_AVERSION_GAMMA <- 3.0
NW_LAG              <- 5L
BLOCK_LEN           <- 6L
N_BOOT              <- 5000L

safe_mean   <- function(x) { x <- x[is.finite(x)]; if (length(x) == 0L) NA_real_ else mean(x) }
safe_sd     <- function(x) { x <- x[is.finite(x)]; if (length(x) < 2L) NA_real_ else stats::sd(x) }
safe_median <- function(x) { x <- x[is.finite(x)]; if (length(x) == 0L) NA_real_ else stats::median(x) }

safe_quantile <- function(x, probability) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) return(NA_real_)
  as.numeric(stats::quantile(x, probs = probability, names = FALSE, type = 7, na.rm = TRUE))
}

# Exact Compounded Cumulative Return: prod(1 + r_t) - 1 (no arbitrary clipping)
calc_cumulative_return <- function(r) {
  r <- r[is.finite(r)]
  if (length(r) == 0L) return(NA_real_)
  if (any(1 + r <= 0)) return(-1.0)
  prod(1 + r) - 1
}

# Exact Geometric Annualized Return: (1 + R_cum)^(12 / T) - 1
calc_annualized_return <- function(r, periods_per_year = 12) {
  r <- r[is.finite(r)]
  n <- length(r)
  if (n == 0L) return(NA_real_)
  cum_ret <- calc_cumulative_return(r)
  if (!is.finite(cum_ret) || (1 + cum_ret) <= 0) return(-1.0)
  (1 + cum_ret)^(periods_per_year / n) - 1
}

# Standard Unadjusted Annualized Excess-Return Sharpe Ratio
calc_sharpe_ratio <- function(r, rf, periods_per_year = 12) {
  valid <- is.finite(r) & is.finite(rf)
  if (sum(valid) < 2L) return(NA_real_)
  excess <- r[valid] - rf[valid]
  sd_excess <- stats::sd(excess)
  if (!is.finite(sd_excess) || sd_excess <= 1e-12) return(NA_real_)
  (mean(excess) / sd_excess) * sqrt(periods_per_year)
}

# Annualized Sortino Ratio
calc_sortino_ratio <- function(r, rf, periods_per_year = 12) {
  valid <- is.finite(r) & is.finite(rf)
  if (sum(valid) < 2L) return(NA_real_)
  excess <- r[valid] - rf[valid]
  downside <- pmin(excess, 0)
  dd_sd <- sqrt(mean(downside^2))
  if (!is.finite(dd_sd) || dd_sd <= 1e-12) return(NA_real_)
  (mean(excess) / dd_sd) * sqrt(periods_per_year)
}

# Annualized Certainty Equivalent Return: CER = (E[r] - (gamma / 2) * Var(r)) * 12
calc_cer_annualized <- function(r, gamma = RISK_AVERSION_GAMMA, periods_per_year = 12) {
  r <- r[is.finite(r)]
  if (length(r) < 2L) return(NA_real_)
  (mean(r) - 0.5 * gamma * stats::var(r)) * periods_per_year
}

# Exact Peak-to-Trough Maximum Drawdown
calc_max_drawdown <- function(r) {
  r <- r[is.finite(r)]
  if (length(r) == 0L) return(NA_real_)
  wealth <- cumprod(1 + r)
  running_max <- cummax(wealth)
  drawdown <- (wealth - running_max) / running_max
  min(drawdown, na.rm = TRUE)
}

calc_calmar <- function(r) {
  ann_ret <- calc_annualized_return(r)
  mdd <- calc_max_drawdown(r)
  if (!is.finite(ann_ret) || !is.finite(mdd) || abs(mdd) <= 1e-8) return(NA_real_)
  ann_ret / abs(mdd)
}

# Moving-Block Bootstrap for Mean (preserves serial correlation)
block_bootstrap_mean <- function(x, B = N_BOOT, block_len = BLOCK_LEN, seed = 20260914L) {
  x <- x[is.finite(x)]
  n <- length(x)
  if (n < 2L) {
    return(data.frame(Estimate = safe_mean(x), Lower = NA_real_, Upper = NA_real_, stringsAsFactors = FALSE))
  }
  set.seed(seed)
  n_blocks  <- ceiling(n / block_len)
  max_start <- max(1L, n - block_len + 1L)
  boot_vals <- numeric(B)
  
  for (b in seq_len(B)) {
    starts <- sample.int(max_start, size = n_blocks, replace = TRUE)
    idx <- unlist(lapply(starts, function(s) s:min(n, s + block_len - 1L)), use.names = FALSE)[seq_len(n)]
    boot_vals[b] <- mean(x[idx])
  }
  
  data.frame(
    Estimate = mean(x),
    Lower    = safe_quantile(boot_vals, 0.025),
    Upper    = safe_quantile(boot_vals, 0.975),
    stringsAsFactors = FALSE
  )
}

nw_hac_pvalue <- function(x, lag = NW_LAG) {
  x <- x[is.finite(x)]
  if (length(x) < 5L) return(NA_real_)
  fit <- tryCatch(stats::lm(x ~ 1), error = function(e) NULL)
  if (is.null(fit)) return(NA_real_)
  vcov_hac <- tryCatch(sandwich::NeweyWest(fit, lag = lag, prewhite = FALSE, adjust = TRUE), error = function(e) NULL)
  if (is.null(vcov_hac)) return(NA_real_)
  test <- tryCatch(lmtest::coeftest(fit, vcov. = vcov_hac), error = function(e) NULL)
  if (is.null(test)) return(NA_real_)
  as.numeric(test[1, 4])
}


###############################################################
# 6. RE-CALCULATE & AUDIT PERFORMANCE WITH VOLATILITY SEPARATION
###############################################################

if (!"RiskFree" %in% names(all_strategy_returns)) {
  if ("RiskFreeMonthly" %in% names(all_strategy_returns)) {
    all_strategy_returns$RiskFree <- all_strategy_returns$RiskFreeMonthly
  } else {
    stop("RiskFree column missing from all_strategy_returns.")
  }
}

prev_strategy_perf <- strategy_performance

strategy_performance <- all_strategy_returns %>%
  dplyr::group_by(Strategy) %>%
  dplyr::summarise(
    N                    = sum(is.finite(NetReturn)),
    MeanMonthlyReturn    = safe_mean(NetReturn),
    SDMonthlyReturn      = safe_sd(NetReturn),
    AnnualizedReturn     = calc_annualized_return(NetReturn),
    
    # Explicit Total vs. Excess Volatility Separation
    TotalVol_Annualized  = safe_sd(NetReturn) * sqrt(12),
    ExcessVol_Annualized = safe_sd(NetReturn - RiskFree) * sqrt(12),
    
    # Unadjusted Standard Risk-Adjusted & Utility Metrics
    SharpeRatio          = calc_sharpe_ratio(NetReturn, RiskFree),
    SortinoRatio         = calc_sortino_ratio(NetReturn, RiskFree),
    CER_Annualized       = calc_cer_annualized(NetReturn, RISK_AVERSION_GAMMA),
    MaximumDrawdown      = calc_max_drawdown(NetReturn),
    CalmarRatio          = calc_calmar(NetReturn),
    CumulativeNetReturn  = calc_cumulative_return(NetReturn),
    PositiveMonthRate    = mean(NetReturn > 0, na.rm = TRUE),
    MeanTransactionCost  = safe_mean(TransactionCost),
    TotalTransactionCost = sum(TransactionCost[is.finite(TransactionCost)], na.rm = TRUE),
    .groups              = "drop"
  )

# Cross-verify exact numerical consistency with Module 17/18
if ("CumulativeNetReturn" %in% names(prev_strategy_perf)) {
  audit_prev <- dplyr::inner_join(strategy_performance, prev_strategy_perf, by = "Strategy", suffix = c("_S19", "_S18"))
  max_diff <- max(abs(audit_prev$CumulativeNetReturn_S19 - audit_prev$CumulativeNetReturn_S18), na.rm = TRUE)
  cat(sprintf("Formula Audit vs. Module 18: Max CumRet Diff = %.2e\n", max_diff))
  if (max_diff > 1e-8) stop("CONSISTENCY CHECK FAILED between Module 18 and Module 19!")
}


###############################################################
# 7. STRATEGY-LEVEL ECONOMIC SIGNIFICANCE
###############################################################

classify_strategy_group <- function(s) {
  dplyr::case_when(
    s %in% fixed_strategies             ~ "Static Benchmark",
    s %in% c("RandomWalk", "DNS")       ~ "Forecast Benchmark",
    s %in% active_strategies            ~ "Proposed Framework",
    TRUE                                ~ "Other"
  )
}

economic_significance <- strategy_performance %>%
  dplyr::filter(Strategy %in% c(active_strategies, fixed_strategies)) %>%
  dplyr::mutate(StrategyType = classify_strategy_group(Strategy))

# Attach HAC BH-adjusted p-value from newey_west_inference (preferred) or strategy_inference
if ("HAC_BH" %in% names(newey_west_inference)) {
  inf_join <- newey_west_inference %>%
    dplyr::select(Strategy, InferencePValue = HAC_BH)
  economic_significance <- dplyr::left_join(economic_significance, inf_join, by = "Strategy")
} else if ("TTestBH" %in% names(strategy_inference)) {
  inf_join <- strategy_inference %>%
    dplyr::select(Strategy, InferencePValue = TTestBH)
  economic_significance <- dplyr::left_join(economic_significance, inf_join, by = "Strategy")
} else {
  economic_significance$InferencePValue <- NA_real_
}

economic_significance <- economic_significance %>%
  dplyr::mutate(
    StatisticalSignificance = dplyr::case_when(
      is.na(InferencePValue) ~ "Not Available",
      InferencePValue < 0.01 ~ "Strong",
      InferencePValue < 0.05 ~ "Significant",
      InferencePValue < 0.10 ~ "Marginal",
      TRUE                   ~ "Not Significant"
    ),
    EconomicSignificance = dplyr::case_when(
      AnnualizedReturn > 0 & SharpeRatio > 0 & CER_Annualized > 0 ~ "Favorable",
      AnnualizedReturn > 0 & SharpeRatio > 0                      ~ "Moderately Favorable",
      AnnualizedReturn > 0                                        ~ "Mixed",
      TRUE                                                        ~ "Unfavorable"
    ),
    OverallEvidence = dplyr::case_when(
      StatisticalSignificance %in% c("Strong", "Significant") & EconomicSignificance %in% c("Favorable", "Moderately Favorable") ~ "Strong Economic Evidence",
      StatisticalSignificance %in% c("Strong", "Significant")                                                                   ~ "Statistically Significant",
      EconomicSignificance %in% c("Favorable", "Moderately Favorable")                                                            ~ "Economically Favorable",
      TRUE                                                                                                                      ~ "Limited Evidence"
    )
  )


###############################################################
# 8. BENCHMARK-RELATIVE PERFORMANCE (STRICT TESTINDEX JOIN)
###############################################################

bench_eval_list <- unique(c(best_fixed_return_benchmark, best_fixed_cer_benchmark))
bench_eval_list <- bench_eval_list[!is.na(bench_eval_list) & bench_eval_list %in% fixed_strategies]

benchmark_relative_list <- list()
benchmark_counter <- 0L

for (b_name in bench_eval_list) {
  bench_df <- all_strategy_returns %>%
    dplyr::filter(Strategy == b_name) %>%
    dplyr::select(TestIndex, BenchRet = NetReturn)
  
  for (model_name in active_strategies) {
    model_df <- all_strategy_returns %>%
      dplyr::filter(Strategy == model_name) %>%
      dplyr::select(TestIndex, ModelRet = NetReturn)
    
    paired <- dplyr::inner_join(model_df, bench_df, by = "TestIndex") %>%
      dplyr::filter(is.finite(ModelRet) & is.finite(BenchRet)) %>%
      dplyr::arrange(TestIndex)
    
    if (nrow(paired) < 5L) next
    
    excess_returns <- paired$ModelRet - paired$BenchRet
    benchmark_counter <- benchmark_counter + 1L
    boot_res <- block_bootstrap_mean(excess_returns, B = N_BOOT, block_len = BLOCK_LEN, seed = 20260914L + benchmark_counter)
    
    benchmark_relative_list[[benchmark_counter]] <- data.frame(
      Strategy               = model_name,
      StrategyType           = classify_strategy_group(model_name),
      Benchmark              = b_name,
      Observations           = length(excess_returns),
      MeanModelReturn        = safe_mean(paired$ModelRet),
      MeanBenchmarkReturn    = safe_mean(paired$BenchRet),
      MeanExcessReturn       = safe_mean(excess_returns),
      AnnualizedExcessReturn = safe_mean(excess_returns) * 12,
      MedianExcessReturn     = safe_median(excess_returns),
      SDExcessReturn         = safe_sd(excess_returns),
      HAC_PValue             = nw_hac_pvalue(excess_returns, lag = NW_LAG),
      ProbabilityOutperform  = mean(excess_returns > 0),
      BootstrapLower95       = boot_res$Lower * 12,
      BootstrapUpper95       = boot_res$Upper * 12,
      stringsAsFactors       = FALSE
    )
  }
}

benchmark_relative_performance <- if (length(benchmark_relative_list) > 0L) dplyr::bind_rows(benchmark_relative_list) else data.frame()


###############################################################
# 9. MODEL ECONOMIC GAINS (RETURN, SHARPE, CER & DRAWDOWN)
###############################################################

model_economic_gain_list <- list()
gain_counter <- 0L

for (b_name in bench_eval_list) {
  benchmark_row <- strategy_performance %>% dplyr::filter(Strategy == b_name)
  if (nrow(benchmark_row) != 1L) next
  
  for (model_name in active_strategies) {
    model_row <- strategy_performance %>% dplyr::filter(Strategy == model_name)
    if (nrow(model_row) != 1L) next
    
    gain_counter <- gain_counter + 1L
    model_economic_gain_list[[gain_counter]] <- data.frame(
      Strategy                   = model_name,
      StrategyType               = classify_strategy_group(model_name),
      Benchmark                  = b_name,
      AnnualizedReturn_Model     = model_row$AnnualizedReturn,
      AnnualizedReturn_Benchmark = benchmark_row$AnnualizedReturn,
      AnnualizedReturn_Gain      = model_row$AnnualizedReturn - benchmark_row$AnnualizedReturn,
      SharpeRatio_Model          = model_row$SharpeRatio,
      SharpeRatio_Benchmark      = benchmark_row$SharpeRatio,
      SharpeRatio_Gain           = model_row$SharpeRatio - benchmark_row$SharpeRatio,
      CER_Model                  = model_row$CER_Annualized,
      CER_Benchmark              = benchmark_row$CER_Annualized,
      CER_Gain                   = model_row$CER_Annualized - benchmark_row$CER_Annualized,
      MaximumDrawdown_Model      = model_row$MaximumDrawdown,
      MaximumDrawdown_Benchmark  = benchmark_row$MaximumDrawdown,
      DrawdownImprovement        = abs(benchmark_row$MaximumDrawdown) - abs(model_row$MaximumDrawdown),
      CalmarRatio_Model          = model_row$CalmarRatio,
      CalmarRatio_Benchmark      = benchmark_row$CalmarRatio,
      CalmarRatio_Gain           = model_row$CalmarRatio - benchmark_row$CalmarRatio,
      HitRate_Model              = model_row$PositiveMonthRate,
      HitRate_Benchmark          = benchmark_row$PositiveMonthRate,
      HitRate_Gain               = model_row$PositiveMonthRate - benchmark_row$PositiveMonthRate,
      stringsAsFactors           = FALSE
    )
  }
}

model_economic_gains <- if (length(model_economic_gain_list) > 0L) dplyr::bind_rows(model_economic_gain_list) else data.frame()

if (nrow(model_economic_gains) > 0L && nrow(benchmark_relative_performance) > 0L) {
  model_economic_gains <- model_economic_gains %>%
    dplyr::left_join(
      benchmark_relative_performance %>%
        dplyr::select(
          Strategy, Benchmark, Observations, MeanExcessReturn,
          AnnualizedExcessReturn, HAC_PValue, ProbabilityOutperform,
          BootstrapLower95, BootstrapUpper95
        ),
      by = c("Strategy", "Benchmark")
    )
}

if (nrow(model_economic_gains) > 0L && nrow(model_vs_best_inference) > 0L && "HAC_BH" %in% names(model_vs_best_inference)) {
  best_inf_join <- model_vs_best_inference %>%
    dplyr::select(Strategy = Model, Benchmark, BenchmarkInferencePValue = HAC_BH)
  model_economic_gains <- dplyr::left_join(model_economic_gains, best_inf_join, by = c("Strategy", "Benchmark"))
} else if (nrow(model_economic_gains) > 0L) {
  model_economic_gains$BenchmarkInferencePValue <- model_economic_gains$HAC_PValue
}


###############################################################
# 10. ECONOMIC GAIN CLASSIFICATION
###############################################################

if (nrow(model_economic_gains) > 0L) {
  model_economic_gains <- model_economic_gains %>%
    dplyr::mutate(
      ReturnGainPositive  = dplyr::coalesce(AnnualizedReturn_Gain > 0, FALSE),
      SharpeGainPositive  = dplyr::coalesce(SharpeRatio_Gain > 0, FALSE),
      CERGainPositive     = dplyr::coalesce(CER_Gain > 0, FALSE),
      DrawdownImproved    = dplyr::coalesce(DrawdownImprovement > 0, FALSE),
      CalmarGainPositive  = dplyr::coalesce(CalmarRatio_Gain > 0, FALSE),
      HitRateGainPositive = dplyr::coalesce(HitRate_Gain > 0, FALSE),
      StatisticalSignificance = dplyr::case_when(
        is.na(BenchmarkInferencePValue) ~ "Not Available",
        BenchmarkInferencePValue < 0.01 ~ "Strong",
        BenchmarkInferencePValue < 0.05 ~ "Significant",
        BenchmarkInferencePValue < 0.10 ~ "Marginal",
        TRUE                            ~ "Not Significant"
      ),
      EconomicSignificance = dplyr::case_when(
        ReturnGainPositive & CERGainPositive & DrawdownImproved ~ "Strongly Favorable",
        ReturnGainPositive & CERGainPositive                    ~ "Favorable",
        ReturnGainPositive | CERGainPositive                    ~ "Moderately Favorable",
        TRUE                                                    ~ "Unfavorable"
      ),
      OverallEvidence = dplyr::case_when(
        StatisticalSignificance %in% c("Strong", "Significant") & EconomicSignificance %in% c("Strongly Favorable", "Favorable") ~ "Strong Economic Evidence",
        StatisticalSignificance %in% c("Strong", "Significant")                                                                 ~ "Statistically Significant",
        EconomicSignificance %in% c("Strongly Favorable", "Favorable", "Moderately Favorable")                                  ~ "Economically Favorable",
        TRUE                                                                                                                    ~ "Limited Evidence"
      )
    )
}


###############################################################
# 11. STRATEGY ECONOMIC RANKING
###############################################################

strategy_ranking <- strategy_performance %>%
  dplyr::filter(Strategy %in% c(active_strategies, fixed_strategies)) %>%
  dplyr::select(Strategy, AnnualizedReturn, SharpeRatio, CER_Annualized, MaximumDrawdown, CalmarRatio, PositiveMonthRate) %>%
  dplyr::mutate(
    Rank_CumulativeReturn = rank(-AnnualizedReturn, ties.method = "min", na.last = "keep"),
    Rank_Sharpe           = rank(-SharpeRatio, ties.method = "min", na.last = "keep"),
    Rank_CER              = rank(-CER_Annualized, ties.method = "min", na.last = "keep"),
    Rank_Drawdown         = rank(abs(MaximumDrawdown), ties.method = "min", na.last = "keep"),
    Rank_Calmar           = rank(-CalmarRatio, ties.method = "min", na.last = "keep"),
    Rank_HitRate          = rank(-PositiveMonthRate, ties.method = "min", na.last = "keep")
  ) %>%
  dplyr::rowwise() %>%
  dplyr::mutate(
    EconomicScore = mean(c(Rank_CumulativeReturn, Rank_Sharpe, Rank_CER, Rank_Drawdown, Rank_HitRate), na.rm = TRUE),
    OverallRank   = EconomicScore
  ) %>%
  dplyr::ungroup() %>%
  dplyr::mutate(
    EconomicRank = rank(EconomicScore, ties.method = "min", na.last = "keep"),
    StrategyType = classify_strategy_group(Strategy)
  ) %>%
  dplyr::arrange(EconomicRank)

strategy_performance <- strategy_performance %>%
  dplyr::select(-dplyr::any_of(c("Rank_CumulativeReturn", "Rank_Sharpe", "Rank_CER", "Rank_Drawdown", "OverallRankScore", "OverallRank"))) %>%
  dplyr::left_join(
    strategy_ranking %>% dplyr::select(Strategy, Rank_CumulativeReturn, Rank_Sharpe, Rank_CER, Rank_Drawdown, OverallRankScore = EconomicScore, OverallRank = EconomicRank),
    by = "Strategy"
  )

economic_significance <- strategy_performance %>%
  dplyr::filter(Strategy %in% c(active_strategies, fixed_strategies)) %>%
  dplyr::mutate(StrategyType = classify_strategy_group(Strategy)) %>%
  dplyr::left_join(
    economic_significance %>% dplyr::select(Strategy, InferencePValue, StatisticalSignificance, EconomicSignificance, OverallEvidence),
    by = "Strategy"
  )


###############################################################
# 12. WRITE CSV ARTIFACTS
###############################################################

readr::write_csv(economic_significance,          OUTPUT_ECONOMIC_SIGNIFICANCE)
readr::write_csv(benchmark_relative_performance, OUTPUT_BENCHMARK_RELATIVE)
readr::write_csv(model_economic_gains,           OUTPUT_MODEL_GAINS)
readr::write_csv(strategy_ranking,               OUTPUT_STRATEGY_RANKING)


###############################################################
# 13. FIGURES & VISUALIZATIONS
###############################################################

if (nrow(benchmark_relative_performance) > 0L) {
  plot_rel_df <- benchmark_relative_performance %>%
    dplyr::filter(Benchmark == best_fixed_return_benchmark)
  
  if (nrow(plot_rel_df) > 0L) {
    p_gain <- ggplot2::ggplot(
      plot_rel_df,
      ggplot2::aes(x = stats::reorder(Strategy, AnnualizedExcessReturn), y = AnnualizedExcessReturn * 100)
    ) +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
      ggplot2::geom_errorbar(ggplot2::aes(ymin = BootstrapLower95 * 100, ymax = BootstrapUpper95 * 100), width = 0.15, color = "darkblue") +
      ggplot2::geom_point(size = 3, color = "darkblue") +
      ggplot2::coord_flip() +
      ggplot2::labs(
        title    = "Annualized Excess Return Relative to Best Static Benchmark",
        subtitle = paste0("Moving-Block Bootstrap 95% CI (Benchmark: ", best_fixed_return_benchmark, ")"),
        x        = NULL,
        y        = "Annualized Excess Return (%)"
      ) +
      ggplot2::theme_bw(base_size = 12) +
      ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
    
    ggplot2::ggsave(FIGURE_GAIN_CI, p_gain, width = 9, height = 6, dpi = 300)
    
    p_relative <- ggplot2::ggplot(
      plot_rel_df,
      ggplot2::aes(x = stats::reorder(Strategy, MeanExcessReturn), y = MeanExcessReturn * 100, fill = StrategyType)
    ) +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
      ggplot2::geom_col() +
      ggplot2::coord_flip() +
      ggplot2::labs(
        title    = "Mean Monthly Return Relative to Best Static Benchmark",
        subtitle = paste0("Benchmark: ", best_fixed_return_benchmark),
        x        = NULL,
        y        = "Mean Monthly Excess Return (%)",
        fill     = "Category"
      ) +
      ggplot2::theme_bw(base_size = 12) +
      ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
    
    ggplot2::ggsave(FIGURE_RELATIVE_RETURN, p_relative, width = 9, height = 6, dpi = 300)
  }
}

if (nrow(strategy_ranking) > 0L) {
  p_rank <- ggplot2::ggplot(
    strategy_ranking,
    ggplot2::aes(x = stats::reorder(Strategy, -EconomicScore), y = EconomicScore, fill = StrategyType)
  ) +
    ggplot2::geom_col() +
    ggplot2::coord_flip() +
    ggplot2::labs(
      title    = "Economic Ranking of Financial Strategies",
      subtitle = "Lower Economic Score indicates stronger overall multi-metric performance",
      x        = NULL,
      y        = "Average Rank Score",
      fill     = "Category"
    ) +
    ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
  
  ggplot2::ggsave(FIGURE_RANKING, p_rank, width = 9, height = 6, dpi = 300)
}


###############################################################
# 14. SAVE WORKSPACE & CONSOLE SUMMARY
###############################################################

learned_strategies  <- active_strategies
best_fixed_strategy <- best_fixed_return_benchmark

save(
  strategy_performance,
  all_strategy_returns,
  strategy_inference,
  model_vs_best_inference,
  model_vs_all_inference,
  robustness_data,
  newey_west_inference,
  best_fixed_strategy,
  best_fixed_return_benchmark,
  best_fixed_cer_benchmark,
  best_fixed,
  learned_strategies,
  fixed_strategies,
  economic_significance,
  benchmark_relative_performance,
  model_economic_gains,
  strategy_ranking,
  file = OUTPUT_RDATA
)

cat("\n============================================================\n")
cat("MODULE 19 COMPLETED SUCCESSFULLY\n")
cat("============================================================\n")
cat("Best fixed benchmark (Return):    ", best_fixed_return_benchmark, "\n", sep = "")
cat("Best fixed benchmark (CER):       ", ifelse(is.na(best_fixed_cer_benchmark), "N/A", best_fixed_cer_benchmark), "\n", sep = "")
cat("Active strategies evaluated:      ", length(active_strategies), "\n", sep = "")
cat("Economic significance rows:       ", nrow(economic_significance), "\n", sep = "")
cat("Benchmark-relative comparisons: ", nrow(benchmark_relative_performance), "\n", sep = "")
cat("Results saved to directory:       ", OUTPUT_DIR, "\n", sep = "")
cat("============================================================\n")
