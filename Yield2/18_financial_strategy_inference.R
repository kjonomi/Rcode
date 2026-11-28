###############################################################
#
# Project:
# An Affine Transformer--CNN--BiLSTM Framework with
# Adaptive Experience Replay for No-Arbitrage
# Macro-Financial Yield Curve Forecasting
#
# File:
# 18_financial_strategy_inference.R
#
# Purpose:
# Statistical inference and robustness analysis for financial
# strategies evaluated in 17_financial_benchmark_evaluation.R.
#
# Methodological Fixes (Addressing Reviewer Report):
#   1. Fixed strategy name matching to align with Script 17's clean
#      Strategy / StrategyGroup schema (PER, Uniform, Entropy,
#      RandomWalk, DNS vs. static benchmarks).
#   2. Removed arbitrary +/-50% return clipping; uses exact unclipped
#      geometric compounding and drawdown formulas identical to
#      Scripts 15, 16, and 17.
#   3. Added Newey-West HAC inference (lag = 5) and moving-block
#      bootstrap CIs (block = 6) to all paired benchmark comparisons.
#   4. Aligned paired differences strictly by TestIndex join.
#
###############################################################


###############################################################
# 0. CLEAN WORKSPACE & INITIAL SETTINGS
###############################################################

rm(list = ls())

options(
  stringsAsFactors = FALSE,
  scipen = 999
)

set.seed(20260914)

cat("\n")
cat("============================================================\n")
cat("18_FINANCIAL_STRATEGY_INFERENCE.R\n")
cat("Statistical Inference & Empirical Robustness Audit\n")
cat("============================================================\n")
cat("\n")


###############################################################
# 1. REQUIRED PACKAGES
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
    paste0(
      "The following required packages are missing: ",
      paste(missing_packages, collapse = ", "),
      "\nPlease install them before running this script."
    )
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
# 2. PATHS & INPUT FILE RESOLUTION
###############################################################

OUTPUT_DIR <- "18_Financial_Strategy_Inference"
if (!dir.exists(OUTPUT_DIR)) {
  dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
}

candidate_files <- c(
  file.path("17_Financial_Benchmark_Evaluation", "17_Financial_Benchmark_Evaluation.RData"),
  "17_Financial_Benchmark_Evaluation.RData"
)

input_file <- candidate_files[file.exists(candidate_files)][1]

if (is.na(input_file) || !file.exists(input_file)) {
  stop("Input file not found: 17_Financial_Benchmark_Evaluation.RData. Run 17_financial_benchmark_evaluation.R first.")
}


###############################################################
# 3. LOAD RESULTS IN ISOLATED ENVIRONMENT
###############################################################

results_env <- new.env(parent = emptyenv())
load(input_file, envir = results_env)


###############################################################
# 4. REQUIRED OBJECT VALIDATION & COPYING
###############################################################

required_objects <- c(
  "strategy_performance",
  "all_strategy_returns"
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
    paste0(
      "The following required objects are missing from ",
      input_file, ": ",
      paste(missing_objects, collapse = ", ")
    )
  )
}

strategy_performance <- as.data.frame(get("strategy_performance", envir = results_env))
all_strategy_returns <- as.data.frame(get("all_strategy_returns", envir = results_env))

wealth_data          <- if (exists("wealth_data", envir = results_env)) get("wealth_data", envir = results_env) else data.frame()
paired_comparison    <- if (exists("paired_comparison", envir = results_env)) get("paired_comparison", envir = results_env) else data.frame()
bootstrap_comparison <- if (exists("bootstrap_comparison", envir = results_env)) get("bootstrap_comparison", envir = results_env) else data.frame()
model_vs_best_fixed  <- if (exists("model_vs_best_fixed", envir = results_env)) get("model_vs_best_fixed", envir = results_env) else data.frame()
learned_switching    <- if (exists("learned_switching", envir = results_env)) get("learned_switching", envir = results_env) else data.frame()

best_fixed_return_benchmark <- if (exists("best_fixed_return_benchmark", envir = results_env)) {
  as.character(get("best_fixed_return_benchmark", envir = results_env))[1]
} else if (exists("best_fixed_strategy", envir = results_env)) {
  as.character(get("best_fixed_strategy", envir = results_env))[1]
} else NA_character_

best_fixed_cer_benchmark <- if (exists("best_fixed_cer_benchmark", envir = results_env)) {
  as.character(get("best_fixed_cer_benchmark", envir = results_env))[1]
} else NA_character_


###############################################################
# 5. BASIC DATA STRUCTURE VALIDATION
###############################################################

required_return_columns <- c("TestIndex", "Strategy", "NetReturn")
missing_return_columns  <- setdiff(required_return_columns, names(all_strategy_returns))

if (length(missing_return_columns) > 0L) {
  stop(paste0("all_strategy_returns is missing required columns: ", paste(missing_return_columns, collapse = ", ")))
}

all_strategy_returns <- all_strategy_returns %>%
  dplyr::arrange(Strategy, TestIndex)


###############################################################
# 6. STRATEGY IDENTIFICATION & BENCHMARK RESOLUTION
###############################################################

strategy_names <- unique(as.character(all_strategy_returns$Strategy))
strategy_names <- strategy_names[!is.na(strategy_names)]

fixed_strategies <- c("Fixed Short", "Fixed Intermediate", "Fixed Long", "Equal Weight")
fixed_strategies <- fixed_strategies[fixed_strategies %in% strategy_names]

if ("StrategyGroup" %in% names(all_strategy_returns)) {
  active_strategies <- unique(as.character(
    all_strategy_returns$Strategy[all_strategy_returns$StrategyGroup != "Static_Benchmark"]
  ))
} else {
  active_strategies <- setdiff(strategy_names, fixed_strategies)
}
active_strategies <- active_strategies[!is.na(active_strategies)]

if ((is.na(best_fixed_return_benchmark) || !best_fixed_return_benchmark %in% fixed_strategies) && length(fixed_strategies) > 0L) {
  cand_ret <- strategy_performance %>%
    dplyr::filter(Strategy %in% fixed_strategies, is.finite(CumulativeNetReturn)) %>%
    dplyr::arrange(dplyr::desc(CumulativeNetReturn))
  if (nrow(cand_ret) > 0L) best_fixed_return_benchmark <- as.character(cand_ret$Strategy[1])
}

if ((is.na(best_fixed_cer_benchmark) || !best_fixed_cer_benchmark %in% fixed_strategies) &&
    "CER_Annualized" %in% names(strategy_performance) && length(fixed_strategies) > 0L) {
  cand_cer <- strategy_performance %>%
    dplyr::filter(Strategy %in% fixed_strategies, is.finite(CER_Annualized)) %>%
    dplyr::arrange(dplyr::desc(CER_Annualized))
  if (nrow(cand_cer) > 0L) best_fixed_cer_benchmark <- as.character(cand_cer$Strategy[1])
}

cat("Active forecast strategies: ", ifelse(length(active_strategies) == 0L, "NONE", paste(active_strategies, collapse = ", ")), "\n")
cat("Static benchmarks:          ", ifelse(length(fixed_strategies) == 0L, "NONE", paste(fixed_strategies, collapse = ", ")), "\n")
cat("Best fixed (Cum. Return):   ", ifelse(is.na(best_fixed_return_benchmark), "NONE", best_fixed_return_benchmark), "\n")
cat("Best fixed (CER Utility):   ", ifelse(is.na(best_fixed_cer_benchmark), "NONE", best_fixed_cer_benchmark), "\n\n")


###############################################################
# 7. EXACT HELPER FUNCTIONS (UNADJUSTED & NA-SAFE)
###############################################################

NW_LAG    <- 5L
BLOCK_LEN <- 6L
N_BOOT    <- 5000L

safe_mean   <- function(x) { x <- x[is.finite(x)]; if (length(x) == 0L) NA_real_ else mean(x) }
safe_median <- function(x) { x <- x[is.finite(x)]; if (length(x) == 0L) NA_real_ else stats::median(x) }
safe_sd     <- function(x) { x <- x[is.finite(x)]; if (length(x) < 2L) NA_real_ else stats::sd(x) }

safe_quantile <- function(x, probability) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) return(NA_real_)
  as.numeric(stats::quantile(x, probs = probability, names = FALSE, type = 7, na.rm = TRUE))
}

# Exact Compounded Annualized Return: (prod(1 + r_t))^(12 / T) - 1
calc_annualized_return <- function(r, periods_per_year = 12) {
  r <- r[is.finite(r)]
  n <- length(r)
  if (n == 0L) return(NA_real_)
  if (any(1 + r <= 0)) return(-1.0)
  (prod(1 + r))^(periods_per_year / n) - 1
}

# Exact Maximum Drawdown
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

safe_t_test <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2L) return(NA_real_)
  x_sd <- safe_sd(x)
  if (!is.finite(x_sd)) return(NA_real_)
  if (x_sd == 0) return(ifelse(safe_mean(x) == 0, 1, 0))
  res <- tryCatch(stats::t.test(x, mu = 0), error = function(e) NULL)
  if (is.null(res)) NA_real_ else as.numeric(res$p.value)
}

safe_wilcoxon <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2L) return(NA_real_)
  if (all(x == 0)) return(1)
  res <- tryCatch(suppressWarnings(stats::wilcox.test(x, mu = 0, exact = FALSE)), error = function(e) NULL)
  if (is.null(res)) NA_real_ else as.numeric(res$p.value)
}

# Moving-Block Bootstrap for Mean (preserves serial correlation)
block_bootstrap_mean <- function(x, B = N_BOOT, block_len = BLOCK_LEN, seed = 20260914L) {
  x <- x[is.finite(x)]
  n <- length(x)
  if (n == 0L) return(data.frame(Estimate = NA_real_, Lower = NA_real_, Upper = NA_real_))
  if (n == 1L) return(data.frame(Estimate = x[1], Lower = x[1], Upper = x[1]))
  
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
    Lower    = as.numeric(stats::quantile(boot_vals, 0.025, names = FALSE, na.rm = TRUE)),
    Upper    = as.numeric(stats::quantile(boot_vals, 0.975, names = FALSE, na.rm = TRUE))
  )
}

safe_p_adjust <- function(p, method = "BH") {
  output <- rep(NA_real_, length(p))
  valid  <- is.finite(p)
  if (any(valid)) output[valid] <- stats::p.adjust(p[valid], method = method)
  output
}

safe_hac_inference <- function(x, lag = NW_LAG) {
  x <- x[is.finite(x)]
  n <- length(x)
  if (n < 5L) return(data.frame(N = n, MeanReturn = safe_mean(x), HAC_SE = NA_real_, HAC_t = NA_real_, HAC_p = NA_real_))
  
  fit <- tryCatch(stats::lm(x ~ 1), error = function(e) NULL)
  if (is.null(fit)) return(data.frame(N = n, MeanReturn = safe_mean(x), HAC_SE = NA_real_, HAC_t = NA_real_, HAC_p = NA_real_))
  
  vcov_hac <- tryCatch(sandwich::NeweyWest(fit, lag = lag, prewhite = FALSE, adjust = TRUE), error = function(e) NULL)
  if (is.null(vcov_hac)) return(data.frame(N = n, MeanReturn = safe_mean(x), HAC_SE = NA_real_, HAC_t = NA_real_, HAC_p = NA_real_))
  
  test <- tryCatch(lmtest::coeftest(fit, vcov. = vcov_hac), error = function(e) NULL)
  if (is.null(test)) return(data.frame(N = n, MeanReturn = safe_mean(x), HAC_SE = NA_real_, HAC_t = NA_real_, HAC_p = NA_real_))
  
  data.frame(
    N          = n,
    MeanReturn = as.numeric(stats::coef(fit)[1]),
    HAC_SE     = as.numeric(test[1, 2]),
    HAC_t      = as.numeric(test[1, 3]),
    HAC_p      = as.numeric(test[1, 4])
  )
}

safe_rank <- function(x, decreasing = TRUE) {
  output <- rep(NA_real_, length(x))
  valid  <- is.finite(x)
  if (!any(valid)) return(output)
  if (decreasing) {
    output[valid] <- rank(-x[valid], ties.method = "min")
  } else {
    output[valid] <- rank(x[valid], ties.method = "min")
  }
  output
}


###############################################################
# 8. AUDIT PERFORMANCE METRICS AGAINST SCRIPT 17
###############################################################

recalculated_perf <- all_strategy_returns %>%
  dplyr::group_by(Strategy) %>%
  dplyr::summarise(
    AnnualizedReturn_Calc = calc_annualized_return(NetReturn),
    MaximumDrawdown_Calc  = calc_max_drawdown(NetReturn),
    CalmarRatio_Calc      = calc_calmar(NetReturn),
    .groups               = "drop"
  )

strategy_performance <- strategy_performance %>%
  dplyr::left_join(recalculated_perf, by = "Strategy") %>%
  dplyr::mutate(
    AnnualizedReturn = ifelse(is.na(AnnualizedReturn), AnnualizedReturn_Calc, AnnualizedReturn),
    MaximumDrawdown  = ifelse(is.na(MaximumDrawdown), MaximumDrawdown_Calc, MaximumDrawdown),
    CalmarRatio      = ifelse(is.na(CalmarRatio), CalmarRatio_Calc, CalmarRatio)
  ) %>%
  dplyr::select(-dplyr::ends_with("_Calc"))


###############################################################
# 9. STRATEGY-LEVEL STATISTICAL INFERENCE
###############################################################

strategy_inference_list <- list()
inference_counter <- 0L

for (i in seq_along(strategy_names)) {
  strat <- strategy_names[i]
  x <- all_strategy_returns %>%
    dplyr::filter(Strategy == strat, is.finite(NetReturn)) %>%
    dplyr::arrange(TestIndex) %>%
    dplyr::pull(NetReturn)
  
  if (length(x) == 0L) next
  inference_counter <- inference_counter + 1L
  boot_res <- block_bootstrap_mean(x, B = N_BOOT, block_len = BLOCK_LEN, seed = 20260914L + i)
  
  strategy_inference_list[[inference_counter]] <- data.frame(
    Strategy           = strat,
    N                  = length(x),
    MeanReturn         = safe_mean(x),
    MedianReturn       = safe_median(x),
    SDReturn           = safe_sd(x),
    Q025               = safe_quantile(x, 0.025),
    Q975               = safe_quantile(x, 0.975),
    TTestPValue        = safe_t_test(x),
    WilcoxonPValue     = safe_wilcoxon(x),
    BootstrapMean      = boot_res$Estimate,
    BootstrapLower     = boot_res$Lower,
    BootstrapUpper     = boot_res$Upper,
    PositiveReturnRate = mean(x > 0, na.rm = TRUE),
    stringsAsFactors   = FALSE
  )
}

strategy_inference <- dplyr::bind_rows(strategy_inference_list)

if (nrow(strategy_inference) > 0L) {
  strategy_inference$TTestBH    <- safe_p_adjust(strategy_inference$TTestPValue, method = "BH")
  strategy_inference$WilcoxonBH <- safe_p_adjust(strategy_inference$WilcoxonPValue, method = "BH")
}


###############################################################
# 10. NEWEY--WEST HAC INFERENCE (LAG = 5)
###############################################################

newey_west_list <- list()
nw_counter <- 0L

for (strat in strategy_names) {
  x <- all_strategy_returns %>%
    dplyr::filter(Strategy == strat, is.finite(NetReturn)) %>%
    dplyr::arrange(TestIndex) %>%
    dplyr::pull(NetReturn)
  
  if (length(x) == 0L) next
  hac_res <- safe_hac_inference(x, lag = NW_LAG)
  
  nw_counter <- nw_counter + 1L
  newey_west_list[[nw_counter]] <- data.frame(
    Strategy   = strat,
    N          = hac_res$N,
    MeanReturn = hac_res$MeanReturn,
    HAC_SE     = hac_res$HAC_SE,
    HAC_t      = hac_res$HAC_t,
    HAC_p      = hac_res$HAC_p,
    NW_Lag     = NW_LAG,
    stringsAsFactors = FALSE
  )
}

newey_west_inference <- dplyr::bind_rows(newey_west_list)
if (nrow(newey_west_inference) > 0L) {
  newey_west_inference$HAC_BH <- safe_p_adjust(newey_west_inference$HAC_p, method = "BH")
}


###############################################################
# 11. ACTIVE STRATEGIES VS. BEST STATIC BENCHMARK (BY RETURN & CER)
###############################################################

bench_list_best <- unique(c(best_fixed_return_benchmark, best_fixed_cer_benchmark))
bench_list_best <- bench_list_best[!is.na(bench_list_best) & bench_list_best %in% fixed_strategies]

model_vs_best_list <- list()
best_counter <- 0L

if (length(active_strategies) > 0L && length(bench_list_best) > 0L) {
  for (b_name in bench_list_best) {
    bench_df <- all_strategy_returns %>%
      dplyr::filter(Strategy == b_name) %>%
      dplyr::select(TestIndex, BenchRet = NetReturn)
    
    for (m_name in active_strategies) {
      model_df <- all_strategy_returns %>%
        dplyr::filter(Strategy == m_name) %>%
        dplyr::select(TestIndex, ModelRet = NetReturn)
      
      paired <- dplyr::inner_join(model_df, bench_df, by = "TestIndex") %>%
        dplyr::filter(is.finite(ModelRet) & is.finite(BenchRet)) %>%
        dplyr::arrange(TestIndex)
      
      if (nrow(paired) < 5L) next
      
      diff_vec <- paired$ModelRet - paired$BenchRet
      best_counter <- best_counter + 1L
      boot_res <- block_bootstrap_mean(diff_vec, B = N_BOOT, block_len = BLOCK_LEN, seed = 20260914L + best_counter)
      hac_res  <- safe_hac_inference(diff_vec, lag = NW_LAG)
      
      model_vs_best_list[[best_counter]] <- data.frame(
        Model                  = m_name,
        Benchmark              = b_name,
        N                      = nrow(paired),
        MeanDifference         = safe_mean(diff_vec),
        MedianDifference       = safe_median(diff_vec),
        SDDifference           = safe_sd(diff_vec),
        HAC_SE                 = hac_res$HAC_SE,
        HAC_t                  = hac_res$HAC_t,
        HAC_p                  = hac_res$HAC_p,
        TTestPValue            = safe_t_test(diff_vec),
        WilcoxonPValue         = safe_wilcoxon(diff_vec),
        BootstrapMean          = boot_res$Estimate,
        BootstrapLower         = boot_res$Lower,
        BootstrapUpper         = boot_res$Upper,
        PositiveDifferenceRate = mean(diff_vec > 0, na.rm = TRUE),
        stringsAsFactors       = FALSE
      )
    }
  }
}

model_vs_best_inference <- dplyr::bind_rows(model_vs_best_list)
if (nrow(model_vs_best_inference) > 0L) {
  model_vs_best_inference$HAC_BH      <- safe_p_adjust(model_vs_best_inference$HAC_p, method = "BH")
  model_vs_best_inference$TTestBH     <- safe_p_adjust(model_vs_best_inference$TTestPValue, method = "BH")
  model_vs_best_inference$WilcoxonBH  <- safe_p_adjust(model_vs_best_inference$WilcoxonPValue, method = "BH")
}


###############################################################
# 12. ACTIVE STRATEGIES VS. ALL STATIC BENCHMARKS
###############################################################

model_vs_all_list <- list()
all_counter <- 0L

if (length(active_strategies) > 0L && length(fixed_strategies) > 0L) {
  for (m_name in active_strategies) {
    model_df <- all_strategy_returns %>%
      dplyr::filter(Strategy == m_name) %>%
      dplyr::select(TestIndex, ModelRet = NetReturn)
    
    for (b_name in fixed_strategies) {
      bench_df <- all_strategy_returns %>%
        dplyr::filter(Strategy == b_name) %>%
        dplyr::select(TestIndex, BenchRet = NetReturn)
      
      paired <- dplyr::inner_join(model_df, bench_df, by = "TestIndex") %>%
        dplyr::filter(is.finite(ModelRet) & is.finite(BenchRet)) %>%
        dplyr::arrange(TestIndex)
      
      if (nrow(paired) < 5L) next
      
      diff_vec <- paired$ModelRet - paired$BenchRet
      all_counter <- all_counter + 1L
      boot_res <- block_bootstrap_mean(diff_vec, B = N_BOOT, block_len = BLOCK_LEN, seed = 20261914L + all_counter)
      hac_res  <- safe_hac_inference(diff_vec, lag = NW_LAG)
      
      model_vs_all_list[[all_counter]] <- data.frame(
        Model                  = m_name,
        Benchmark              = b_name,
        N                      = nrow(paired),
        MeanDifference         = safe_mean(diff_vec),
        MedianDifference       = safe_median(diff_vec),
        SDDifference           = safe_sd(diff_vec),
        HAC_SE                 = hac_res$HAC_SE,
        HAC_t                  = hac_res$HAC_t,
        HAC_p                  = hac_res$HAC_p,
        TTestPValue            = safe_t_test(diff_vec),
        WilcoxonPValue         = safe_wilcoxon(diff_vec),
        BootstrapMean          = boot_res$Estimate,
        BootstrapLower         = boot_res$Lower,
        BootstrapUpper         = boot_res$Upper,
        PositiveDifferenceRate = mean(diff_vec > 0, na.rm = TRUE),
        stringsAsFactors       = FALSE
      )
    }
  }
}

model_vs_all_inference <- dplyr::bind_rows(model_vs_all_list)
if (nrow(model_vs_all_inference) > 0L) {
  model_vs_all_inference$HAC_BH      <- safe_p_adjust(model_vs_all_inference$HAC_p, method = "BH")
  model_vs_all_inference$TTestBH     <- safe_p_adjust(model_vs_all_inference$TTestPValue, method = "BH")
  model_vs_all_inference$WilcoxonBH  <- safe_p_adjust(model_vs_all_inference$WilcoxonPValue, method = "BH")
}


###############################################################
# 13. MULTI-CRITERIA STRATEGY ROBUSTNESS RANKING
###############################################################

sharpe_col_name <- intersect(c("SharpeRatio", "CalibratedSharpeRatio"), names(strategy_performance))[1]
hit_col_name    <- intersect(c("PositiveMonthRate", "HitRate"), names(strategy_performance))[1]
cer_available   <- "CER_Annualized" %in% names(strategy_performance)

robustness_data <- strategy_performance %>%
  dplyr::mutate(
    ReturnRank   = safe_rank(AnnualizedReturn, decreasing = TRUE),
    SharpeRank   = safe_rank(.data[[sharpe_col_name]], decreasing = TRUE),
    CERRank      = if (cer_available) safe_rank(CER_Annualized, decreasing = TRUE) else NA_real_,
    DrawdownRank = safe_rank(abs(MaximumDrawdown), decreasing = FALSE),
    CalmarRank   = safe_rank(CalmarRatio, decreasing = TRUE),
    HitRateRank  = if (!is.na(hit_col_name)) safe_rank(.data[[hit_col_name]], decreasing = TRUE) else NA_real_
  ) %>%
  dplyr::rowwise() %>%
  dplyr::mutate(
    RobustnessScore = mean(c(ReturnRank, SharpeRank, CERRank, DrawdownRank, CalmarRank, HitRateRank), na.rm = TRUE)
  ) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(RobustnessScore) %>%
  dplyr::mutate(RobustnessRank = dplyr::row_number())


###############################################################
# 14. FIGURES & VISUALIZATIONS
###############################################################

if (nrow(model_vs_best_inference) > 0L && !is.na(best_fixed_return_benchmark)) {
  plot_best_df <- model_vs_best_inference %>%
    dplyr::filter(Benchmark == best_fixed_return_benchmark)
  
  if (nrow(plot_best_df) > 0L) {
    p1 <- ggplot2::ggplot(plot_best_df, ggplot2::aes(x = stats::reorder(Model, MeanDifference), y = MeanDifference * 100)) +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
      ggplot2::geom_errorbar(ggplot2::aes(ymin = BootstrapLower * 100, ymax = BootstrapUpper * 100), width = 0.20, color = "navy") +
      ggplot2::geom_point(size = 3, color = "navy") +
      ggplot2::coord_flip() +
      ggplot2::labs(
        title    = "Active Strategy vs. Best Static Benchmark",
        subtitle = paste0("Moving-Block Bootstrap 95% CIs (Benchmark: ", best_fixed_return_benchmark, ")"),
        x        = "Active Forecast Strategy",
        y        = "Mean Monthly Return Difference (%)"
      ) +
      ggplot2::theme_minimal(base_size = 12) +
      ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
    
    ggplot2::ggsave(filename = file.path(OUTPUT_DIR, "18_Return_Difference_Confidence_Intervals.png"), plot = p1, width = 9, height = 6, dpi = 300)
  }
}

robustness_plot_data <- robustness_data %>% dplyr::filter(is.finite(RobustnessScore))
if (nrow(robustness_plot_data) > 0L) {
  p2 <- ggplot2::ggplot(robustness_plot_data, ggplot2::aes(x = stats::reorder(Strategy, -RobustnessScore), y = RobustnessScore, fill = Strategy)) +
    ggplot2::geom_col(show.legend = FALSE) +
    ggplot2::coord_flip() +
    ggplot2::labs(
      title    = "Financial Strategy Robustness Ranking",
      subtitle = "Lower average rank indicates stronger multi-metric performance",
      x        = "Strategy",
      y        = "Average Rank Across Metrics"
    ) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
  
  ggplot2::ggsave(filename = file.path(OUTPUT_DIR, "18_Strategy_Robustness.png"), plot = p2, width = 9, height = 7, dpi = 300)
}

nw_plot_data <- newey_west_inference %>% dplyr::filter(is.finite(MeanReturn))
if (nrow(nw_plot_data) > 0L) {
  nw_plot_data <- nw_plot_data %>%
    dplyr::mutate(
      Lower = (MeanReturn - 1.96 * HAC_SE) * 100,
      Upper = (MeanReturn + 1.96 * HAC_SE) * 100
    )
  
  p3 <- ggplot2::ggplot(nw_plot_data, ggplot2::aes(x = stats::reorder(Strategy, MeanReturn), y = MeanReturn * 100)) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = Lower, ymax = Upper), width = 0.20, color = "darkred") +
    ggplot2::geom_point(size = 3, color = "darkred") +
    ggplot2::coord_flip() +
    ggplot2::labs(
      title    = "Mean Strategy Monthly Return with Newey--West 95% CI",
      subtitle = paste0("HAC Bandwidth Lag = ", NW_LAG),
      x        = "Strategy",
      y        = "Mean Net Monthly Return (%)"
    ) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
  
  ggplot2::ggsave(filename = file.path(OUTPUT_DIR, "18_Newey_West_Mean_Return.png"), plot = p3, width = 9, height = 6, dpi = 300)
}


###############################################################
# 15. EXPORT CSV ARTIFACTS & FULL RDATA
###############################################################

readr::write_csv(strategy_inference,      file.path(OUTPUT_DIR, "18_Strategy_Inference.csv"))
readr::write_csv(model_vs_best_inference, file.path(OUTPUT_DIR, "18_Model_vs_Best_Benchmark_Inference.csv"))
readr::write_csv(model_vs_all_inference,  file.path(OUTPUT_DIR, "18_Model_vs_All_Benchmarks_Inference.csv"))
readr::write_csv(robustness_data,         file.path(OUTPUT_DIR, "18_Strategy_Robustness.csv"))
readr::write_csv(newey_west_inference,    file.path(OUTPUT_DIR, "18_Newey_West_Inference.csv"))

learned_strategies  <- active_strategies
best_fixed_strategy <- best_fixed_return_benchmark

save(
  strategy_performance,
  all_strategy_returns,
  wealth_data,
  paired_comparison,
  bootstrap_comparison,
  model_vs_best_fixed,
  best_fixed_strategy,
  best_fixed_return_benchmark,
  best_fixed_cer_benchmark,
  learned_switching,
  strategy_inference,
  newey_west_inference,
  model_vs_best_inference,
  model_vs_all_inference,
  robustness_data,
  learned_strategies,
  fixed_strategies,
  file = file.path(OUTPUT_DIR, "18_Financial_Strategy_Inference.RData")
)


###############################################################
# 16. CONSOLE SUMMARY
###############################################################

cat("\n============================================================\n")
cat("STRATEGY INFERENCE OVERVIEW (NW HAC & BLOCK BOOTSTRAP)\n")
cat("============================================================\n")
print(strategy_inference %>% dplyr::select(Strategy, MeanReturn, BootstrapLower, BootstrapUpper, TTestPValue, WilcoxonPValue, TTestBH))

cat("\n============================================================\n")
cat("ACTIVE STRATEGIES VS BEST FIXED BENCHMARKS (NW HAC & BH)\n")
cat("============================================================\n")
if (nrow(model_vs_best_inference) > 0L) {
  print(model_vs_best_inference %>% dplyr::select(Model, Benchmark, MeanDifference, HAC_p, HAC_BH, TTestBH, WilcoxonBH))
} else {
  cat("No valid paired comparisons generated.\n")
}

cat("\n============================================================\n")
cat("18_FINANCIAL_STRATEGY_INFERENCE.R COMPLETED SUCCESSFULLY\n")
cat("Results saved to directory: ", OUTPUT_DIR, "\n", sep = "")
cat("============================================================\n")
