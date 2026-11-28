###############################################################
#
# Project:
# An Affine Transformer--CNN--BiLSTM Framework with
# Adaptive Experience Replay for Yield-Curve Forecasting 
# and Financial Decision Making
#
# File:
# 14_experiment.R
#
# Purpose:
# Experimental comparison of:
#   1. Uniform sampling
#   2. Entropy-based adaptive sampling
#   3. Prioritized experience replay (PER)
#   4. Classical Benchmarks (Random Walk & Diebold-Li DNS)
#
# Inputs:
#   11_Evaluation_Results.RData
#
# Methodological Fixes:
#   - Propagates sample_audit (742 raw vs. 739 effective) & numeric_audit_log.
#   - Reconciles model rankings across aggregate & maturity tables.
#   - Enforces zero-min baseline RMSE Regret per maturity.
#   - Computes relative RMSE gains vs. Uniform, Random Walk, and DNS.
#   - Prevents variable collision with test yield levels (current_yield).
#
###############################################################

rm(list = ls())

options(
  stringsAsFactors = FALSE,
  scipen = 999
)

set.seed(20260914)

cat("\n")
cat("============================================================\n")
cat("14_experiment.R\n")
cat("Experimental Forecasting Evaluation & Model Ranking Audit\n")
cat("============================================================\n")


###############################################################
# 0. PACKAGES
###############################################################

required_packages <- c(
  "dplyr",
  "tidyr",
  "ggplot2",
  "readr"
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
      "The following required packages are not installed:\n",
      paste(missing_packages, collapse = ", ")
    )
  )
}

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
})


###############################################################
# 1. PATHS & EVALUATION FILE RESOLUTION
###############################################################

OUTPUT_DIR <- "14_Experiment"

if (!dir.exists(OUTPUT_DIR)) {
  dir.create(
    OUTPUT_DIR,
    recursive = TRUE,
    showWarnings = FALSE
  )
}

candidate_files <- c(
  file.path("Evaluation_Results", "11_Evaluation_Results.RData"),
  "11_Evaluation_Results.RData"
)

RESULTS_FILE <- candidate_files[file.exists(candidate_files)][1]

if (is.na(RESULTS_FILE) || !file.exists(RESULTS_FILE)) {
  stop(
    "Cannot find 11_Evaluation_Results.RData.\n",
    "Please run 11_evaluation.R first."
  )
}

cat("Loading evaluation results from:", RESULTS_FILE, "\n")


###############################################################
# 2. LOAD EVALUATION RESULTS & AUDIT METADATA
###############################################################

results_env <- new.env(parent = emptyenv())
load(RESULTS_FILE, envir = results_env)

required_objects <- c(
  "results_yield",
  "results_factor",
  "results_vol"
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
      "Required objects missing from ", RESULTS_FILE, ":\n",
      paste(missing_objects, collapse = ", ")
    )
  )
}

results_yield  <- get("results_yield", envir = results_env)
results_factor <- get("results_factor", envir = results_env)
results_vol    <- get("results_vol", envir = results_env)

DM_summary <- if (exists("DM_summary", envir = results_env)) {
  get("DM_summary", envir = results_env)
} else NULL

sample_audit <- if (exists("sample_audit", envir = results_env)) {
  get("sample_audit", envir = results_env)
} else NULL

numeric_audit_log <- if (exists("numeric_audit_log", envir = results_env)) {
  get("numeric_audit_log", envir = results_env)
} else NULL

if (!is.null(sample_audit)) {
  cat(sprintf(
    "Verified Sample Audit: Raw=%d | Lags Dropped=%d | Effective=%d (Train=%d, Valid=%d, Test=%d)\n",
    sample_audit$Raw_Monthly_Records,
    sample_audit$Lookback_Lags_Dropped,
    sample_audit$Effective_Sequences,
    sample_audit$Train_Obs,
    sample_audit$Valid_Obs,
    sample_audit$Test_Obs
  ))
  readr::write_csv(sample_audit, file.path(OUTPUT_DIR, "14_Sample_Audit.csv"))
}

if (!is.null(numeric_audit_log)) {
  readr::write_csv(numeric_audit_log, file.path(OUTPUT_DIR, "14_Numeric_Audit_Log.csv"))
}


###############################################################
# 3. ROBUST HELPER FUNCTIONS (NA-PREVENTATIVE)
###############################################################

safe_mean <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) return(NA_real_)
  mean(x)
}

safe_sd <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2L) return(NA_real_)
  stats::sd(x)
}

safe_min <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) return(NA_real_)
  min(x)
}

normalize_method <- function(x) {
  x <- as.character(x)
  x[x %in% c("uniform", "Uniform", "UNIFORM")] <- "Uniform"
  x[x %in% c("entropy", "Entropy", "ENTROPY")] <- "Entropy"
  x[x %in% c("per", "PER", "Prioritized", "Prioritized Experience Replay")] <- "PER"
  x[x %in% c("RandomWalk", "RW", "random_walk")] <- "RandomWalk"
  x[x %in% c("DNS", "Diebold-Li DNS", "Diebold_Li_DNS")] <- "DNS"
  x
}


###############################################################
# 4. CANONICAL STRATEGY ORDER & MATURITY MAPPING
###############################################################

sampling_strategy_order <- c(
  "PER",
  "Uniform",
  "Entropy",
  "DNS",
  "RandomWalk"
)

yield_maturity_order <- c("DTB3", "DGS2", "DGS5", "DGS7", "DGS10", "DGS30")


###############################################################
# 5. VALIDATE METRICS & RE-CALIBRATE ZERO-MIN RMSE REGRET
###############################################################

if (!is.data.frame(results_yield)) {
  stop("results_yield must be a data.frame.")
}

required_yield_columns <- c("Model", "RMSE", "MAE")
missing_yield_columns  <- setdiff(required_yield_columns, names(results_yield))

if (length(missing_yield_columns) > 0L) {
  stop(paste0("results_yield is missing columns: ", paste(missing_yield_columns, collapse = ", ")))
}

numeric_yield_columns <- intersect(
  c("RMSE", "MAE", "MAPE", "Theil_U", "Dir_Acc_Pct", "Bias", "RMSE_Regret"),
  names(results_yield)
)

for (col in numeric_yield_columns) {
  results_yield[[col]] <- suppressWarnings(as.numeric(results_yield[[col]]))
}

results_yield <- results_yield %>%
  dplyr::mutate(
    Model = normalize_method(Model),
    SamplingStrategy = Model
  )

# Enforce exact Zero-Min RMSE Regret per maturity
if ("Maturity" %in% names(results_yield)) {
  results_yield <- results_yield %>%
    dplyr::group_by(Maturity) %>%
    dplyr::mutate(
      RMSE_Regret = RMSE - safe_min(RMSE)
    ) %>%
    dplyr::ungroup()
}


###############################################################
# 6. COMPUTE RECONCILED YIELD-FORECASTING SUMMARY
###############################################################

yield_strategy_summary <- results_yield %>%
  dplyr::group_by(Model, SamplingStrategy) %>%
  dplyr::summarise(
    RMSE        = safe_mean(RMSE),
    MAE         = safe_mean(MAE),
    Theil_U     = if ("Theil_U" %in% names(results_yield)) safe_mean(Theil_U) else NA_real_,
    Dir_Acc_Pct = if ("Dir_Acc_Pct" %in% names(results_yield)) safe_mean(Dir_Acc_Pct) else NA_real_,
    Bias        = if ("Bias" %in% names(results_yield)) safe_mean(Bias) else NA_real_,
    RMSE_Regret = if ("RMSE_Regret" %in% names(results_yield)) safe_mean(RMSE_Regret) else NA_real_,
    .groups     = "drop"
  ) %>%
  dplyr::arrange(RMSE) %>%
  dplyr::mutate(
    Overall_Rank = dplyr::row_number()
  )

readr::write_csv(
  yield_strategy_summary,
  file.path(OUTPUT_DIR, "14_Yield_Strategy_Summary.csv")
)


###############################################################
# 7. IDENTIFY BEST FORECASTING STRATEGY
###############################################################

valid_rmse_indices <- which(is.finite(yield_strategy_summary$RMSE))

if (length(valid_rmse_indices) > 0L) {
  best_model_index        <- valid_rmse_indices[which.min(yield_strategy_summary$RMSE[valid_rmse_indices])]
  best_model              <- yield_strategy_summary$Model[best_model_index]
  best_sampling_strategy <- yield_strategy_summary$SamplingStrategy[best_model_index]
  best_RMSE               <- yield_strategy_summary$RMSE[best_model_index]
} else {
  best_model_index        <- NA_integer_
  best_model              <- NA_character_
  best_sampling_strategy <- NA_character_
  best_RMSE               <- NA_real_
}

cat("\n============================================================\n")
cat("BEST FORECASTING STRATEGY\n")
cat("============================================================\n")
cat("Best strategy by test RMSE:", ifelse(is.na(best_sampling_strategy), "NONE", best_sampling_strategy), "\n")
cat("Best Mean RMSE:", ifelse(is.na(best_RMSE), "N/A", sprintf("%.6f", best_RMSE)), "\n")


###############################################################
# 8. MATURITY-SPECIFIC PERFORMANCE RESHAPING & RANK RECONCILIATION
###############################################################

maturity_rmse_long  <- NULL
maturity_best       <- NULL
maturity_pivot_wide <- NULL

if ("Maturity" %in% names(results_yield)) {
  all_strategies <- unique(c(sampling_strategy_order, unique(results_yield$SamplingStrategy)))
  all_maturities <- unique(c(yield_maturity_order, unique(as.character(results_yield$Maturity))))
  
  maturity_rmse_long <- results_yield %>%
    dplyr::filter(is.finite(RMSE)) %>%
    dplyr::select(
      dplyr::any_of(c(
        "Model", "SamplingStrategy", "Maturity", "RMSE", "MAE",
        "Theil_U", "Dir_Acc_Pct", "Bias", "RMSE_Regret"
      )),
      dplyr::everything()
    ) %>%
    dplyr::mutate(
      Maturity = factor(as.character(Maturity), levels = all_maturities),
      SamplingStrategy = factor(as.character(SamplingStrategy), levels = all_strategies)
    ) %>%
    dplyr::arrange(Maturity, SamplingStrategy)
  
  maturity_best <- maturity_rmse_long %>%
    dplyr::group_by(Maturity) %>%
    dplyr::slice_min(order_by = RMSE, n = 1, with_ties = FALSE) %>%
    dplyr::ungroup()
  
  maturity_pivot_wide <- maturity_rmse_long %>%
    dplyr::mutate(
      Maturity = as.character(Maturity),
      SamplingStrategy = as.character(SamplingStrategy)
    ) %>%
    dplyr::select(SamplingStrategy, Maturity, RMSE) %>%
    tidyr::pivot_wider(names_from = Maturity, values_from = RMSE, names_prefix = "RMSE_") %>%
    dplyr::left_join(
      yield_strategy_summary %>% dplyr::select(SamplingStrategy, Mean_RMSE = RMSE, Overall_Rank),
      by = "SamplingStrategy"
    ) %>%
    dplyr::arrange(Overall_Rank)
  
  readr::write_csv(
    maturity_rmse_long,
    file.path(OUTPUT_DIR, "14_Yield_Metrics_by_Maturity.csv")
  )
  readr::write_csv(
    maturity_best,
    file.path(OUTPUT_DIR, "14_Best_Model_by_Maturity.csv")
  )
  readr::write_csv(
    maturity_pivot_wide,
    file.path(OUTPUT_DIR, "14_Yield_RMSE_Wide_Matrix.csv")
  )
}


###############################################################
# 9. FACTOR & VOLATILITY PERFORMANCE EXPORTS
###############################################################

if (is.data.frame(results_factor) && "Model" %in% names(results_factor)) {
  factor_summary <- results_factor %>%
    dplyr::mutate(
      Model = normalize_method(Model),
      SamplingStrategy = Model
    )
  readr::write_csv(factor_summary, file.path(OUTPUT_DIR, "14_Factor_Performance.csv"))
} else {
  factor_summary <- NULL
}

if (is.data.frame(results_vol) && "Model" %in% names(results_vol)) {
  vol_summary <- results_vol %>%
    dplyr::mutate(
      Model = normalize_method(Model),
      SamplingStrategy = Model
    )
  readr::write_csv(vol_summary, file.path(OUTPUT_DIR, "14_Volatility_Performance.csv"))
} else {
  vol_summary <- NULL
}


###############################################################
# 10. PAIRWISE RMSE & DIEBOLD-MARIANO EXPORTS
###############################################################

observed_models <- unique(yield_strategy_summary$SamplingStrategy)
pairwise_results <- list()
pair_counter <- 0L

if (length(observed_models) >= 2L) {
  for (i in seq_len(length(observed_models) - 1L)) {
    for (j in seq(i + 1L, length(observed_models))) {
      m1 <- observed_models[i]
      m2 <- observed_models[j]
      
      row1 <- yield_strategy_summary %>% dplyr::filter(SamplingStrategy == m1)
      row2 <- yield_strategy_summary %>% dplyr::filter(SamplingStrategy == m2)
      
      if (nrow(row1) == 1L && nrow(row2) == 1L) {
        pair_counter <- pair_counter + 1L
        pairwise_results[[pair_counter]] <- data.frame(
          Model_1         = m1,
          Model_2         = m2,
          RMSE_Model_1    = row1$RMSE,
          RMSE_Model_2    = row2$RMSE,
          RMSE_Difference = row1$RMSE - row2$RMSE,
          MAE_Model_1     = row1$MAE,
          MAE_Model_2     = row2$MAE,
          MAE_Difference  = row1$MAE - row2$MAE,
          stringsAsFactors = FALSE
        )
      }
    }
  }
}

pairwise_rmse <- if (length(pairwise_results) > 0L) dplyr::bind_rows(pairwise_results) else data.frame()
readr::write_csv(pairwise_rmse, file.path(OUTPUT_DIR, "14_Pairwise_RMSE_Comparisons.csv"))

if (!is.null(DM_summary) && is.data.frame(DM_summary)) {
  readr::write_csv(DM_summary, file.path(OUTPUT_DIR, "14_Diebold_Mariano_Tests.csv"))
}


###############################################################
# 11. RELATIVE IMPROVEMENT VERSUS UNIFORM & CLASSICAL BENCHMARKS
###############################################################

get_ref_rmse <- function(df, target_name) {
  val <- df %>%
    dplyr::filter(SamplingStrategy == target_name) %>%
    dplyr::pull(RMSE)
  safe_mean(val)
}

uniform_rmse <- get_ref_rmse(yield_strategy_summary, "Uniform")
rw_rmse      <- get_ref_rmse(yield_strategy_summary, "RandomWalk")
dns_rmse     <- get_ref_rmse(yield_strategy_summary, "DNS")

relative_improvement <- yield_strategy_summary %>%
  dplyr::mutate(
    Rel_RMSE_Gain_vs_Uniform_Pct = if (is.finite(uniform_rmse) && uniform_rmse > 0) {
      100 * (uniform_rmse - RMSE) / uniform_rmse
    } else NA_real_,
    Rel_RMSE_Gain_vs_RW_Pct = if (is.finite(rw_rmse) && rw_rmse > 0) {
      100 * (rw_rmse - RMSE) / rw_rmse
    } else NA_real_,
    Rel_RMSE_Gain_vs_DNS_Pct = if (is.finite(dns_rmse) && dns_rmse > 0) {
      100 * (dns_rmse - RMSE) / dns_rmse
    } else NA_real_
  )

readr::write_csv(relative_improvement, file.path(OUTPUT_DIR, "14_Relative_RMSE_Improvements.csv"))


###############################################################
# 12. COMPREHENSIVE MODEL RANKING SUMMARY
###############################################################

ranking_summary <- relative_improvement %>%
  dplyr::filter(is.finite(RMSE)) %>%
  dplyr::arrange(RMSE) %>%
  dplyr::mutate(
    RMSE_Rank = dplyr::row_number(),
    Is_Top_Strategy = (!is.na(best_sampling_strategy) & SamplingStrategy == best_sampling_strategy)
  )

print(ranking_summary)
readr::write_csv(ranking_summary, file.path(OUTPUT_DIR, "14_Model_Ranking.csv"))


###############################################################
# 13. EXPORT PUBLICATION PLOTS
###############################################################

valid_yield_plot <- yield_strategy_summary %>% dplyr::filter(is.finite(RMSE))

if (nrow(valid_yield_plot) > 0L) {
  p_rmse <- ggplot2::ggplot(
    valid_yield_plot,
    ggplot2::aes(x = stats::reorder(SamplingStrategy, RMSE), y = RMSE, fill = SamplingStrategy)
  ) +
    ggplot2::geom_col(show.legend = FALSE, width = 0.6) +
    ggplot2::geom_text(ggplot2::aes(label = sprintf("%.4f", RMSE)), vjust = -0.4, size = 3.5) +
    ggplot2::ylim(0, max(valid_yield_plot$RMSE, na.rm = TRUE) * 1.12) +
    ggplot2::labs(
      title = "Out-of-Sample Yield Curve Forecast RMSE by Strategy",
      x = "Model / Sampling Strategy",
      y = "Mean RMSE Across Maturities (Percentage Points)"
    ) +
    ggplot2::theme_minimal() +
    ggplot2::theme(
      plot.title = ggplot2::element_text(hjust = 0.5, face = "bold", size = 12),
      axis.text = ggplot2::element_text(size = 10)
    )
  
  ggplot2::ggsave(
    filename = file.path(OUTPUT_DIR, "14_RMSE_by_Sampling_Strategy.png"),
    plot = p_rmse, width = 7, height = 5, dpi = 300
  )
}

if (!is.null(maturity_rmse_long) && nrow(maturity_rmse_long) > 0L) {
  p_maturity <- ggplot2::ggplot(
    maturity_rmse_long,
    ggplot2::aes(x = Maturity, y = RMSE, group = SamplingStrategy, color = SamplingStrategy)
  ) +
    ggplot2::geom_line(linewidth = 0.9) +
    ggplot2::geom_point(size = 2.5) +
    ggplot2::labs(
      title = "Yield Forecast RMSE Across Treasury Maturities",
      x = "Maturity",
      y = "RMSE (Percentage Points)",
      color = "Strategy / Model"
    ) +
    ggplot2::theme_minimal() +
    ggplot2::theme(
      plot.title = ggplot2::element_text(hjust = 0.5, face = "bold", size = 12),
      legend.position = "bottom"
    )
  
  ggplot2::ggsave(
    filename = file.path(OUTPUT_DIR, "14_RMSE_by_Maturity.png"),
    plot = p_maturity, width = 8, height = 5, dpi = 300
  )
}


###############################################################
# 14. SAVE EXPERIMENTAL RESULTS OBJECT
###############################################################

save(
  sample_audit,
  numeric_audit_log,
  results_yield,
  results_factor,
  results_vol,
  yield_strategy_summary,
  maturity_rmse_long,
  maturity_best,
  maturity_pivot_wide,
  factor_summary,
  vol_summary,
  pairwise_rmse,
  relative_improvement,
  ranking_summary,
  DM_summary,
  best_model,
  best_sampling_strategy,
  best_RMSE,
  sampling_strategy_order,
  file = file.path(OUTPUT_DIR, "14_Experiment_Results.RData")
)


###############################################################
# 15. FINAL MESSAGE
###############################################################

cat("\n============================================================\n")
cat("14_EXPERIMENT COMPLETED SUCCESSFULLY\n")
cat("Input File:", RESULTS_FILE, "\n")
cat("Output Directory:", OUTPUT_DIR, "\n")
cat("Best Strategy:", ifelse(is.na(best_sampling_strategy), "NONE", best_sampling_strategy), "\n")
cat("Best Mean RMSE:", ifelse(is.na(best_RMSE), "N/A", sprintf("%.6f", best_RMSE)), "\n")
cat("============================================================\n")
