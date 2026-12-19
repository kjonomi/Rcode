###############################################################################
# GRAPH-FREQUENCY VS GRAPH-CONVOLUTION REPRESENTATION LEARNING
# FOR CAUSAL INVESTMENT DECISION-MAKING  --  REAL-DATA APPLICATION (REVISED)
#
# Data   : financial_data.rdata
# Source : https://github.com/kjonomi/Rcode/tree/main/Causal_Investment
# Models : 1. CNN-LSTM   2. GF-CNN-LSTM   3. GCN-CNN-LSTM
#
# ---------------------------------------------------------------------------
# SUMMARY OF CHANGES (R1/R3/R5/R6 = reviewer number, -k = comment number)
# ---------------------------------------------------------------------------
# DATA / DESIGN DOCUMENTATION
#  [1]  Data description table, missing-value report, price/return and
#       percent/decimal detection, QQQ and TLT always kept among the nodes
#       (the old "first 20 columns" rule could silently drop them).
#                                                    (R6-2, R6-6, R5-13..16)
#  [2]  Written specification: observation unit, treatment, outcomes,
#       covariates, nuisance models, splits.        (R5-13..16, R5-21, R5-23)
#  [3]  Split sizes and date ranges saved; an EMBARGO of LOOKBACK windows is
#       placed between train / validation / test, because rolling windows
#       overlap (the old split leaked through overlapping windows). (R5-18, R5-21)
# CAUSAL VALIDITY
#  [4]  OVERLAP / POSITIVITY diagnostics. Treatment is a deterministic function
#       of the pre-window returns that are also in the covariates, so the
#       propensity score is expected to hit its bounds. Clipped share,
#       arm-wise PS, weight ESS and a trimmed DR ATE are reported. (R5-17)
#  [5]  E-values for unmeasured confounding.                          (R1-9)
#  [6]  Blocked, purged K-fold cross-fitting (K = 2, 5, 10) for the ATE.   (R1-7)
# INFERENCE UNDER DEPENDENCE
#  [7]  Newey-West HAC SE and moving-block-bootstrap CI for the DR ATE
#       (the iid SE is kept for comparison).                  (R5-18, R5-19)
#  [8]  Regime analysis: high/low volatility and early/late test halves. (R5-18)
#  [9]  Neural training repeated over N_SEEDS seeds; mean and SD reported.
#                                                          (R5-9, R5-10)
# DECISION EVALUATION
#  [10] Realised strategy returns now separated from the causal DR policy
#       value, and labelled as backtests, not causal value.        (R5-25)
#  [11] Transaction costs, turnover, Sharpe, max drawdown, and baselines
#       (always-QQQ, always-TLT, 50/50, observational rule).       (R5-26)
# GRAPH
#  [12] Threshold sensitivity (0.10-0.40), placebo (permuted) graph, empty
#       graph, and frequency truncation.                   (R1-3, R5-20, R1-5)
#  [13] Graph construction documented (nodes, edges, weights, components);
#       centrality and frequency-energy tables for interpretation.
#                                                       (R6-4, R6-9, R1-1)
# REPRODUCIBILITY
#  [14] Parameter counts, training time, all settings, sessionInfo. (R1-4, R5-22/23/24)
#
# IMPORTANT CAVEATS (state them in the paper):
#  * Y1 - Y0 = QQQ return minus TLT return is a REALISED cross-asset difference,
#    not an identified causal effect; PEHE / CATE correlation here measure
#    predictive agreement with it.
#  * Because A is a function of covariates, positivity fails by construction.
#    Read the DR estimates together with the overlap diagnostics.
###############################################################################

rm(list = ls())
gc()

###############################################################################
# 0. PACKAGES
###############################################################################

required_packages <- c("keras3", "tensorflow", "ranger", "dplyr", "tidyr", "ggplot2")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}
library(keras3); library(tensorflow); library(ranger)
library(dplyr); library(tidyr); library(ggplot2)

banner <- function(x) cat("\n", strrep("=", 60), "\n", x, "\n", strrep("=", 60), "\n", sep = "")

###############################################################################
# 1. SETTINGS
###############################################################################

SEED <- 20260830
set.seed(SEED)
try(tensorflow::tf$random$set_seed(SEED), silent = TRUE)

LOOKBACK <- 30                 # observation = one rolling window of 30 days
GAP      <- LOOKBACK           # embargo between splits (overlapping windows)
TRAIN_PROP <- 0.60; VALID_PROP <- 0.20      # shares of the usable windows; rest = test

NUM_TREES <- 500; MIN_NODE_SIZE <- 10
MIN_PS <- 0.05; MAX_PS <- 0.95
TRIM_LO <- 0.10; TRIM_HI <- 0.90            # trimmed-DR overlap region

EPOCHS <- 40; BATCH_SIZE <- 32; LEARNING_RATE <- 0.001
LATENT_DIM <- 32; PATIENCE <- 7

GRAPH_THRESHOLD <- 0.20        # |corr| threshold (main specification)
GRAPH_WEIGHTED  <- TRUE        # TRUE: weights = |corr|; FALSE: binary edges
MAX_ASSETS <- 20

N_SEEDS <- 5                   # neural-training seeds, main specification
SENS_N_SEEDS <- 1              # seeds per sensitivity variant
THRESHOLD_GRID <- c(0.10, 0.15, 0.20, 0.30, 0.40)
FREQ_GRID <- c(0.95, 0.80)     # retained-energy targets for GF truncation
K_GRID <- c(2, 5, 10)          # blocked cross-fitting folds
RUN_SENSITIVITY <- TRUE

BOOT_B <- 1000                 # block-bootstrap resamples
COST_BPS_ONE_WAY <- 5          # transaction cost per trade leg (basis points)
TRADING_DAYS <- 252

PRICE_MODE  <- "auto"          # "auto" | "returns" | "prices"
RETURN_UNIT <- "auto"          # "auto" | "decimal" | "percent"

ALL_MODELS <- c("CNN-LSTM", "GF-CNN-LSTM", "GCN-CNN-LSTM")

OUTPUT_DIR <- "financial_graph_causal_results_revised"
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

###############################################################################
# 2. DOWNLOAD AND LOAD DATA
###############################################################################

DATA_URL <- "https://github.com/kjonomi/Rcode/raw/refs/heads/main/Causal_Investment/financial_data.rdata"
DATA_FILE <- "financial_data.rdata"
if (!file.exists(DATA_FILE)) download.file(DATA_URL, destfile = DATA_FILE, mode = "wb")

banner("LOADING FINANCIAL_DATA.RDATA")
loaded_objects <- load(DATA_FILE)
for (obj in loaded_objects) {
  cat("OBJECT:", obj, "| CLASS:", paste(class(get(obj)), collapse = "/"),
      "| DIM:", paste(dim(get(obj)), collapse = " x "), "\n")
}

cands <- loaded_objects[sapply(loaded_objects, function(x) {
  o <- get(x); is.data.frame(o) || is.matrix(o) })]
if (length(cands) == 0) stop("No data.frame or matrix found in financial_data.rdata.")
DATA_OBJECT <- cands[which.max(sapply(cands, function(x) prod(dim(get(x)))))]
finance <- as.data.frame(get(DATA_OBJECT))
cat("\nSelected data object:", DATA_OBJECT, "\n")

###############################################################################
# 3. DATES, VARIABLES, ASSET SELECTION                       [R6-2, R6-6]
###############################################################################

date_var <- intersect(c("date", "Date", "DATE", "time", "Time", "timestamp", "Timestamp"),
                      names(finance))[1]
d <- NULL
if (!is.na(date_var)) d <- tryCatch(as.Date(finance[[date_var]]), error = function(e) NULL)
if (is.null(d)) d <- tryCatch(suppressWarnings(as.Date(rownames(finance))),
                              error = function(e) NULL)
finance$date <- if (!is.null(d) && !anyNA(d)) d else seq_len(nrow(finance))
if (inherits(finance$date, "Date")) finance <- finance[order(finance$date), ]

numeric_vars <- setdiff(names(finance)[sapply(finance, is.numeric)], c("date", date_var))
numeric_vars <- numeric_vars[sapply(finance[numeric_vars], function(x) sd(x, na.rm = TRUE) > 0)]

TREATMENT_ASSET <- if ("QQQ" %in% numeric_vars) "QQQ" else numeric_vars[1]
CONTROL_ASSET   <- if ("TLT" %in% numeric_vars) "TLT" else numeric_vars[2]
must <- c(TREATMENT_ASSET, CONTROL_ASSET)           # always kept as graph nodes
ASSETS <- c(must, head(setdiff(numeric_vars, must), MAX_ASSETS - 2))
N_ASSETS <- length(ASSETS)
if (N_ASSETS < 3) stop("At least three numeric series are required.")
cat("Graph nodes:", paste(ASSETS, collapse = ", "), "\n")
cat("Treatment asset:", TREATMENT_ASSET, "| Control asset:", CONTROL_ASSET, "\n")

# Data description and missing values (before cleaning)
data_description <- do.call(rbind, lapply(ASSETS, function(a) {
  x <- finance[[a]]
  data.frame(series = a, n_obs = sum(is.finite(x)), n_missing = sum(!is.finite(x)),
             mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE),
             min = min(x, na.rm = TRUE), max = max(x, na.rm = TRUE))
}))
write.csv(data_description, file.path(OUTPUT_DIR, "data_description.csv"), row.names = FALSE)

n_raw_rows <- nrow(finance)
finance <- finance[complete.cases(finance[, ASSETS]), c("date", ASSETS)]
n_dropped <- n_raw_rows - nrow(finance)
cat("Rows dropped for missing values:", n_dropped, "of", n_raw_rows, "\n")

vals <- as.matrix(finance[, ASSETS]); dates <- finance$date

# Price -> log-return conversion if needed
is_price <- PRICE_MODE == "prices" || (PRICE_MODE == "auto" && all(vals > 0))
if (is_price) {
  message("Series look like PRICES: converting to log returns.")
  vals <- apply(log(vals), 2, diff); dates <- dates[-1]
}
# Percent -> decimal
is_pct <- RETURN_UNIT == "percent" || (RETURN_UNIT == "auto" && median(abs(vals)) > 0.1)
if (is_pct) {
  message("Returns look like PERCENT: dividing by 100 (set RETURN_UNIT to override).")
  vals <- vals / 100
}
returns <- vals; N_TOTAL <- nrow(returns)
if (any(!is.finite(returns))) stop("Non-finite returns after cleaning.")
cat("Observations:", N_TOTAL, "| period:", format(min(dates)), "to", format(max(dates)), "\n")

###############################################################################
# 4. FUNCTIONAL WINDOWS, TREATMENT, OUTCOMES              [R5-13, 14, 15]
###############################################################################
# Observation i = rolling window of the LOOKBACK days ending at day i+LOOKBACK-1;
# decision date = that day's close; outcome date = next trading day.
# A_i = 1 if sum of QQQ returns over the window > sum of TLT returns.
# Y1_i = next-day QQQ return, Y0_i = next-day TLT return, Y_i = Y1 if A=1 else Y0.

make_functional_windows <- function(R, lookback) {
  n_w <- nrow(R) - lookback
  if (n_w <= 0) stop("LOOKBACK too large.")
  X <- array(0, c(n_w, lookback, ncol(R)))
  for (i in seq_len(n_w)) X[i, , ] <- R[i:(i + lookback - 1), , drop = FALSE]
  X
}

X_raw <- make_functional_windows(returns, LOOKBACK)
N <- dim(X_raw)[1]
analysis_dates <- dates[(LOOKBACK + 1):N_TOTAL]          # outcome date

qqq_i <- match(TREATMENT_ASSET, ASSETS); tlt_i <- match(CONTROL_ASSET, ASSETS)
Y1 <- returns[(LOOKBACK + 1):N_TOTAL, qqq_i]
Y0 <- returns[(LOOKBACK + 1):N_TOTAL, tlt_i]
recent_treat   <- apply(X_raw[, , qqq_i, drop = FALSE], 1, sum)
recent_control <- apply(X_raw[, , tlt_i, drop = FALSE], 1, sum)
MOMENTUM_GAP <- recent_treat - recent_control
A <- as.integer(MOMENTUM_GAP > 0)
Y <- ifelse(A == 1, Y1, Y0)
BENCHMARK_CATE <- Y1 - Y0
BENCHMARK_ATE <- mean(BENCHMARK_CATE)
VOL_QQQ <- apply(X_raw[, , qqq_i, drop = FALSE], 1, sd)
VOL_TLT <- apply(X_raw[, , tlt_i, drop = FALSE], 1, sd)

cat("Windows:", N, "| treated:", sum(A == 1), "| control:", sum(A == 0), "\n")
if (sum(A == 1) < 30 || sum(A == 0) < 30) stop("A treatment arm has < 30 observations.")

###############################################################################
# 5. TIME-ORDERED SPLIT WITH EMBARGO                         [R5-18, R5-21]
###############################################################################

usable <- N - 2 * GAP
n_train <- floor(TRAIN_PROP * usable); n_valid <- floor(VALID_PROP * usable)
train_idx <- seq_len(n_train)
valid_idx <- n_train + GAP + seq_len(n_valid)
test_idx  <- (max(valid_idx) + GAP + 1):N
fit_idx   <- c(train_idx, valid_idx)                    # nuisance-model training rows
if (length(test_idx) < 100) stop("Test period too short.")

split_info <- data.frame(
  split = c("Train", "Validation", "Test"),
  n_windows = c(length(train_idx), length(valid_idx), length(test_idx)),
  first_outcome_date = format(analysis_dates[c(min(train_idx), min(valid_idx), min(test_idx))]),
  last_outcome_date  = format(analysis_dates[c(max(train_idx), max(valid_idx), max(test_idx))]),
  n_treated = c(sum(A[train_idx]), sum(A[valid_idx]), sum(A[test_idx])))
write.csv(split_info, file.path(OUTPUT_DIR, "sample_split_summary.csv"), row.names = FALSE)
print(split_info, row.names = FALSE)

###############################################################################
# 6. TRAINING-ONLY STANDARDISATION, COVARIATES B, GRAPH INPUTS
###############################################################################

train_rows <- seq_len(max(train_idx) + LOOKBACK)        # raw rows seen in training windows
mu_train <- colMeans(returns[train_rows, , drop = FALSE])
sd_train <- apply(returns[train_rows, , drop = FALSE], 2, sd)
sd_train[!is.finite(sd_train) | sd_train == 0] <- 1
returns_scaled <- sweep(sweep(returns, 2, mu_train, "-"), 2, sd_train, "/")
X <- make_functional_windows(returns_scaled, LOOKBACK)
train_returns <- returns_scaled[train_rows, , drop = FALSE]

# B = window mean and window SD of every standardised series (2 x N_ASSETS),
# standardised with training statistics.
B_raw <- cbind(apply(X, c(1, 3), mean), apply(X, c(1, 3), sd))
B_raw[!is.finite(B_raw)] <- 0
B_mu <- colMeans(B_raw[train_idx, , drop = FALSE])
B_sd <- apply(B_raw[train_idx, , drop = FALSE], 2, sd)
B_sd[!is.finite(B_sd) | B_sd == 0] <- 1
B_all <- sweep(sweep(B_raw, 2, B_mu, "-"), 2, B_sd, "/")
colnames(B_all) <- c(paste0("Bmean_", ASSETS), paste0("Bsd_", ASSETS))

###############################################################################
# 7. GRAPH CONSTRUCTION                                       [R6-4, R1-1]
###############################################################################
# Nodes = financial series. Edge (i,j) iff |corr_train(i,j)| >= threshold.
# Edge weight = |corr| (or 1 if GRAPH_WEIGHTED = FALSE). Correlations use the
# TRAINING period only.

build_graph <- function(R_train, threshold, weighted = TRUE) {
  C <- cor(R_train, use = "pairwise.complete.obs"); C[!is.finite(C)] <- 0
  Ag <- abs(C); Ag[Ag < threshold] <- 0; diag(Ag) <- 0
  if (!weighted) Ag <- (Ag > 0) * 1
  dimnames(Ag) <- list(ASSETS, ASSETS); Ag
}
permute_graph <- function(Ag) { pm <- sample(nrow(Ag)); Ag[pm, pm] }   # placebo

graph_operators <- function(Ag) {
  p <- nrow(Ag)
  L <- diag(rowSums(Ag), nrow = p) - Ag
  eg <- eigen((L + t(L)) / 2, symmetric = TRUE)
  o <- order(eg$values)
  At <- Ag + diag(p); dg <- rowSums(At)
  Dm <- diag(1 / sqrt(pmax(dg, 1e-8)), nrow = p)
  list(U = eg$vectors[, o, drop = FALSE], lambda = eg$values[o],
       A_norm = (Dm %*% At %*% Dm + t(Dm %*% At %*% Dm)) / 2)
}

n_components <- function(Ag) sum(graph_operators(Ag)$lambda < 1e-8)
graph_density <- function(Ag) sum(Ag[upper.tri(Ag)] > 0) / (nrow(Ag) * (nrow(Ag) - 1) / 2)

apply_p_matrix <- function(X, M) {
  dd <- dim(X); array(matrix(X, dd[1] * dd[2], dd[3]) %*% M, dim = c(dd[1], dd[2], ncol(M)))
}

# Smallest set of graph frequencies holding `energy_target` of training energy
select_freq_keep <- function(X_train, U, energy_target = 1) {
  if (energy_target >= 1) return(NULL)
  Z <- apply_p_matrix(X_train, U)
  e <- colSums(matrix(Z, ncol = ncol(U))^2); e <- e / sum(e)
  o <- order(e, decreasing = TRUE)
  sort(o[seq_len(which(cumsum(e[o]) >= energy_target)[1])])
}

# Main graph: reporting and interpretation tables
A_main <- build_graph(train_returns, GRAPH_THRESHOLD, GRAPH_WEIGHTED)
op_main <- graph_operators(A_main)
COR_GRAPH <- cor(train_returns, use = "pairwise.complete.obs")

graph_edges <- which(upper.tri(A_main) & A_main > 0, arr.ind = TRUE)
graph_edges <- if (nrow(graph_edges) > 0) {
  data.frame(Asset1 = ASSETS[graph_edges[, 1]], Asset2 = ASSETS[graph_edges[, 2]],
             Correlation = COR_GRAPH[graph_edges], Weight = A_main[graph_edges])
} else data.frame(Asset1 = character(), Asset2 = character(),
                  Correlation = numeric(), Weight = numeric())
write.csv(graph_edges, file.path(OUTPUT_DIR, "financial_graph_edges.csv"), row.names = FALSE)

graph_summary <- data.frame(
  n_nodes = N_ASSETS, n_edges = nrow(graph_edges), density = graph_density(A_main),
  n_connected_components = n_components(A_main), threshold = GRAPH_THRESHOLD,
  weighted = GRAPH_WEIGHTED, mean_abs_corr_all_pairs = mean(abs(COR_GRAPH[upper.tri(COR_GRAPH)])))
write.csv(graph_summary, file.path(OUTPUT_DIR, "graph_summary.csv"), row.names = FALSE)

# Interpretation: centrality and where the (training) energy sits in frequency   [R6-9]
centrality <- data.frame(asset = ASSETS, n_neighbours = rowSums(A_main > 0),
                         weighted_degree = rowSums(A_main)) |> arrange(desc(weighted_degree))
write.csv(centrality, file.path(OUTPUT_DIR, "graph_centrality.csv"), row.names = FALSE)

Zf <- apply_p_matrix(X[train_idx, , , drop = FALSE], op_main$U)
fe <- colSums(matrix(Zf, ncol = N_ASSETS)^2)
freq_energy_tbl <- data.frame(frequency = seq_len(N_ASSETS), eigenvalue = op_main$lambda,
                              energy_share = fe / sum(fe), cumulative_share = cumsum(fe / sum(fe)))
write.csv(freq_energy_tbl, file.path(OUTPUT_DIR, "graph_frequency_energy.csv"), row.names = FALSE)

###############################################################################
# 8. ENCODER (identical architecture for all three models)   [R5-1, 2, 3, 22]
###############################################################################
# Objective: MSE reconstruction (UNSUPERVISED; A and Y are never used).
# Encoder  : Conv1D(32,3)-BN-Dropout(.1)-Conv1D(32,3)-BN-LSTM(32)-Dense(32,relu).

build_cnn_lstm <- function(NT, P, latent_dim = LATENT_DIM) {
  input <- layer_input(shape = c(NT, P))
  x <- input |>
    layer_conv_1d(filters = 32, kernel_size = 3, padding = "same", activation = "relu") |>
    layer_batch_normalization() |> layer_dropout(rate = 0.10) |>
    layer_conv_1d(filters = 32, kernel_size = 3, padding = "same", activation = "relu") |>
    layer_batch_normalization() |>
    layer_lstm(units = latent_dim, return_sequences = FALSE) |>
    layer_dense(units = latent_dim, activation = "relu")
  keras_model(inputs = input, outputs = x)
}

train_encoder <- function(X_train, X_valid) {
  NT <- dim(X_train)[2]; P <- dim(X_train)[3]
  encoder <- build_cnn_lstm(NT, P)
  decoder <- encoder$output |>
    layer_dense(units = NT * P, activation = "linear") |>
    layer_reshape(target_shape = c(NT, P))
  ae <- keras_model(inputs = encoder$input, outputs = decoder)
  ae |> compile(optimizer = optimizer_adam(learning_rate = LEARNING_RATE), loss = "mse")
  secs <- system.time(
    ae |> fit(X_train, X_train, validation_data = list(X_valid, X_valid),
              epochs = EPOCHS, batch_size = BATCH_SIZE,
              callbacks = list(callback_early_stopping(monitor = "val_loss", patience = PATIENCE,
                                                       restore_best_weights = TRUE)),
              verbose = 0)
  )[["elapsed"]]
  list(encoder = encoder, seconds = secs,
       n_params = tryCatch(as.numeric(count_params(encoder)), error = function(e) NA_real_))
}

###############################################################################
# 9. NUISANCE MODELS, DR ESTIMATION, HAC / BOOTSTRAP INFERENCE
###############################################################################

fit_propensity <- function(W, A, seed) {
  if (length(unique(A)) < 2) stop("Propensity model requires both treatment groups.")
  ranger(A ~ ., data = data.frame(A = factor(A, levels = c(0, 1)), W), probability = TRUE,
         num.trees = NUM_TREES, min.node.size = MIN_NODE_SIZE, seed = seed)
}
predict_propensity <- function(fit, W) {
  p <- predict(fit, data = data.frame(W))$predictions[, "1"]
  pmin(pmax(as.numeric(p), MIN_PS), MAX_PS)
}
fit_outcome <- function(W, A, Y, seed) {
  if (sum(A == 0) < 30 || sum(A == 1) < 30) stop("Insufficient observations in one arm.")
  dat <- data.frame(Y = as.numeric(Y), W)
  list(fit0 = ranger(Y ~ ., data = dat[A == 0, , drop = FALSE], num.trees = NUM_TREES,
                     min.node.size = MIN_NODE_SIZE, seed = seed + 1),
       fit1 = ranger(Y ~ ., data = dat[A == 1, , drop = FALSE], num.trees = NUM_TREES,
                     min.node.size = MIN_NODE_SIZE, seed = seed + 2))
}
predict_outcome <- function(fit, W) {
  dd <- data.frame(W)
  list(m0 = as.numeric(predict(fit$fit0, data = dd)$predictions),
       m1 = as.numeric(predict(fit$fit1, data = dd)$predictions))
}

dr_score <- function(A, Y, ps, m0, m1) {
  m1 - m0 + A * (Y - m1) / ps - (1 - A) * (Y - m0) / (1 - ps)
}
dr_policy_value <- function(A, Y, ps, m0, m1, pi) {
  mean(pi * m1 + (1 - pi) * m0 + pi * A * (Y - m1) / ps - (1 - pi) * (1 - A) * (Y - m0) / (1 - ps))
}

# Newey-West (Bartlett) standard error of a mean; handles serial dependence
nw_se <- function(x, lag = NULL) {
  n <- length(x); if (is.null(lag)) lag <- floor(4 * (n / 100)^(2 / 9))
  xc <- x - mean(x); s <- sum(xc^2) / n
  for (l in seq_len(lag)) s <- s + 2 * (1 - l / (lag + 1)) * sum(xc[(l + 1):n] * xc[1:(n - l)]) / n
  sqrt(max(s, 0) / n)
}
# Moving-block bootstrap percentile CI for a mean
block_boot_ci <- function(x, B = BOOT_B, block = NULL) {
  n <- length(x); if (is.null(block)) block <- max(5, floor(4 * (n / 100)^(2 / 9)))
  block <- min(block, n - 1); nb <- ceiling(n / block)
  means <- replicate(B, {
    st <- sample.int(n - block + 1, nb, replace = TRUE)
    mean(x[as.vector(sapply(st, function(s) s:(s + block - 1)))[seq_len(n)]])
  })
  as.numeric(quantile(means, c(0.025, 0.975)))
}
# E-value (VanderWeele & Ding) for a standardised mean difference, approx.
# RR ~ exp(0.91 d). E-value for the CI limit nearest the null (1 if CI covers 0).
e_value <- function(est, lo, hi, sdY) {
  ev <- function(dd) { rr <- exp(0.91 * abs(dd)); rr + sqrt(rr * (rr - 1)) }
  list(point = ev(est / sdY),
       ci = if (lo <= 0 && hi >= 0) 1 else ev(min(abs(lo), abs(hi)) / sdY))
}

# Blocked, purged K-fold cross-fitting over the whole analysis sample   [R1-7]
crossfit_blocked <- function(W, A, Y, K, gap = GAP, seed = SEED) {
  n <- nrow(W); b <- floor(seq(0, n, length.out = K + 1))
  ps <- m0 <- m1 <- rep(NA_real_, n)
  for (k in seq_len(K)) {
    te <- (b[k] + 1):b[k + 1]
    excl <- max(1, min(te) - gap):min(n, max(te) + gap)
    tr <- setdiff(seq_len(n), excl)
    ps[te] <- predict_propensity(fit_propensity(W[tr, , drop = FALSE], A[tr], seed + k),
                                 W[te, , drop = FALSE])
    pr <- predict_outcome(fit_outcome(W[tr, , drop = FALSE], A[tr], Y[tr], seed + 50 * k),
                          W[te, , drop = FALSE])
    m0[te] <- pr$m0; m1[te] <- pr$m1
  }
  psi <- dr_score(A, Y, ps, m0, m1); ate <- mean(psi); se <- nw_se(psi)
  data.frame(K = K, ATE = ate, ATE_SE_HAC = se, CI_lo = ate - 1.96 * se, CI_hi = ate + 1.96 * se,
             ps_clipped_share = mean(ps <= MIN_PS + 1e-12 | ps >= MAX_PS - 1e-12))
}

###############################################################################
# 10. STRATEGY BACKTEST WITH COSTS                          [R5-25, R5-26]
###############################################################################
# These are REALISED BACKTEST quantities, not causal policy values.
# A policy pol_t in {0,1} holds QQQ (1) or TLT (0) on day t; 0.5 = equal weight.
# Each switch costs 2 trade legs x COST_BPS_ONE_WAY.

strategy_summary <- function(name, pol, y1, y0) {
  gross <- pol * y1 + (1 - pol) * y0
  sw <- c(0, abs(diff(pol)))
  net <- gross - sw * 2 * COST_BPS_ONE_WAY / 1e4
  wealth <- cumprod(1 + net)
  list(summary = data.frame(
    Strategy = name, Treatment_Rate = mean(pol),
    Gross_Mean_Daily = mean(gross), Net_Mean_Daily = mean(net),
    Ann_Return_Net = mean(net) * TRADING_DAYS, Ann_Vol = sd(net) * sqrt(TRADING_DAYS),
    Sharpe_Gross = mean(gross) / sd(gross) * sqrt(TRADING_DAYS),
    Sharpe_Net = mean(net) / sd(net) * sqrt(TRADING_DAYS),
    Cumulative_Net = tail(wealth, 1) - 1, Max_Drawdown = min(wealth / cummax(wealth) - 1),
    Switches_Per_Year = mean(sw) * TRADING_DAYS),
    net = net)
}

###############################################################################
# 11. TEST-PERIOD METRICS FOR ONE MODEL
###############################################################################

test_metrics <- function(m, cm, enc, Yt, At, Y1t, Y0t, bench, sdY) {
  ps <- cm$ps; psi <- dr_score(At, Yt, ps, cm$m0, cm$m1)
  ate <- mean(psi); se_hac <- nw_se(psi)
  ci_hac <- ate + c(-1.96, 1.96) * se_hac; ci_b <- block_boot_ci(psi)
  cate <- cm$m1 - cm$m0; pol <- as.integer(cate > 0)
  keep <- ps >= TRIM_LO & ps <= TRIM_HI
  ev <- e_value(ate, ci_hac[1], ci_hac[2], sdY)
  ess <- function(w) if (length(w) == 0) NA_real_ else sum(w)^2 / sum(w^2) / length(w)
  data.frame(
    Model = m, N_test = length(Yt),
    ATE = ate, ATE_SE_iid = sd(psi) / sqrt(length(psi)), ATE_SE_HAC = se_hac,
    CI_lo_HAC = ci_hac[1], CI_hi_HAC = ci_hac[2], CI_lo_boot = ci_b[1], CI_hi_boot = ci_b[2],
    ATE_trimmed = if (sum(keep) >= 30) mean(psi[keep]) else NA_real_, N_trimmed_kept = sum(keep),
    Benchmark_ATE = mean(bench), ATE_Bias_vs_benchmark = ate - mean(bench),
    PEHE_vs_benchmark = sqrt(mean((cate - bench)^2)),
    CATE_Correlation = suppressWarnings(cor(cate, bench)),
    Sign_Agreement = mean(sign(cate) == sign(bench)),
    DR_Policy_Value = dr_policy_value(At, Yt, ps, cm$m0, cm$m1, pol),
    Realised_Policy_Return = mean(pol * Y1t + (1 - pol) * Y0t),
    Treatment_Rate = mean(pol),
    ps_clipped_share = mean(ps <= MIN_PS + 1e-12 | ps >= MAX_PS - 1e-12),
    ps_mean_treated = mean(ps[At == 1]), ps_mean_control = mean(ps[At == 0]),
    ESS_ratio_treated = ess(1 / ps[At == 1]), ESS_ratio_control = ess(1 / (1 - ps[At == 0])),
    E_value_point = ev$point, E_value_CI = ev$ci,
    train_seconds = enc$seconds, n_params = enc$n_params)
}

###############################################################################
# 12. FULL PIPELINE FOR ONE GRAPH VARIANT AND ONE SEED
###############################################################################

run_pipeline <- function(v, seed, detail = FALSE) {
  set.seed(seed); try(tensorflow::tf$random$set_seed(seed), silent = TRUE)

  Ag <- build_graph(train_returns, v$threshold, GRAPH_WEIGHTED)
  if (v$graph_type == "permuted") Ag <- permute_graph(Ag)
  if (v$graph_type == "empty") Ag[] <- 0
  gp <- graph_operators(Ag)
  models <- strsplit(v$models, ";")[[1]]

  inputs <- list(); n_freq <- N_ASSETS
  if ("CNN-LSTM" %in% models) inputs[["CNN-LSTM"]] <- X
  if ("GF-CNN-LSTM" %in% models) {
    keep <- select_freq_keep(X[train_idx, , , drop = FALSE], gp$U, v$freq_energy)
    U_use <- if (is.null(keep)) gp$U else gp$U[, keep, drop = FALSE]
    n_freq <- ncol(U_use)
    inputs[["GF-CNN-LSTM"]] <- apply_p_matrix(X, U_use)
  }
  if ("GCN-CNN-LSTM" %in% models) inputs[["GCN-CNN-LSTM"]] <- apply_p_matrix(X, gp$A_norm)

  Yt <- Y[test_idx]; At <- A[test_idx]; Y1t <- Y1[test_idx]; Y0t <- Y0[test_idx]
  bench <- BENCHMARK_CATE[test_idx]; sdY <- sd(Y[fit_idx])
  vcols <- data.frame(variant = v$variant, group = v$group, threshold = v$threshold,
                      graph_type = v$graph_type, freq_energy = v$freq_energy, seed = seed,
                      n_edges = sum(Ag[upper.tri(Ag)] > 0), graph_density = graph_density(Ag),
                      n_components = n_components(Ag), n_freq_kept = n_freq,
                      stringsAsFactors = FALSE)

  met <- list(); cf <- list(); pols <- list(); psis <- list(); cates <- list()
  for (m in names(inputs)) {
    cat("   training", m, "...\n")
    Z <- inputs[[m]]
    enc <- train_encoder(Z[train_idx, , , drop = FALSE], Z[valid_idx, , , drop = FALSE])
    H <- matrix(as.numeric(predict(enc$encoder, Z, verbose = 0)), nrow = N)
    colnames(H) <- paste0("H", seq_len(ncol(H)))
    W <- cbind(B_all, H)
    if (any(!is.finite(W))) stop("Non-finite values in representation for ", m)

    pf <- fit_propensity(W[fit_idx, , drop = FALSE], A[fit_idx], seed)
    ps_t <- predict_propensity(pf, W[test_idx, , drop = FALSE])
    of <- fit_outcome(W[fit_idx, , drop = FALSE], A[fit_idx], Y[fit_idx], seed)
    po <- predict_outcome(of, W[test_idx, , drop = FALSE])
    cm <- list(ps = ps_t, m0 = po$m0, m1 = po$m1)

    met[[m]] <- test_metrics(m, cm, enc, Yt, At, Y1t, Y0t, bench, sdY)
    cates[[m]] <- cm$m1 - cm$m0
    pols[[m]] <- as.integer(cates[[m]] > 0)
    psis[[m]] <- dr_score(At, Yt, ps_t, cm$m0, cm$m1)

    if (nzchar(v$crossfit_k)) {
      for (K in as.integer(strsplit(v$crossfit_k, ";")[[1]])) {
        cf[[length(cf) + 1]] <- cbind(Model = m, crossfit_blocked(W, A, Y, K, seed = seed))
      }
    }
    try(keras3::clear_session(), silent = TRUE); gc()
  }

  # Strategy backtests (model policies; baselines only in the detailed run)
  strat <- list(); daily <- NULL
  add_strat <- function(nm, pol) {
    s <- strategy_summary(nm, pol, Y1t, Y0t); strat[[length(strat) + 1]] <<- s$summary
    if (detail) daily <<- rbind(daily, data.frame(date = analysis_dates[test_idx],
                                                  Strategy = nm, net_return = s$net))
  }
  for (m in names(pols)) add_strat(m, pols[[m]])
  if (detail) {
    add_strat("Always QQQ", rep(1, length(Yt))); add_strat("Always TLT", rep(0, length(Yt)))
    add_strat("Equal weight 50/50", rep(0.5, length(Yt)))
    add_strat("Observational rule (A)", At)
    add_strat("Hindsight oracle (benchmark only)", as.integer(bench > 0))
  }

  regimes <- drivers <- cate_df <- NULL
  if (detail) {
    vol_thr <- median(VOL_QQQ[train_idx])
    reg <- ifelse(VOL_QQQ[test_idx] > vol_thr, "High volatility", "Low volatility")
    half <- ifelse(seq_along(test_idx) <= length(test_idx) / 2, "Test first half", "Test second half")
    regimes <- do.call(rbind, lapply(names(psis), function(m) {
      do.call(rbind, lapply(c(unique(reg), unique(half)), function(g) {
        idx <- if (g %in% reg) which(reg == g) else which(half == g)
        if (length(idx) < 20) return(NULL)
        data.frame(Model = m, Subset = g, n = length(idx), ATE = mean(psis[[m]][idx]),
                   ATE_SE_HAC = nw_se(psis[[m]][idx]),
                   Sign_Agreement = mean(sign(cates[[m]][idx]) == sign(bench[idx])),
                   Realised_Policy_Return = mean(pols[[m]][idx] * Y1t[idx] + (1 - pols[[m]][idx]) * Y0t[idx]))
      }))
    }))
    drivers <- do.call(rbind, lapply(names(cates), function(m) {
      data.frame(Model = m,
                 cor_with_momentum_gap = cor(cates[[m]], MOMENTUM_GAP[test_idx]),
                 cor_with_QQQ_window_vol = cor(cates[[m]], VOL_QQQ[test_idx]),
                 cor_with_TLT_window_vol = cor(cates[[m]], VOL_TLT[test_idx]))
    }))
    cate_df <- data.frame(date = analysis_dates[test_idx], A = At, observed_return = Yt, Y0 = Y0t,
                          Y1 = Y1t, Benchmark_CATE = bench,
                          setNames(as.data.frame(cates), paste0(gsub("-", "_", names(cates)), "_CATE")))
  }

  add_v <- function(df) if (is.null(df) || nrow(df) == 0) NULL else cbind(vcols, df)
  list(metrics = add_v(do.call(rbind, met)), crossfit = add_v(do.call(rbind, cf)),
       strategy = add_v(do.call(rbind, strat)), regimes = add_v(regimes),
       drivers = add_v(drivers), cate = cate_df, daily = daily)
}

###############################################################################
# 13. VARIANT TABLE (main + sensitivity)                   [R1-3, R5-20, R1-5]
###############################################################################

mk <- function(variant, group, threshold = GRAPH_THRESHOLD, graph_type = "corr",
               freq_energy = 1, models = paste(ALL_MODELS, collapse = ";"),
               n_seeds = SENS_N_SEEDS, crossfit_k = "") {
  data.frame(variant = variant, group = group, threshold = threshold, graph_type = graph_type,
             freq_energy = freq_energy, models = models, n_seeds = n_seeds,
             crossfit_k = crossfit_k, stringsAsFactors = FALSE)
}
GRAPH_MODELS <- "GF-CNN-LSTM;GCN-CNN-LSTM"
vl <- list(mk("main", "main", n_seeds = N_SEEDS, crossfit_k = paste(K_GRID, collapse = ";")))
if (RUN_SENSITIVITY) {
  for (th in THRESHOLD_GRID) vl[[length(vl) + 1]] <-
    mk(sprintf("threshold %.2f", th), "threshold", threshold = th, models = GRAPH_MODELS)
  vl[[length(vl) + 1]] <- mk("permuted graph (placebo)", "placebo", graph_type = "permuted",
                             models = GRAPH_MODELS)
  vl[[length(vl) + 1]] <- mk("empty graph", "placebo", graph_type = "empty", models = GRAPH_MODELS)
  for (fe_t in FREQ_GRID) vl[[length(vl) + 1]] <-
    mk(sprintf("GF energy >= %.2f", fe_t), "freq_trunc", freq_energy = fe_t, models = "GF-CNN-LSTM")
}
variants <- do.call(rbind, vl)
write.csv(variants, file.path(OUTPUT_DIR, "variant_design_table.csv"), row.names = FALSE)

###############################################################################
# 14. RUN
###############################################################################

banner("RUNNING MAIN SPECIFICATION AND SENSITIVITY ANALYSES")
runs <- list()
for (vi in seq_len(nrow(variants))) {
  v <- variants[vi, , drop = FALSE]
  for (s in seq_len(v$n_seeds)) {
    cat(sprintf("\n[%d/%d] %s | seed %d/%d\n", vi, nrow(variants), v$variant, s, v$n_seeds))
    res <- tryCatch(run_pipeline(v, SEED + 101 * (s - 1), detail = (v$group == "main" && s == 1)),
                    error = function(e) { message("FAILED: ", v$variant, " seed ", s, " | ",
                                                  conditionMessage(e)); NULL })
    if (!is.null(res)) runs[[length(runs) + 1]] <- res
  }
}
if (length(runs) == 0) stop("All runs failed.")
collect <- function(nm) bind_rows(lapply(runs, function(r) r[[nm]]))

metrics_all  <- collect("metrics");  crossfit_all <- collect("crossfit")
strategy_all <- collect("strategy"); regimes_all  <- collect("regimes")
drivers_all  <- collect("drivers");  daily_all    <- collect("daily")
cate_results <- collect("cate")

write.csv(metrics_all,  file.path(OUTPUT_DIR, "metrics_all_runs.csv"), row.names = FALSE)
write.csv(crossfit_all, file.path(OUTPUT_DIR, "crossfit_blocked_K_sensitivity.csv"), row.names = FALSE)
write.csv(strategy_all, file.path(OUTPUT_DIR, "strategy_all_runs.csv"), row.names = FALSE)
write.csv(regimes_all,  file.path(OUTPUT_DIR, "regime_analysis.csv"), row.names = FALSE)
write.csv(drivers_all,  file.path(OUTPUT_DIR, "cate_drivers.csv"), row.names = FALSE)
write.csv(cate_results, file.path(OUTPUT_DIR, "CATE_comparison.csv"), row.names = FALSE)

###############################################################################
# 15. SUMMARIES ACROSS SEEDS                                  [R5-9, R5-10]
###############################################################################

summ_cols <- c("ATE", "ATE_SE_HAC", "CI_lo_HAC", "CI_hi_HAC", "ATE_trimmed", "ATE_Bias_vs_benchmark",
               "PEHE_vs_benchmark", "CATE_Correlation", "Sign_Agreement", "DR_Policy_Value",
               "Realised_Policy_Return", "Treatment_Rate", "ps_clipped_share",
               "ESS_ratio_treated", "ESS_ratio_control", "E_value_point", "E_value_CI",
               "train_seconds", "n_params")

variant_summary <- metrics_all |>
  group_by(variant, group, threshold, graph_type, freq_energy, n_edges, n_components, n_freq_kept, Model) |>
  summarise(n_seeds = n(), across(all_of(summ_cols),
                                  list(mean = ~mean(.x, na.rm = TRUE), sd = ~sd(.x, na.rm = TRUE)),
                                  .names = "{.col}__{.fn}"), .groups = "drop")
write.csv(variant_summary, file.path(OUTPUT_DIR, "variant_summary_mean_sd.csv"), row.names = FALSE)

main_results <- metrics_all |> filter(variant == "main") |>
  group_by(Model) |>
  summarise(n_seeds = n(), across(all_of(summ_cols),
                                  list(mean = ~mean(.x, na.rm = TRUE), sd = ~sd(.x, na.rm = TRUE)),
                                  .names = "{.col}__{.fn}"), .groups = "drop") |>
  arrange(match(Model, ALL_MODELS))
write.csv(main_results, file.path(OUTPUT_DIR, "three_model_causal_results.csv"), row.names = FALSE)

strategy_summary_tbl <- strategy_all |>
  group_by(variant, group, threshold, graph_type, freq_energy, Strategy) |>
  summarise(across(where(is.numeric) & !seed, ~mean(.x, na.rm = TRUE)), .groups = "drop")
write.csv(strategy_summary_tbl, file.path(OUTPUT_DIR, "strategy_backtest_summary.csv"), row.names = FALSE)

# Compute / memory                                                      [R1-4]
cost_tbl <- metrics_all |> filter(variant == "main") |> group_by(Model) |>
  summarise(train_seconds_mean = mean(train_seconds), train_seconds_sd = sd(train_seconds),
            n_params = mean(n_params), .groups = "drop")
write.csv(cost_tbl, file.path(OUTPUT_DIR, "computational_cost.csv"), row.names = FALSE)

###############################################################################
# 16. PLOTS
###############################################################################

theme_pub <- theme_bw(base_size = 12) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold", hjust = 0.5),
        panel.grid.minor = element_blank())

# Estimated CATE trajectories (first seed, main specification)
if (nrow(cate_results) > 0) {
  cp <- cate_results |>
    select(date, Benchmark_CATE, ends_with("_CATE")) |> distinct() |>
    pivot_longer(-date, names_to = "Series", values_to = "CATE")
  p1 <- ggplot(cp, aes(date, CATE, linetype = Series)) + geom_line(linewidth = 0.5) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    labs(title = "Estimated CATE vs realised QQQ-TLT return difference (test period)",
         x = "Date", y = "Effect") + theme_pub
  ggsave(file.path(OUTPUT_DIR, "CATE_comparison.png"), p1, width = 12, height = 6.5, dpi = 300)
}

# Net cumulative wealth with transaction costs
if (!is.null(daily_all) && nrow(daily_all) > 0) {
  w <- daily_all |> group_by(Strategy) |> arrange(date, .by_group = TRUE) |>
    mutate(wealth = cumprod(1 + net_return)) |> ungroup()
  p2 <- ggplot(w, aes(date, wealth, colour = Strategy)) + geom_line() +
    labs(title = sprintf("Cumulative net wealth (costs: %d bp per leg)", COST_BPS_ONE_WAY),
         x = "Date", y = "Wealth (start = 1)") + theme_pub
  ggsave(file.path(OUTPUT_DIR, "strategy_cumulative_wealth.png"), p2, width = 12, height = 6.5, dpi = 300)
}

# Threshold sensitivity of the ATE
th <- variant_summary |> filter(group == "threshold" | variant == "main")
if (RUN_SENSITIVITY && nrow(th) > 0) {
  th_plot <- variant_summary |> filter(group == "threshold") |>
    mutate(lo = ATE__mean - 1.96 * ATE_SE_HAC__mean, hi = ATE__mean + 1.96 * ATE_SE_HAC__mean)
  p3 <- ggplot(th_plot, aes(threshold, ATE__mean, colour = Model, shape = Model)) +
    geom_pointrange(aes(ymin = lo, ymax = hi), position = position_dodge(0.01)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    labs(title = "DR ATE vs graph threshold (HAC 95% CI)", x = "|correlation| threshold",
         y = "ATE (daily return units)") + theme_pub
  ggsave(file.path(OUTPUT_DIR, "threshold_sensitivity_ATE.png"), p3, width = 9, height = 6, dpi = 300)
}

###############################################################################
# 17. SPECIFICATION AND REPRODUCIBILITY FILES            [R5-13..16, 21, 23, 24]
###############################################################################

writeLines(c(
  "OBSERVATION UNIT   : one rolling window of LOOKBACK = 30 trading days (overlapping, step 1).",
  "DECISION / OUTCOME : decision at close of the last window day; outcome = next-day return.",
  "TREATMENT          : A = 1 if sum_{window} r_QQQ > sum_{window} r_TLT, else 0 (pre-treatment only).",
  "POTENTIAL OUTCOMES : Y(1) = next-day QQQ return, Y(0) = next-day TLT return; observed Y = A Y(1) + (1-A) Y(0).",
  "                     Y(1) - Y(0) is a REALISED cross-asset difference used as a benchmark, not an",
  "                     identified causal effect.",
  "COVARIATES         : B = window mean and window SD of each standardised series (2 x p), standardised",
  "                     with training statistics; W = [B, H], H = 32-d learned representation.",
  "REPRESENTATION     : unsupervised MSE autoencoder; Conv1D(32,3)-BN-Dropout(.1)-Conv1D(32,3)-BN-LSTM(32)-",
  "                     Dense(32); Adam lr 0.001, batch 32, <=40 epochs, early stopping patience 7.",
  "                     Same architecture and budget for all three models.",
  "NUISANCES          : ranger probability forest (propensity, clipped to [0.05, 0.95]); ranger regression",
  "                     forests by arm (outcomes); trained on train+validation windows.",
  "SPLIT              : chronological, with an embargo of 30 windows between splits (overlapping windows).",
  "INFERENCE          : DR (AIPW) scores; Newey-West HAC SE and moving-block-bootstrap CI;",
  "                     blocked purged cross-fitting for K in {2,5,10}.",
  "GRAPH              : nodes = series; edge iff |corr_train| >= threshold; weight = |corr|; diag = 0.",
  "BACKTEST           : policy holds QQQ if CATE_hat > 0 else TLT; cost = 2 x one-way bps per switch;",
  "                     reported as realised backtest, NOT causal value."
), file.path(OUTPUT_DIR, "design_specification.txt"))

write.csv(data.frame(
  parameter = c("SEED", "LOOKBACK", "GAP", "TRAIN_PROP", "VALID_PROP", "NUM_TREES", "MIN_NODE_SIZE",
                "MIN_PS", "MAX_PS", "TRIM_LO", "TRIM_HI", "EPOCHS", "BATCH_SIZE", "LEARNING_RATE",
                "LATENT_DIM", "PATIENCE", "GRAPH_THRESHOLD", "GRAPH_WEIGHTED", "MAX_ASSETS",
                "N_SEEDS", "SENS_N_SEEDS", "K_GRID", "BOOT_B", "COST_BPS_ONE_WAY", "n_raw_rows",
                "n_rows_dropped_missing", "prices_converted", "percent_converted"),
  value = c(SEED, LOOKBACK, GAP, TRAIN_PROP, VALID_PROP, NUM_TREES, MIN_NODE_SIZE, MIN_PS, MAX_PS,
            TRIM_LO, TRIM_HI, EPOCHS, BATCH_SIZE, LEARNING_RATE, LATENT_DIM, PATIENCE,
            GRAPH_THRESHOLD, GRAPH_WEIGHTED, MAX_ASSETS, N_SEEDS, SENS_N_SEEDS,
            paste(K_GRID, collapse = ","), BOOT_B, COST_BPS_ONE_WAY, n_raw_rows, n_dropped,
            is_price, is_pct)),
  file.path(OUTPUT_DIR, "run_configuration.csv"), row.names = FALSE)

saveRDS(list(A_main = A_main, op_main = op_main, assets = ASSETS, variants = variants,
             metrics_all = metrics_all, strategy_all = strategy_all),
        file.path(OUTPUT_DIR, "three_model_causal_objects.rds"))
writeLines(capture.output(sessionInfo()), file.path(OUTPUT_DIR, "sessionInfo.txt"))

###############################################################################
# 18. PRINT FINAL RESULTS
###############################################################################

banner("FINAL THREE-MODEL CAUSAL INVESTMENT ANALYSIS (REVISED)")
cat("Data object:", DATA_OBJECT, "| windows:", N, "| nodes:", N_ASSETS,
    "| edges:", nrow(graph_edges), "| components:", graph_summary$n_connected_components, "\n")
cat("Treatment: A = 1 if recent cumulative", TREATMENT_ASSET, "return >", CONTROL_ASSET, "\n")
cat("Benchmark ATE (realised QQQ - TLT, full sample):", round(BENCHMARK_ATE, 6), "\n\n")

key <- main_results |> select(Model, n_seeds, starts_with(c("ATE__", "ATE_SE_HAC__", "Sign_Agreement__",
                                                           "DR_Policy_Value__", "ps_clipped_share__",
                                                           "E_value_CI__")))
print(as.data.frame(key), row.names = FALSE)

if (any(main_results$ps_clipped_share__mean > 0.5)) {
  cat("\nWARNING: more than half of the propensity scores sit at the clipping bounds.\n",
      "Positivity is violated (treatment is a deterministic function of the covariates).\n",
      "Interpret the DR estimates cautiously and report the trimmed estimate and overlap table.\n")
}

banner("STRATEGY BACKTEST (main specification, net of costs)")
print(as.data.frame(strategy_summary_tbl |> filter(variant == "main") |>
                      select(Strategy, Treatment_Rate, Ann_Return_Net, Sharpe_Net, Max_Drawdown,
                             Switches_Per_Year)), row.names = FALSE)
cat("\nOutputs written to:", normalizePath(OUTPUT_DIR), "\n")

###############################################################################
# END
###############################################################################
