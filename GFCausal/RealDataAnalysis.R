
###############################################################################
# GRAPH-FREQUENCY VS GRAPH-CONVOLUTION REPRESENTATION LEARNING
# FOR FINANCIAL DECISION-MAKING: REAL-DATA APPLICATION
#
# Models:
#   1. CNN-LSTM
#   2. GF-CNN-LSTM
#   3. GCN-CNN-LSTM
#
# Data:
#   financial_data.rdata
#
# Source:
#   https://github.com/kjonomi/Rcode/tree/main/Causal_Investment
#
# METHODOLOGICAL REVISION
# ---------------------------------------------------------------------------
# 1. Treatment is deterministic:
#       A = I(sum(window QQQ returns) > sum(window TLT returns)).
#
# 2. The observed outcome is the next-day return of the selected asset:
#       Y = A * QQQ_next + (1-A) * TLT_next.
#
# 3. QQQ_next - TLT_next is a realised cross-asset return difference.
#    It is NOT an identified individual-level causal treatment effect.
#
# 4. Since A is deterministic in observed historical returns, positivity
#    is not guaranteed and may fail by construction.
#
# 5. DR/AIPW estimates are therefore reported as exploratory adjusted
#    contrasts, not identified causal ATEs.
#
# 6. PEHE-like RMSE, correlations, and sign agreement are descriptive
#    predictive comparisons with the realised cross-asset difference.
#
# 7. E-values have been removed because they are not appropriate for
#    this continuous cross-asset contrast and identification setting.
#
# 8. Propensity scores are reported both before and after numerical clipping.
#    Clipping is used only for numerical stabilization; it does not solve
#    a positivity violation.
#
# 9. Cross-fitting uses expanding-window, forward-only training folds.
#    It is a training-period nuisance-model diagnostic, not a causal
#    test-period validation procedure.
#
# 10. Strategy results are realised historical backtests, not causal
#     policy values.
###############################################################################

rm(list = ls())
gc()

###############################################################################
# 0. PACKAGES
###############################################################################

required_packages <- c(
  "keras3",
  "tensorflow",
  "ranger",
  "dplyr",
  "tidyr",
  "ggplot2"
)

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}

library(keras3)
library(tensorflow)
library(ranger)
library(dplyr)
library(tidyr)
library(ggplot2)

banner <- function(x) {
  cat(
    "\n",
    strrep("=", 72),
    "\n",
    x,
    "\n",
    strrep("=", 72),
    "\n",
    sep = ""
  )
}

###############################################################################
# 1. SETTINGS
###############################################################################

SEED <- 20260830

set.seed(SEED)
try(tensorflow::tf$random$set_seed(SEED), silent = TRUE)

# Functional window
LOOKBACK <- 30

# Embargo between chronological splits
GAP <- LOOKBACK

# Chronological split proportions
TRAIN_PROP <- 0.60
VALID_PROP <- 0.20

# Random forest nuisance models
NUM_TREES <- 500
MIN_NODE_SIZE <- 10

# Numerical propensity-score stabilization
MIN_PS <- 0.05
MAX_PS <- 0.95

# Descriptive overlap-restricted analysis
TRIM_LO <- 0.10
TRIM_HI <- 0.90

# Neural network
EPOCHS <- 40
BATCH_SIZE <- 32
LEARNING_RATE <- 0.001
LATENT_DIM <- 32
PATIENCE <- 7

# Graph
GRAPH_THRESHOLD <- 0.20
GRAPH_WEIGHTED <- TRUE
MAX_ASSETS <- 20

# Repeated neural-network seeds
N_SEEDS <- 5
SENS_N_SEEDS <- 1

# Sensitivity analysis
THRESHOLD_GRID <- c(0.10, 0.15, 0.20, 0.30, 0.40)
FREQ_GRID <- c(0.95, 0.80)

# Forward-only training-period cross-fitting diagnostics
K_GRID <- c(2, 5, 10)

RUN_SENSITIVITY <- TRUE

# Inference
BOOT_B <- 1000

# Backtest assumptions
COST_BPS_ONE_WAY <- 5
TRADING_DAYS <- 2000

# IMPORTANT:
# Set these according to the actual input data.
#
# PRICE_MODE:
#   "returns" = input already contains returns
#   "prices"  = input contains positive price levels
#
# RETURN_UNIT:
#   "decimal" = returns are represented as decimals
#   "percent" = returns are represented in percentage points
#
# Do not use automatic detection based only on positive values.

PRICE_MODE <- "returns"
RETURN_UNIT <- "decimal"

if (!PRICE_MODE %in% c("returns", "prices")) {
  stop("PRICE_MODE must be either 'returns' or 'prices'.")
}

if (!RETURN_UNIT %in% c("decimal", "percent")) {
  stop("RETURN_UNIT must be either 'decimal' or 'percent'.")
}

ALL_MODELS <- c(
  "CNN-LSTM",
  "GF-CNN-LSTM",
  "GCN-CNN-LSTM"
)

OUTPUT_DIR <- "financial_graph_adjusted_analysis"

dir.create(
  OUTPUT_DIR,
  recursive = TRUE,
  showWarnings = FALSE
)

###############################################################################
# 2. DOWNLOAD AND LOAD DATA
###############################################################################

DATA_URL <- paste0(
  "https://github.com/kjonomi/Rcode/raw/refs/heads/main/",
  "Causal_Investment/financial_data.rdata"
)

DATA_FILE <- "financial_data.rdata"

if (!file.exists(DATA_FILE)) {
  download.file(
    DATA_URL,
    destfile = DATA_FILE,
    mode = "wb"
  )
}

banner("LOADING FINANCIAL DATA")

loaded_objects <- load(DATA_FILE)

for (obj in loaded_objects) {

  cat(
    "OBJECT:", obj,
    "| CLASS:", paste(class(get(obj)), collapse = "/"),
    "| DIM:", paste(dim(get(obj)), collapse = " x "),
    "\n"
  )

}

candidate_objects <- loaded_objects[
  vapply(
    loaded_objects,
    function(x) {
      obj <- get(x)
      is.data.frame(obj) || is.matrix(obj)
    },
    logical(1)
  )
]

if (length(candidate_objects) == 0) {
  stop("No data.frame or matrix found in financial_data.rdata.")
}

object_sizes <- vapply(
  candidate_objects,
  function(x) prod(dim(get(x))),
  numeric(1)
)

DATA_OBJECT <- candidate_objects[which.max(object_sizes)]

finance <- as.data.frame(get(DATA_OBJECT))

cat("\nSelected data object:", DATA_OBJECT, "\n")

###############################################################################
# 3. DATES, VARIABLES, AND ASSET SELECTION
###############################################################################

date_candidates <- c(
  "date",
  "Date",
  "DATE",
  "time",
  "Time",
  "timestamp",
  "Timestamp"
)

date_match <- intersect(date_candidates, names(finance))

date_var <- if (length(date_match) > 0) {
  date_match[1]
} else {
  NA_character_
}

d <- NULL

if (!is.na(date_var)) {

  d <- tryCatch(
    as.Date(finance[[date_var]]),
    error = function(e) NULL
  )

}

if (is.null(d) || anyNA(d)) {

  d <- tryCatch(
    suppressWarnings(as.Date(rownames(finance))),
    error = function(e) NULL
  )

}

if (is.null(d) || anyNA(d) || length(d) != nrow(finance)) {
  finance$date <- seq_len(nrow(finance))
} else {
  finance$date <- d
}

if (inherits(finance$date, "Date")) {
  finance <- finance[order(finance$date), ]
}

numeric_candidates <- setdiff(
  names(finance)[vapply(finance, is.numeric, logical(1))],
  c("date", date_var)
)

valid_numeric <- vapply(
  numeric_candidates,
  function(x) {
    z <- finance[[x]]
    z <- z[is.finite(z)]

    if (length(z) < 2) {
      return(FALSE)
    }

    is.finite(sd(z)) && sd(z) > 0
  },
  logical(1)
)

numeric_vars <- numeric_candidates[valid_numeric]

if (!all(c("QQQ", "TLT") %in% numeric_vars)) {
  stop(
    paste(
      "The data must contain numeric QQQ and TLT series.",
      "The requested treatment definition requires both assets."
    )
  )
}

TREATMENT_ASSET <- "QQQ"
CONTROL_ASSET <- "TLT"

must_keep <- c(
  TREATMENT_ASSET,
  CONTROL_ASSET
)

ASSETS <- c(
  must_keep,
  head(
    setdiff(numeric_vars, must_keep),
    MAX_ASSETS - length(must_keep)
  )
)

N_ASSETS <- length(ASSETS)

if (N_ASSETS < 3) {
  stop("At least three numeric financial series are required.")
}

cat("\nGraph nodes:\n")
print(ASSETS)

###############################################################################
# 3.1 DATA DESCRIPTION
###############################################################################

data_description <- do.call(
  rbind,
  lapply(ASSETS, function(a) {

    x <- finance[[a]]
    x_valid <- x[is.finite(x)]

    data.frame(
      series = a,
      n_obs = length(x_valid),
      n_missing = sum(!is.finite(x)),
      mean = if (length(x_valid) > 0) mean(x_valid) else NA_real_,
      sd = if (length(x_valid) > 1) sd(x_valid) else NA_real_,
      min = if (length(x_valid) > 0) min(x_valid) else NA_real_,
      max = if (length(x_valid) > 0) max(x_valid) else NA_real_
    )

  })
)

write.csv(
  data_description,
  file.path(OUTPUT_DIR, "data_description.csv"),
  row.names = FALSE
)

###############################################################################
# 3.2 MISSING-VALUE HANDLING
###############################################################################

n_raw_rows <- nrow(finance)

keep_rows <- complete.cases(
  finance[, ASSETS, drop = FALSE]
)

finance <- finance[
  keep_rows,
  c("date", ASSETS),
  drop = FALSE
]

n_dropped <- n_raw_rows - nrow(finance)

cat(
  "\nRows dropped due to missing asset values:",
  n_dropped,
  "of",
  n_raw_rows,
  "\n"
)

###############################################################################
# 3.3 PRICE / RETURN CONVERSION
###############################################################################

vals <- as.matrix(finance[, ASSETS, drop = FALSE])
dates <- finance$date

is_price <- PRICE_MODE == "prices"
is_pct <- RETURN_UNIT == "percent"

if (is_price) {

  if (any(vals <= 0)) {
    stop("Price-level data must be strictly positive for log returns.")
  }

  message("Converting price levels to log returns.")

  vals <- apply(
    log(vals),
    2,
    diff
  )

  dates <- dates[-1]

}

if (is_pct) {

  message("Converting percentage returns to decimal returns.")

  vals <- vals / 100

}

returns <- as.matrix(vals)

N_TOTAL <- nrow(returns)

if (any(!is.finite(returns))) {
  stop("Non-finite values remain after data preparation.")
}

if (N_TOTAL <= LOOKBACK + 100) {
  stop("Insufficient observations for the requested rolling-window design.")
}

cat(
  "\nNumber of return observations:",
  N_TOTAL,
  "\n"
)

cat(
  "Sample period:",
  format(min(dates)),
  "to",
  format(max(dates)),
  "\n"
)

###############################################################################
# 4. FUNCTIONAL WINDOWS, TREATMENT, AND OBSERVED OUTCOME
###############################################################################

# Observation i:
#   LOOKBACK consecutive daily return observations.
#
# Decision date:
#   Close of the last day in the functional window.
#
# Outcome date:
#   Next trading day.
#
# Treatment:
#   A_i = 1 if cumulative QQQ return exceeds cumulative TLT return.
#
# Observed outcome:
#   Y_i = next-day return of the asset selected by A_i.
#
# Reference contrast:
#   Y1_i - Y0_i = realised next-day QQQ-TLT return difference.
#
# The reference contrast is not an identified individual causal effect.

make_functional_windows <- function(R, lookback) {

  n_w <- nrow(R) - lookback

  if (n_w <= 0) {
    stop("LOOKBACK is too large.")
  }

  X <- array(
    0,
    dim = c(n_w, lookback, ncol(R))
  )

  for (i in seq_len(n_w)) {

    X[i, , ] <- R[
      i:(i + lookback - 1),
      ,
      drop = FALSE
    ]

  }

  X

}

X_raw <- make_functional_windows(
  returns,
  LOOKBACK
)

N <- dim(X_raw)[1]

analysis_dates <- dates[
  (LOOKBACK + 1):N_TOTAL
]

qqq_i <- match(
  TREATMENT_ASSET,
  ASSETS
)

tlt_i <- match(
  CONTROL_ASSET,
  ASSETS
)

Y1 <- returns[
  (LOOKBACK + 1):N_TOTAL,
  qqq_i
]

Y0 <- returns[
  (LOOKBACK + 1):N_TOTAL,
  tlt_i
]

recent_treat <- apply(
  X_raw[, , qqq_i, drop = FALSE],
  1,
  sum
)

recent_control <- apply(
  X_raw[, , tlt_i, drop = FALSE],
  1,
  sum
)

MOMENTUM_GAP <- recent_treat - recent_control

A <- as.integer(
  MOMENTUM_GAP > 0
)

Y <- ifelse(
  A == 1,
  Y1,
  Y0
)

REALIZED_CROSS_ASSET_DIFFERENCE <- Y1 - Y0

MEAN_REALIZED_CROSS_ASSET_DIFFERENCE <- mean(
  REALIZED_CROSS_ASSET_DIFFERENCE
)

VOL_QQQ <- apply(
  X_raw[, , qqq_i, drop = FALSE],
  1,
  sd
)

VOL_TLT <- apply(
  X_raw[, , tlt_i, drop = FALSE],
  1,
  sd
)

cat("\nNumber of rolling windows:", N, "\n")

cat(
  "Treated observations:",
  sum(A == 1),
  "\n"
)

cat(
  "Control observations:",
  sum(A == 0),
  "\n"
)

if (sum(A == 1) < 30 || sum(A == 0) < 30) {
  stop("One treatment group has fewer than 30 observations.")
}

###############################################################################
# 5. CHRONOLOGICAL SPLIT WITH EMBARGO
###############################################################################

# The windows overlap because the rolling-window step is one day.
# An embargo of LOOKBACK windows is used between the chronological splits.

usable <- N - 2 * GAP

n_train <- floor(
  TRAIN_PROP * usable
)

n_valid <- floor(
  VALID_PROP * usable
)

train_idx <- seq_len(n_train)

valid_start <- n_train + GAP + 1

valid_idx <- valid_start:(valid_start + n_valid - 1)

test_start <- max(valid_idx) + GAP + 1

test_idx <- test_start:N

fit_idx <- c(
  train_idx,
  valid_idx
)

if (length(test_idx) < 100) {
  stop("Test period is too short.")
}

if (length(unique(A[train_idx])) < 2) {
  stop("Training period does not contain both treatment groups.")
}

if (length(unique(A[fit_idx])) < 2) {
  stop("Training plus validation period does not contain both groups.")
}

split_info <- data.frame(
  split = c(
    "Train",
    "Validation",
    "Test"
  ),
  n_windows = c(
    length(train_idx),
    length(valid_idx),
    length(test_idx)
  ),
  first_outcome_date = c(
    as.character(analysis_dates[min(train_idx)]),
    as.character(analysis_dates[min(valid_idx)]),
    as.character(analysis_dates[min(test_idx)])
  ),
  last_outcome_date = c(
    as.character(analysis_dates[max(train_idx)]),
    as.character(analysis_dates[max(valid_idx)]),
    as.character(analysis_dates[max(test_idx)])
  ),
  n_treated = c(
    sum(A[train_idx]),
    sum(A[valid_idx]),
    sum(A[test_idx])
  )
)

write.csv(
  split_info,
  file.path(OUTPUT_DIR, "sample_split_summary.csv"),
  row.names = FALSE
)

print(split_info, row.names = FALSE)

###############################################################################
# 6. TRAINING-ONLY STANDARDISATION AND COVARIATES
###############################################################################

# Only the raw return observations covered by the training windows
# are used to estimate the standardisation parameters.

train_rows <- seq_len(
  max(train_idx) + LOOKBACK
)

mu_train <- colMeans(
  returns[train_rows, , drop = FALSE]
)

sd_train <- apply(
  returns[train_rows, , drop = FALSE],
  2,
  sd
)

sd_train[
  !is.finite(sd_train) | sd_train == 0
] <- 1

returns_scaled <- sweep(
  sweep(
    returns,
    2,
    mu_train,
    "-"
  ),
  2,
  sd_train,
  "/"
)

X <- make_functional_windows(
  returns_scaled,
  LOOKBACK
)

train_returns <- returns_scaled[
  train_rows,
  ,
  drop = FALSE
]

# B contains the mean and standard deviation of each asset
# within each functional window.

B_raw <- cbind(
  apply(X, c(1, 3), mean),
  apply(X, c(1, 3), sd)
)

B_raw[!is.finite(B_raw)] <- 0

B_mu <- colMeans(
  B_raw[train_idx, , drop = FALSE]
)

B_sd <- apply(
  B_raw[train_idx, , drop = FALSE],
  2,
  sd
)

B_sd[
  !is.finite(B_sd) | B_sd == 0
] <- 1

B_all <- sweep(
  sweep(
    B_raw,
    2,
    B_mu,
    "-"
  ),
  2,
  B_sd,
  "/"
)

colnames(B_all) <- c(
  paste0("Bmean_", ASSETS),
  paste0("Bsd_", ASSETS)
)

###############################################################################
# 7. GRAPH CONSTRUCTION
###############################################################################

# Nodes:
#   Financial return series.
#
# Edges:
#   An edge exists if absolute training-period correlation is at least
#   the selected threshold.
#
# Edge weights:
#   Absolute correlations, or binary weights.
#
# Graph construction uses training-period data only.

build_graph <- function(
    R_train,
    threshold,
    weighted = TRUE
) {

  C <- cor(
    R_train,
    use = "pairwise.complete.obs"
  )

  C[!is.finite(C)] <- 0

  Ag <- abs(C)

  Ag[Ag < threshold] <- 0

  diag(Ag) <- 0

  if (!weighted) {
    Ag <- (Ag > 0) * 1
  }

  dimnames(Ag) <- list(
    ASSETS,
    ASSETS
  )

  Ag

}

# Placebo graph:
#   Graph labels are permuted while feature order is unchanged.
#   This is a graph-feature mismatch placebo.

permute_graph <- function(Ag) {

  pm <- sample(
    seq_len(nrow(Ag))
  )

  Ag[pm, pm]

}

graph_operators <- function(Ag) {

  p <- nrow(Ag)

  L <- diag(
    rowSums(Ag),
    nrow = p
  ) - Ag

  eg <- eigen(
    (L + t(L)) / 2,
    symmetric = TRUE
  )

  o <- order(eg$values)

  At <- Ag + diag(p)

  dg <- rowSums(At)

  Dm <- diag(
    1 / sqrt(pmax(dg, 1e-8)),
    nrow = p
  )

  A_norm <- Dm %*% At %*% Dm

  list(
    U = eg$vectors[, o, drop = FALSE],
    lambda = eg$values[o],
    A_norm = (A_norm + t(A_norm)) / 2
  )

}

n_components <- function(Ag) {

  sum(
    graph_operators(Ag)$lambda < 1e-8
  )

}

graph_density <- function(Ag) {

  p <- nrow(Ag)

  if (p < 2) {
    return(NA_real_)
  }

  sum(
    Ag[upper.tri(Ag)] > 0
  ) / (p * (p - 1) / 2)

}

apply_p_matrix <- function(X, M) {

  dd <- dim(X)

  X_mat <- matrix(
    X,
    nrow = dd[1] * dd[2],
    ncol = dd[3]
  )

  transformed <- X_mat %*% M

  array(
    transformed,
    dim = c(
      dd[1],
      dd[2],
      ncol(M)
    )
  )

}

select_freq_keep <- function(
    X_train,
    U,
    energy_target = 1
) {

  if (energy_target >= 1) {
    return(NULL)
  }

  Z <- apply_p_matrix(
    X_train,
    U
  )

  e <- colSums(
    matrix(
      Z,
      ncol = ncol(U)
    )^2
  )

  if (!is.finite(sum(e)) || sum(e) <= 0) {
    return(seq_len(ncol(U)))
  }

  e <- e / sum(e)

  o <- order(
    e,
    decreasing = TRUE
  )

  idx <- which(
    cumsum(e[o]) >= energy_target
  )[1]

  sort(
    o[seq_len(idx)]
  )

}

###############################################################################
# 7.1 MAIN GRAPH AND GRAPH REPORTING
###############################################################################

A_main <- build_graph(
  train_returns,
  GRAPH_THRESHOLD,
  GRAPH_WEIGHTED
)

op_main <- graph_operators(
  A_main
)

COR_GRAPH <- cor(
  train_returns,
  use = "pairwise.complete.obs"
)

graph_edges_idx <- which(
  upper.tri(A_main) & A_main > 0,
  arr.ind = TRUE
)

if (nrow(graph_edges_idx) > 0) {

  graph_edges <- data.frame(
    Asset1 = ASSETS[graph_edges_idx[, 1]],
    Asset2 = ASSETS[graph_edges_idx[, 2]],
    Correlation = COR_GRAPH[graph_edges_idx],
    Weight = A_main[graph_edges_idx]
  )

} else {

  graph_edges <- data.frame(
    Asset1 = character(),
    Asset2 = character(),
    Correlation = numeric(),
    Weight = numeric()
  )

}

write.csv(
  graph_edges,
  file.path(OUTPUT_DIR, "financial_graph_edges.csv"),
  row.names = FALSE
)

graph_summary <- data.frame(
  n_nodes = N_ASSETS,
  n_edges = nrow(graph_edges),
  density = graph_density(A_main),
  n_connected_components = n_components(A_main),
  threshold = GRAPH_THRESHOLD,
  weighted = GRAPH_WEIGHTED,
  mean_abs_corr_all_pairs = mean(
    abs(COR_GRAPH[upper.tri(COR_GRAPH)]),
    na.rm = TRUE
  )
)

write.csv(
  graph_summary,
  file.path(OUTPUT_DIR, "graph_summary.csv"),
  row.names = FALSE
)

###############################################################################
# 7.2 GRAPH CENTRALITY
###############################################################################

centrality <- data.frame(
  asset = ASSETS,
  n_neighbours = rowSums(A_main > 0),
  weighted_degree = rowSums(A_main)
) |>
  arrange(desc(weighted_degree))

write.csv(
  centrality,
  file.path(OUTPUT_DIR, "graph_centrality.csv"),
  row.names = FALSE
)

###############################################################################
# 7.3 GRAPH FREQUENCY ENERGY
###############################################################################

Zf <- apply_p_matrix(
  X[train_idx, , , drop = FALSE],
  op_main$U
)

fe <- colSums(
  matrix(
    Zf,
    ncol = N_ASSETS
  )^2
)

freq_energy_tbl <- data.frame(
  frequency = seq_len(N_ASSETS),
  eigenvalue = op_main$lambda,
  energy = fe,
  energy_share = fe / sum(fe),
  cumulative_share = cumsum(fe / sum(fe))
)

write.csv(
  freq_energy_tbl,
  file.path(OUTPUT_DIR, "graph_frequency_energy.csv"),
  row.names = FALSE
)

###############################################################################
# 8. CNN-LSTM ENCODER
###############################################################################

# Identical neural architecture and training budget for all models.
#
# The encoder is trained as an unsupervised reconstruction model.
# Treatment A and outcome Y are not used in the autoencoder loss.

build_cnn_lstm <- function(
    NT,
    P,
    latent_dim = LATENT_DIM
) {

  input <- layer_input(
    shape = c(NT, P)
  )

  x <- input |>
    layer_conv_1d(
      filters = 32,
      kernel_size = 3,
      padding = "same",
      activation = "relu"
    ) |>
    layer_batch_normalization() |>
    layer_dropout(rate = 0.10) |>
    layer_conv_1d(
      filters = 32,
      kernel_size = 3,
      padding = "same",
      activation = "relu"
    ) |>
    layer_batch_normalization() |>
    layer_lstm(
      units = latent_dim,
      return_sequences = FALSE
    ) |>
    layer_dense(
      units = latent_dim,
      activation = "relu"
    )

  keras_model(
    inputs = input,
    outputs = x
  )

}

train_encoder <- function(
    X_train,
    X_valid
) {

  NT <- dim(X_train)[2]
  P <- dim(X_train)[3]

  encoder <- build_cnn_lstm(
    NT,
    P
  )

  decoder <- encoder$output |>
    layer_dense(
      units = NT * P,
      activation = "linear"
    ) |>
    layer_reshape(
      target_shape = c(NT, P)
    )

  ae <- keras_model(
    inputs = encoder$input,
    outputs = decoder
  )

  ae |>
    compile(
      optimizer = optimizer_adam(
        learning_rate = LEARNING_RATE
      ),
      loss = "mse"
    )

  training_time <- system.time({

    ae |>
      fit(
        X_train,
        X_train,
        validation_data = list(
          X_valid,
          X_valid
        ),
        epochs = EPOCHS,
        batch_size = BATCH_SIZE,
        callbacks = list(
          callback_early_stopping(
            monitor = "val_loss",
            patience = PATIENCE,
            restore_best_weights = TRUE
          )
        ),
        verbose = 0
      )

  })[["elapsed"]]

  list(
    encoder = encoder,
    seconds = training_time,
    n_params = tryCatch(
      as.numeric(count_params(encoder)),
      error = function(e) NA_real_
    )
  )

}

###############################################################################
# 9. NUISANCE MODELS AND EXPLORATORY ADJUSTED CONTRASTS
###############################################################################

fit_propensity <- function(
    W,
    A,
    seed
) {

  if (length(unique(A)) < 2) {
    stop("Propensity model requires both treatment groups.")
  }

  dat <- data.frame(
    A = factor(
      A,
      levels = c(0, 1)
    ),
    W
  )

  ranger(
    A ~ .,
    data = dat,
    probability = TRUE,
    num.trees = NUM_TREES,
    min.node.size = MIN_NODE_SIZE,
    seed = seed
  )

}

# Return the raw estimated propensity scores.
# No clipping is applied here.

predict_propensity_raw <- function(
    fit,
    W
) {

  p <- predict(
    fit,
    data = data.frame(W)
  )$predictions

  if (!"1" %in% colnames(p)) {
    stop("The propensity model did not return a probability for treatment 1.")
  }

  p <- as.numeric(
    p[, "1"]
  )

  pmin(
    pmax(p, 0),
    1
  )

}

# Numerical clipping is used only in the DR score.

clip_propensity <- function(p) {

  pmin(
    pmax(p, MIN_PS),
    MAX_PS
  )

}

fit_outcome <- function(
    W,
    A,
    Y,
    seed
) {

  if (sum(A == 0) < 30 || sum(A == 1) < 30) {
    stop("Insufficient observations in one treatment group.")
  }

  dat <- data.frame(
    Y = as.numeric(Y),
    W
  )

  fit0 <- ranger(
    Y ~ .,
    data = dat[A == 0, , drop = FALSE],
    num.trees = NUM_TREES,
    min.node.size = MIN_NODE_SIZE,
    seed = seed + 1
  )

  fit1 <- ranger(
    Y ~ .,
    data = dat[A == 1, , drop = FALSE],
    num.trees = NUM_TREES,
    min.node.size = MIN_NODE_SIZE,
    seed = seed + 2
  )

  list(
    fit0 = fit0,
    fit1 = fit1
  )

}

predict_outcome <- function(
    fit,
    W
) {

  dd <- data.frame(W)

  list(
    m0 = as.numeric(
      predict(
        fit$fit0,
        data = dd
      )$predictions
    ),
    m1 = as.numeric(
      predict(
        fit$fit1,
        data = dd
      )$predictions
    )
  )

}

###############################################################################
# 9.1 EXPLORATORY DOUBLY ROBUST SCORE
###############################################################################

# This score is an exploratory model-adjusted contrast.
# It should not be interpreted as an identified causal ATE when positivity
# and treatment-assignment assumptions are not satisfied.

dr_score <- function(
    A,
    Y,
    ps,
    m0,
    m1
) {

  m1 - m0 +
    A * (Y - m1) / ps -
    (1 - A) * (Y - m0) / (1 - ps)

}

dr_policy_value <- function(
    A,
    Y,
    ps,
    m0,
    m1,
    pi
) {

  mean(
    pi * m1 +
      (1 - pi) * m0 +
      pi * A * (Y - m1) / ps -
      (1 - pi) * (1 - A) * (Y - m0) / (1 - ps)
  )

}

###############################################################################
# 9.2 OVERLAP DIAGNOSTICS
###############################################################################

overlap_diagnostics <- function(
    ps_raw,
    A
) {

  p0 <- ps_raw[A == 0]
  p1 <- ps_raw[A == 1]

  common_lower <- max(
    min(p0),
    min(p1)
  )

  common_upper <- min(
    max(p0),
    max(p1)
  )

  common_exists <- common_lower < common_upper

  data.frame(
    ps_min = min(ps_raw),
    ps_max = max(ps_raw),

    ps_mean_treated = mean(p1),
    ps_mean_control = mean(p0),

    ps_q05_treated = as.numeric(
      quantile(p1, 0.05, na.rm = TRUE)
    ),

    ps_q95_treated = as.numeric(
      quantile(p1, 0.95, na.rm = TRUE)
    ),

    ps_q05_control = as.numeric(
      quantile(p0, 0.05, na.rm = TRUE)
    ),

    ps_q95_control = as.numeric(
      quantile(p0, 0.95, na.rm = TRUE)
    ),

    ps_outside_05_95 = mean(
      ps_raw < 0.05 | ps_raw > 0.95
    ),

    common_support_lower = common_lower,
    common_support_upper = common_upper,

    common_support_exists = common_exists,

    n_common_support = if (common_exists) {
      sum(
        ps_raw >= common_lower &
          ps_raw <= common_upper
      )
    } else {
      0
    }
  )

}

effective_sample_size <- function(w) {

  if (
    length(w) == 0 ||
    !is.finite(sum(w^2)) ||
    sum(w^2) <= 0
  ) {
    return(NA_real_)
  }

  sum(w)^2 / sum(w^2)

}

###############################################################################
# 9.3 NEWEY-WEST HAC STANDARD ERROR
###############################################################################

nw_se <- function(
    x,
    lag = NULL
) {

  x <- as.numeric(x)

  x <- x[is.finite(x)]

  n <- length(x)

  if (n < 3) {
    return(NA_real_)
  }

  if (is.null(lag)) {
    lag <- floor(
      4 * (n / 100)^(2 / 9)
    )
  }

  lag <- max(
    0,
    min(lag, n - 1)
  )

  z <- x - mean(x)

  gamma0 <- sum(z^2) / n

  s <- gamma0

  if (lag > 0) {

    for (l in seq_len(lag)) {

      gamma_l <- sum(
        z[(l + 1):n] *
          z[1:(n - l)]
      ) / n

      s <- s +
        2 * (1 - l / (lag + 1)) * gamma_l

    }

  }

  sqrt(
    max(s, 0) / n
  )

}

###############################################################################
# 9.4 MOVING-BLOCK BOOTSTRAP
###############################################################################

block_boot_ci <- function(
    x,
    B = BOOT_B,
    block = NULL
) {

  x <- as.numeric(x)

  x <- x[is.finite(x)]

  n <- length(x)

  if (n < 5) {
    return(
      c(NA_real_, NA_real_)
    )
  }

  if (is.null(block)) {

    block <- max(
      2,
      floor(4 * (n / 100)^(2 / 9))
    )

  }

  block <- min(
    block,
    n - 1
  )

  nb <- ceiling(
    n / block
  )

  means <- replicate(B, {

    starts <- sample.int(
      n - block + 1,
      nb,
      replace = TRUE
    )

    ids <- unlist(
      lapply(
        starts,
        function(s) {
          s:(s + block - 1)
        }
      ),
      use.names = FALSE
    )

    ids <- ids[seq_len(n)]

    mean(x[ids])

  })

  as.numeric(
    quantile(
      means,
      c(0.025, 0.975),
      na.rm = TRUE
    )
  )

}

###############################################################################
# 9.5 FORWARD-ONLY EXPANDING-WINDOW CROSS-FITTING
###############################################################################

# This is a training-period nuisance-model diagnostic.
#
# Each evaluation block is predicted using observations strictly preceding
# that block. A temporal gap is removed before each evaluation block.
#
# The first block is used as an initial training period and does not receive
# out-of-fold predictions.

crossfit_forward <- function(
    W,
    A,
    Y,
    K,
    gap = GAP,
    seed = SEED
) {

  n <- nrow(W)

  if (K < 2 || n < 100) {

    return(
      data.frame(
        K = K,
        n_oof = 0,
        adjusted_contrast = NA_real_,
        se_hac = NA_real_,
        ps_outside_05_95 = NA_real_
      )
    )

  }

  cuts <- floor(
    seq(
      0,
      n,
      length.out = K + 2
    )
  )

  ps <- m0 <- m1 <- rep(
    NA_real_,
    n
  )

  for (j in 2:(K + 1)) {

    te_start <- cuts[j] + 1
    te_end <- cuts[j + 1]

    if (te_start > te_end) {
      next
    }

    te <- te_start:te_end

    tr_end <- min(te) - gap - 1

    if (tr_end < 60) {
      next
    }

    tr <- seq_len(tr_end)

    if (
      length(unique(A[tr])) < 2 ||
      sum(A[tr] == 0) < 30 ||
      sum(A[tr] == 1) < 30
    ) {
      next
    }

    pf <- fit_propensity(
      W[tr, , drop = FALSE],
      A[tr],
      seed + j
    )

    ps[te] <- predict_propensity_raw(
      pf,
      W[te, , drop = FALSE]
    )

    of <- fit_outcome(
      W[tr, , drop = FALSE],
      A[tr],
      Y[tr],
      seed + 50 * j
    )

    pr <- predict_outcome(
      of,
      W[te, , drop = FALSE]
    )

    m0[te] <- pr$m0
    m1[te] <- pr$m1

  }

  ok <- is.finite(ps) &
    is.finite(m0) &
    is.finite(m1)

  if (sum(ok) < 20) {

    return(
      data.frame(
        K = K,
        n_oof = sum(ok),
        adjusted_contrast = NA_real_,
        se_hac = NA_real_,
        ps_outside_05_95 = NA_real_
      )
    )

  }

  ps_ok <- clip_propensity(
    ps[ok]
  )

  psi <- dr_score(
    A[ok],
    Y[ok],
    ps_ok,
    m0[ok],
    m1[ok]
  )

  data.frame(
    K = K,
    n_oof = sum(ok),
    adjusted_contrast = mean(psi),
    se_hac = nw_se(psi),
    ps_outside_05_95 = mean(
      ps[ok] < 0.05 | ps[ok] > 0.95
    )
  )

}

###############################################################################
# 10. STRATEGY BACKTEST WITH TRANSACTION COSTS
###############################################################################

# These are realised historical backtest quantities.
# They are not causal policy values.
#
# Policy:
#   1 = hold QQQ
#   0 = hold TLT
#   0.5 = equal-weight portfolio
#
# A switch incurs two one-way trade legs.

strategy_summary <- function(
    name,
    pol,
    y1,
    y0
) {

  gross <- pol * y1 +
    (1 - pol) * y0

  sw <- c(
    0,
    abs(diff(pol))
  )

  net <- gross -
    sw * 2 * COST_BPS_ONE_WAY / 1e4

  wealth <- cumprod(
    1 + net
  )

  summary_df <- data.frame(
    Strategy = name,
    Treatment_Rate = mean(pol),
    Gross_Mean_Daily = mean(gross),
    Net_Mean_Daily = mean(net),
    Ann_Return_Net = mean(net) * TRADING_DAYS,
    Ann_Vol = sd(net) * sqrt(TRADING_DAYS),

    Sharpe_Gross = ifelse(
      sd(gross) > 0,
      mean(gross) / sd(gross) * sqrt(TRADING_DAYS),
      NA_real_
    ),

    Sharpe_Net = ifelse(
      sd(net) > 0,
      mean(net) / sd(net) * sqrt(TRADING_DAYS),
      NA_real_
    ),

    Cumulative_Net = tail(wealth, 1) - 1,

    Max_Drawdown = min(
      wealth / cummax(wealth) - 1
    ),

    Switches_Per_Year = mean(sw) * TRADING_DAYS,

    stringsAsFactors = FALSE
  )

  list(
    summary = summary_df,
    net = net
  )

}

###############################################################################
# 11. TEST-PERIOD METRICS FOR ONE MODEL
###############################################################################

test_metrics <- function(
    model_name,
    cm,
    enc,
    Yt,
    At,
    Y1t,
    Y0t,
    benchmark
) {

  ps_raw <- cm$ps_raw

  ps <- clip_propensity(
    ps_raw
  )

  psi <- dr_score(
    At,
    Yt,
    ps,
    cm$m0,
    cm$m1
  )

  adjusted_contrast <- mean(psi)

  se_hac <- nw_se(psi)

  ci_hac <- adjusted_contrast +
    c(-1, 1) * 1.96 * se_hac

  ci_block <- block_boot_ci(psi)

  predicted_contrast <- cm$m1 - cm$m0

  policy <- as.integer(
    predicted_contrast > 0
  )

  keep <- ps_raw >= TRIM_LO &
    ps_raw <= TRIM_HI

  overlap <- overlap_diagnostics(
    ps_raw,
    At
  )

  ess_treated <- effective_sample_size(
    1 / ps[At == 1]
  )

  ess_control <- effective_sample_size(
    1 / (1 - ps[At == 0])
  )

  data.frame(
    Model = model_name,

    N_test = length(Yt),

    Adjusted_Contrast = adjusted_contrast,

    Contrast_SE_iid = sd(psi) / sqrt(length(psi)),

    Contrast_SE_HAC = se_hac,

    CI_lo_HAC = ci_hac[1],
    CI_hi_HAC = ci_hac[2],

    CI_lo_block = ci_block[1],
    CI_hi_block = ci_block[2],

    Contrast_trimmed = if (sum(keep) >= 30) {
      mean(psi[keep])
    } else {
      NA_real_
    },

    N_trimmed = sum(keep),

    Realised_QQQ_minus_TLT_mean = mean(benchmark),

    Descriptive_difference_from_benchmark =
      adjusted_contrast - mean(benchmark),

    RMSE_vs_realised_cross_asset_difference =
      sqrt(mean((predicted_contrast - benchmark)^2)),

    Correlation_with_realised_cross_asset_difference =
      suppressWarnings(
        cor(predicted_contrast, benchmark)
      ),

    Sign_agreement_with_realised_cross_asset_difference =
      mean(
        sign(predicted_contrast) == sign(benchmark)
      ),

    Augmented_policy_score = dr_policy_value(
      At,
      Yt,
      ps,
      cm$m0,
      cm$m1,
      policy
    ),

    Realised_policy_backtest_gross =
      mean(
        policy * Y1t +
          (1 - policy) * Y0t
      ),

    Policy_QQQ_share = mean(policy),

    ps_clipped_share = mean(
      ps_raw < MIN_PS | ps_raw > MAX_PS
    ),

    ESS_treated = ess_treated,
    ESS_control = ess_control,

    train_seconds = enc$seconds,
    n_params = enc$n_params,

    overlap
  )

}

###############################################################################
# 12. FULL PIPELINE FOR ONE GRAPH VARIANT AND ONE SEED
###############################################################################

run_pipeline <- function(
    v,
    seed,
    detail = FALSE
) {

  set.seed(seed)

  try(
    tensorflow::tf$random$set_seed(seed),
    silent = TRUE
  )

  ###########################################################################
  # 12.1 GRAPH
  ###########################################################################

  Ag <- build_graph(
    train_returns,
    v$threshold,
    GRAPH_WEIGHTED
  )

  if (v$graph_type == "permuted") {
    Ag <- permute_graph(Ag)
  }

  if (v$graph_type == "empty") {
    Ag[,] <- 0
  }

  gp <- graph_operators(Ag)

  models <- strsplit(
    v$models,
    ";",
    fixed = TRUE
  )[[1]]

  ###########################################################################
  # 12.2 MODEL INPUTS
  ###########################################################################

  inputs <- list()

  n_freq <- N_ASSETS

  if ("CNN-LSTM" %in% models) {

    inputs[["CNN-LSTM"]] <- X

  }

  if ("GF-CNN-LSTM" %in% models) {

    keep <- select_freq_keep(
      X[train_idx, , , drop = FALSE],
      gp$U,
      v$freq_energy
    )

    U_use <- if (is.null(keep)) {
      gp$U
    } else {
      gp$U[, keep, drop = FALSE]
    }

    n_freq <- ncol(U_use)

    inputs[["GF-CNN-LSTM"]] <- apply_p_matrix(
      X,
      U_use
    )

  }

  if ("GCN-CNN-LSTM" %in% models) {

    inputs[["GCN-CNN-LSTM"]] <- apply_p_matrix(
      X,
      gp$A_norm
    )

  }

  ###########################################################################
  # 12.3 TEST DATA
  ###########################################################################

  Yt <- Y[test_idx]
  At <- A[test_idx]

  Y1t <- Y1[test_idx]
  Y0t <- Y0[test_idx]

  benchmark <- REALIZED_CROSS_ASSET_DIFFERENCE[
    test_idx
  ]

  vcols <- data.frame(
    variant = v$variant,
    group = v$group,
    threshold = v$threshold,
    graph_type = v$graph_type,
    freq_energy = v$freq_energy,
    seed = seed,

    n_edges = sum(
      Ag[upper.tri(Ag)] > 0
    ),

    graph_density = graph_density(Ag),
    n_components = n_components(Ag),
    n_freq_kept = n_freq,

    stringsAsFactors = FALSE
  )

  ###########################################################################
  # 12.4 RESULT CONTAINERS
  ###########################################################################

  met <- list()
  cf <- list()
  pols <- list()
  psis <- list()
  cates <- list()

  ###########################################################################
  # 12.5 MODEL LOOP
  ###########################################################################

  for (m in names(inputs)) {

    cat(
      "\nTraining:",
      m,
      "| variant:",
      v$variant,
      "| seed:",
      seed,
      "\n"
    )

    Z <- inputs[[m]]

    enc <- train_encoder(
      Z[train_idx, , , drop = FALSE],
      Z[valid_idx, , , drop = FALSE]
    )

    H <- matrix(
      as.numeric(
        predict(
          enc$encoder,
          Z,
          verbose = 0
        )
      ),
      nrow = N
    )

    colnames(H) <- paste0(
      "H",
      seq_len(ncol(H))
    )

    W <- cbind(
      B_all,
      H
    )

    if (any(!is.finite(W))) {
      stop(
        "Non-finite representation values for model: ",
        m
      )
    }

    #########################################################################
    # PROPENSITY MODEL
    #########################################################################

    pf <- fit_propensity(
      W[fit_idx, , drop = FALSE],
      A[fit_idx],
      seed
    )

    ps_test_raw <- predict_propensity_raw(
      pf,
      W[test_idx, , drop = FALSE]
    )

    #########################################################################
    # OUTCOME MODELS
    #########################################################################

    of <- fit_outcome(
      W[fit_idx, , drop = FALSE],
      A[fit_idx],
      Y[fit_idx],
      seed
    )

    po <- predict_outcome(
      of,
      W[test_idx, , drop = FALSE]
    )

    cm <- list(
      ps_raw = ps_test_raw,
      m0 = po$m0,
      m1 = po$m1
    )

    #########################################################################
    # TEST METRICS
    #########################################################################

    met[[m]] <- test_metrics(
      m,
      cm,
      enc,
      Yt,
      At,
      Y1t,
      Y0t,
      benchmark
    )

    #########################################################################
    # PREDICTED CONTRAST AND POLICY
    #########################################################################

    cates[[m]] <- cm$m1 - cm$m0

    pols[[m]] <- as.integer(
      cates[[m]] > 0
    )

    psis[[m]] <- dr_score(
      At,
      Yt,
      clip_propensity(ps_test_raw),
      cm$m0,
      cm$m1
    )

    #########################################################################
    # FORWARD-ONLY TRAINING-PERIOD CROSS-FITTING
    #########################################################################

    if (nzchar(v$crossfit_k)) {

      for (K in as.integer(
        strsplit(v$crossfit_k, ";", fixed = TRUE)[[1]]
      )) {

        cf_result <- crossfit_forward(
          W[train_idx, , drop = FALSE],
          A[train_idx],
          Y[train_idx],
          K = K,
          seed = seed + K
        )

        cf[[length(cf) + 1]] <- cbind(
          Model = m,
          cf_result
        )

      }

    }

    try(
      keras3::clear_session(),
      silent = TRUE
    )

    gc()

  }

  ###########################################################################
  # 12.6 STRATEGY BACKTESTS
  ###########################################################################

  strat <- list()
  daily <- NULL

  add_strat <- function(
      nm,
      pol
  ) {

    s <- strategy_summary(
      nm,
      pol,
      Y1t,
      Y0t
    )

    strat[[length(strat) + 1]] <<- s$summary

    if (detail) {

      daily <<- rbind(
        daily,
        data.frame(
          date = analysis_dates[test_idx],
          Strategy = nm,
          net_return = s$net
        )
      )

    }

  }

  for (m in names(pols)) {
    add_strat(
      m,
      pols[[m]]
    )
  }

  if (detail) {

    add_strat(
      "Always QQQ",
      rep(1, length(Yt))
    )

    add_strat(
      "Always TLT",
      rep(0, length(Yt))
    )

    add_strat(
      "Equal weight 50/50",
      rep(0.5, length(Yt))
    )

    add_strat(
      "Observational momentum rule",
      At
    )

    # Nonimplementable hindsight reference.
    # It must not be presented as a feasible investment strategy.
    add_strat(
      "Nonimplementable hindsight upper bound",
      as.integer(benchmark > 0)
    )

  }

  ###########################################################################
  # 12.7 REGIME ANALYSIS AND DESCRIPTIVE DIAGNOSTICS
  ###########################################################################

  regimes <- NULL
  drivers <- NULL
  contrast_df <- NULL

  if (detail) {

    vol_thr <- median(
      VOL_QQQ[train_idx],
      na.rm = TRUE
    )

    reg <- ifelse(
      VOL_QQQ[test_idx] > vol_thr,
      "High volatility",
      "Low volatility"
    )

    half <- ifelse(
      seq_along(test_idx) <= length(test_idx) / 2,
      "Test first half",
      "Test second half"
    )

    regime_names <- c(
      "High volatility",
      "Low volatility",
      "Test first half",
      "Test second half"
    )

    regime_indices <- list(
      which(reg == "High volatility"),
      which(reg == "Low volatility"),
      which(half == "Test first half"),
      which(half == "Test second half")
    )

    regimes <- do.call(
      rbind,
      lapply(names(psis), function(m) {

        do.call(
          rbind,
          lapply(seq_along(regime_names), function(j) {

            idx <- regime_indices[[j]]

            if (length(idx) < 20) {
              return(NULL)
            }

            data.frame(
              Model = m,
              Subset = regime_names[j],
              n = length(idx),

              Adjusted_Contrast = mean(
                psis[[m]][idx]
              ),

              Contrast_SE_HAC = nw_se(
                psis[[m]][idx]
              ),

              Sign_agreement_with_realised_difference =
                mean(
                  sign(cates[[m]][idx]) ==
                    sign(benchmark[idx])
                ),

              Realised_policy_backtest_gross =
                mean(
                  pols[[m]][idx] * Y1t[idx] +
                    (1 - pols[[m]][idx]) * Y0t[idx]
                )
            )

          })
        )

      })
    )

    #######################################################################
    # PREDICTED-CONTRAST DRIVERS
    #######################################################################

    drivers <- do.call(
      rbind,
      lapply(names(cates), function(m) {

        data.frame(
          Model = m,

          cor_with_momentum_gap = suppressWarnings(
            cor(
              cates[[m]],
              MOMENTUM_GAP[test_idx]
            )
          ),

          cor_with_QQQ_window_vol = suppressWarnings(
            cor(
              cates[[m]],
              VOL_QQQ[test_idx]
            )
          ),

          cor_with_TLT_window_vol = suppressWarnings(
            cor(
              cates[[m]],
              VOL_TLT[test_idx]
            )
          )
        )

      })
    )

    #######################################################################
    # PREDICTED CONTRAST DATA
    #######################################################################

    contrast_df <- data.frame(
      date = analysis_dates[test_idx],
      A = At,
      observed_return = Yt,
      QQQ_next_return = Y1t,
      TLT_next_return = Y0t,

      Realised_QQQ_minus_TLT = benchmark,

      setNames(
        as.data.frame(cates),
        paste0(
          gsub("-", "_", names(cates)),
          "_Predicted_Contrast"
        )
      )
    )

  }

  ###########################################################################
  # 12.8 RETURN
  ###########################################################################

  add_v <- function(df) {

    if (is.null(df) || nrow(df) == 0) {
      return(NULL)
    }

    cbind(
      vcols,
      df
    )

  }

  list(
    metrics = add_v(
      do.call(rbind, met)
    ),

    crossfit = add_v(
      do.call(rbind, cf)
    ),

    strategy = add_v(
      do.call(rbind, strat)
    ),

    regimes = add_v(regimes),

    drivers = add_v(drivers),

    contrast = contrast_df,

    daily = daily
  )

}

###############################################################################
# 13. VARIANT TABLE: MAIN AND SENSITIVITY ANALYSES
###############################################################################

mk <- function(
    variant,
    group,
    threshold = GRAPH_THRESHOLD,
    graph_type = "corr",
    freq_energy = 1,
    models = paste(ALL_MODELS, collapse = ";"),
    n_seeds = SENS_N_SEEDS,
    crossfit_k = ""
) {

  data.frame(
    variant = variant,
    group = group,
    threshold = threshold,
    graph_type = graph_type,
    freq_energy = freq_energy,
    models = models,
    n_seeds = n_seeds,
    crossfit_k = crossfit_k,
    stringsAsFactors = FALSE
  )

}

GRAPH_MODELS <- "GF-CNN-LSTM;GCN-CNN-LSTM"

variant_list <- list(

  mk(
    "main",
    "main",
    n_seeds = N_SEEDS,
    crossfit_k = paste(
      K_GRID,
      collapse = ";"
    )
  )

)

if (RUN_SENSITIVITY) {

  # Graph-threshold sensitivity
  for (th in THRESHOLD_GRID) {

    variant_list[[length(variant_list) + 1]] <- mk(
      sprintf("threshold %.2f", th),
      "threshold",
      threshold = th,
      models = GRAPH_MODELS
    )

  }

  # Permuted graph placebo
  variant_list[[length(variant_list) + 1]] <- mk(
    "permuted graph placebo",
    "placebo",
    graph_type = "permuted",
    models = GRAPH_MODELS
  )

  # Empty graph
  variant_list[[length(variant_list) + 1]] <- mk(
    "empty graph",
    "placebo",
    graph_type = "empty",
    models = GRAPH_MODELS
  )

  # Frequency truncation
  for (fe_t in FREQ_GRID) {

    variant_list[[length(variant_list) + 1]] <- mk(
      sprintf("GF energy >= %.2f", fe_t),
      "freq_trunc",
      freq_energy = fe_t,
      models = "GF-CNN-LSTM"
    )

  }

}

variants <- do.call(
  rbind,
  variant_list
)

write.csv(
  variants,
  file.path(OUTPUT_DIR, "variant_design_table.csv"),
  row.names = FALSE
)

###############################################################################
# 14. RUN MAIN EXPERIMENT AND SENSITIVITY ANALYSES
###############################################################################

banner(
  "RUNNING MAIN SPECIFICATION AND SENSITIVITY ANALYSES"
)

runs <- list()

for (vi in seq_len(nrow(variants))) {

  v <- variants[vi, , drop = FALSE]

  for (s in seq_len(v$n_seeds)) {

    current_seed <- SEED + 101 * (s - 1)

    cat(
      sprintf(
        "\n[%d/%d] %s | seed %d/%d\n",
        vi,
        nrow(variants),
        v$variant,
        s,
        v$n_seeds
      )
    )

    res <- tryCatch(

      run_pipeline(
        v,
        current_seed,
        detail = (
          v$group == "main" &&
            s == 1
        )
      ),

      error = function(e) {

        message(
          "FAILED: ",
          v$variant,
          " | seed ",
          s,
          " | ",
          conditionMessage(e)
        )

        NULL

      }

    )

    if (!is.null(res)) {

      runs[[length(runs) + 1]] <- res

    }

  }

}

if (length(runs) == 0) {
  stop("All model runs failed.")
}

collect <- function(nm) {

  bind_rows(
    lapply(
      runs,
      function(r) r[[nm]]
    )
  )

}

metrics_all <- collect("metrics")

crossfit_all <- collect("crossfit")

strategy_all <- collect("strategy")

regimes_all <- collect("regimes")

drivers_all <- collect("drivers")

daily_all <- collect("daily")

contrast_results <- collect("contrast")

###############################################################################
# 14.1 SAVE RUN-LEVEL RESULTS
###############################################################################

write.csv(
  metrics_all,
  file.path(OUTPUT_DIR, "metrics_all_runs.csv"),
  row.names = FALSE
)

write.csv(
  crossfit_all,
  file.path(OUTPUT_DIR, "training_forward_crossfit_diagnostic.csv"),
  row.names = FALSE
)

write.csv(
  strategy_all,
  file.path(OUTPUT_DIR, "strategy_all_runs.csv"),
  row.names = FALSE
)

write.csv(
  regimes_all,
  file.path(OUTPUT_DIR, "regime_analysis.csv"),
  row.names = FALSE
)

write.csv(
  drivers_all,
  file.path(OUTPUT_DIR, "predicted_contrast_drivers.csv"),
  row.names = FALSE
)

write.csv(
  contrast_results,
  file.path(OUTPUT_DIR, "predicted_contrast_comparison.csv"),
  row.names = FALSE
)

###############################################################################
# 15. SUMMARIES ACROSS SEEDS
###############################################################################

summ_cols <- c(

  "Adjusted_Contrast",
  "Contrast_SE_HAC",
  "CI_lo_HAC",
  "CI_hi_HAC",

  "Contrast_trimmed",
  "N_trimmed",

  "Realised_QQQ_minus_TLT_mean",
  "Descriptive_difference_from_benchmark",

  "RMSE_vs_realised_cross_asset_difference",
  "Correlation_with_realised_cross_asset_difference",
  "Sign_agreement_with_realised_cross_asset_difference",

  "Augmented_policy_score",
  "Realised_policy_backtest_gross",
  "Policy_QQQ_share",

  "ps_clipped_share",
  "ps_outside_05_95",

  "ps_mean_treated",
  "ps_mean_control",

  "common_support_lower",
  "common_support_upper",
  "common_support_exists",
  "n_common_support",

  "ESS_treated",
  "ESS_control",

  "train_seconds",
  "n_params"

)

available_summ_cols <- intersect(
  summ_cols,
  names(metrics_all)
)

variant_summary <- metrics_all |>
  group_by(
    variant,
    group,
    threshold,
    graph_type,
    freq_energy,
    n_edges,
    n_components,
    n_freq_kept,
    Model
  ) |>
  summarise(
    n_seeds = n(),

    across(
      all_of(available_summ_cols),
      list(
        mean = ~mean(.x, na.rm = TRUE),
        sd = ~sd(.x, na.rm = TRUE)
      ),
      .names = "{.col}__{.fn}"
    ),

    .groups = "drop"
  )

write.csv(
  variant_summary,
  file.path(OUTPUT_DIR, "variant_summary_mean_sd.csv"),
  row.names = FALSE
)

###############################################################################
# 15.1 MAIN THREE-MODEL COMPARISON
###############################################################################

main_results <- metrics_all |>
  filter(variant == "main") |>
  group_by(Model) |>
  summarise(
    n_seeds = n(),

    across(
      all_of(available_summ_cols),
      list(
        mean = ~mean(.x, na.rm = TRUE),
        sd = ~sd(.x, na.rm = TRUE)
      ),
      .names = "{.col}__{.fn}"
    ),

    .groups = "drop"
  ) |>
  arrange(
    match(Model, ALL_MODELS)
  )

write.csv(
  main_results,
  file.path(OUTPUT_DIR, "three_model_adjusted_contrast_results.csv"),
  row.names = FALSE
)

###############################################################################
# 15.2 STRATEGY BACKTEST SUMMARY
###############################################################################

strategy_summary_tbl <- strategy_all |>
  group_by(
    variant,
    group,
    threshold,
    graph_type,
    freq_energy,
    Strategy
  ) |>
  summarise(
    across(
      -seed,
      ~mean(.x, na.rm = TRUE)
    ),
    .groups = "drop"
  )

write.csv(
  strategy_summary_tbl,
  file.path(OUTPUT_DIR, "strategy_backtest_summary.csv"),
  row.names = FALSE
)

###############################################################################
# 15.3 COMPUTATIONAL COST
###############################################################################

cost_tbl <- metrics_all |>
  filter(variant == "main") |>
  group_by(Model) |>
  summarise(
    train_seconds_mean = mean(
      train_seconds,
      na.rm = TRUE
    ),

    train_seconds_sd = sd(
      train_seconds,
      na.rm = TRUE
    ),

    n_params = mean(
      n_params,
      na.rm = TRUE
    ),

    .groups = "drop"
  )

write.csv(
  cost_tbl,
  file.path(OUTPUT_DIR, "computational_cost.csv"),
  row.names = FALSE
)

###############################################################################
# 15.4 PROPENSITY-SCORE AND OVERLAP REPORT
###############################################################################

overlap_cols <- intersect(
  c(
    "Model",
    "variant",
    "seed",
    "ps_min",
    "ps_max",
    "ps_mean_treated",
    "ps_mean_control",
    "ps_q05_treated",
    "ps_q95_treated",
    "ps_q05_control",
    "ps_q95_control",
    "ps_outside_05_95",
    "common_support_lower",
    "common_support_upper",
    "common_support_exists",
    "n_common_support",
    "ESS_treated",
    "ESS_control"
  ),
  names(metrics_all)
)

overlap_report <- metrics_all |>
  select(
    all_of(overlap_cols)
  )

write.csv(
  overlap_report,
  file.path(OUTPUT_DIR, "propensity_overlap_diagnostics.csv"),
  row.names = FALSE
)

###############################################################################
# 16. PLOTS
###############################################################################

theme_pub <- theme_bw(
  base_size = 12
) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(
      face = "bold",
      hjust = 0.5
    ),
    panel.grid.minor = element_blank()
  )

###############################################################################
# 16.1 PREDICTED CONTRAST VS REALISED CROSS-ASSET DIFFERENCE
###############################################################################

if (
  !is.null(contrast_results) &&
    nrow(contrast_results) > 0
) {

  cp <- contrast_results |>
    select(
      date,
      Realised_QQQ_minus_TLT,
      ends_with("_Predicted_Contrast")
    ) |>
    distinct() |>
    pivot_longer(
      cols = -date,
      names_to = "Series",
      values_to = "Return_Contrast"
    )

  p1 <- ggplot(
    cp,
    aes(
      x = date,
      y = Return_Contrast,
      linetype = Series
    )
  ) +
    geom_line(
      linewidth = 0.5
    ) +
    geom_hline(
      yintercept = 0,
      linetype = "dashed"
    ) +
    labs(
      title = paste(
        "Predicted QQQ-TLT return contrast",
        "and realised cross-asset difference"
      ),
      x = "Date",
      y = "Return contrast"
    ) +
    theme_pub

  ggsave(
    file.path(
      OUTPUT_DIR,
      "predicted_contrast_comparison.png"
    ),
    p1,
    width = 12,
    height = 6.5,
    dpi = 300
  )

}

###############################################################################
# 16.2 NET CUMULATIVE WEALTH
###############################################################################

if (
  !is.null(daily_all) &&
    nrow(daily_all) > 0
) {

  w <- daily_all |>
    group_by(Strategy) |>
    arrange(
      date,
      .by_group = TRUE
    ) |>
    mutate(
      wealth = cumprod(1 + net_return)
    ) |>
    ungroup()

  p2 <- ggplot(
    w,
    aes(
      x = date,
      y = wealth,
      colour = Strategy
    )
  ) +
    geom_line() +
    labs(
      title = sprintf(
        "Cumulative net wealth (cost: %d bp per trade leg)",
        COST_BPS_ONE_WAY
      ),
      x = "Date",
      y = "Wealth (initial value = 1)"
    ) +
    theme_pub

  ggsave(
    file.path(
      OUTPUT_DIR,
      "strategy_cumulative_wealth.png"
    ),
    p2,
    width = 12,
    height = 6.5,
    dpi = 300
  )

}

###############################################################################
# 16.3 GRAPH-THRESHOLD SENSITIVITY
###############################################################################

if (RUN_SENSITIVITY) {

  th_plot <- variant_summary |>
    filter(group == "threshold") |>
    mutate(
      lo = Adjusted_Contrast__mean -
        1.96 * Contrast_SE_HAC__mean,

      hi = Adjusted_Contrast__mean +
        1.96 * Contrast_SE_HAC__mean
    )

  if (nrow(th_plot) > 0) {

    p3 <- ggplot(
      th_plot,
      aes(
        x = threshold,
        y = Adjusted_Contrast__mean,
        colour = Model,
        shape = Model
      )
    ) +
      geom_pointrange(
        aes(
          ymin = lo,
          ymax = hi
        ),
        position = position_dodge(0.01)
      ) +
      geom_hline(
        yintercept = 0,
        linetype = "dashed"
      ) +
      labs(
        title = paste(
          "Exploratory adjusted contrast",
          "across graph thresholds"
        ),
        x = "Absolute correlation threshold",
        y = "Adjusted contrast (daily return units)"
      ) +
      theme_pub

    ggsave(
      file.path(
        OUTPUT_DIR,
        "graph_threshold_sensitivity.png"
      ),
      p3,
      width = 9,
      height = 6,
      dpi = 300
    )

  }

}

###############################################################################
# 16.4 GRAPH-FREQUENCY ENERGY
###############################################################################

p4 <- ggplot(
  freq_energy_tbl,
  aes(
    x = frequency,
    y = energy_share
  )
) +
  geom_col() +
  geom_line(
    aes(y = cumulative_share),
    linewidth = 0.8
  ) +
  geom_point(
    aes(y = cumulative_share)
  ) +
  labs(
    title = "Graph-frequency energy distribution",
    x = "Graph frequency index",
    y = "Energy share / cumulative energy share"
  ) +
  theme_pub

ggsave(
  file.path(
    OUTPUT_DIR,
    "graph_frequency_energy.png"
  ),
  p4,
  width = 9,
  height = 6,
  dpi = 300
)

###############################################################################
# 17. DESIGN SPECIFICATION AND REPRODUCIBILITY
###############################################################################

design_text <- c(

  "STUDY DESIGN",
  "------------------------------------------------------------",

  paste0(
    "OBSERVATION UNIT: one rolling window of LOOKBACK = ",
    LOOKBACK,
    " trading days."
  ),

  "DECISION DATE: close of the final day in each rolling window.",

  "OUTCOME DATE: the next trading day.",

  paste0(
    "TREATMENT: A = 1 if cumulative ",
    TREATMENT_ASSET,
    " return exceeds cumulative ",
    CONTROL_ASSET,
    " return over the preceding window; otherwise A = 0."
  ),

  paste0(
    "OBSERVED OUTCOME: next-day return of the asset selected by A."
  ),

  paste0(
    "REFERENCE DIFFERENCE: next-day QQQ return minus next-day TLT return."
  ),

  paste0(
    "The reference difference is a realised cross-asset return difference, ",
    "not an identified individual-level causal treatment effect."
  ),

  "",
  "IDENTIFICATION AND INTERPRETATION",
  "------------------------------------------------------------",

  paste0(
    "Treatment is a deterministic function of historical returns that ",
    "also enter the covariates."
  ),

  paste0(
    "Consequently, positivity may fail by construction. Propensity-score ",
    "clipping does not establish positivity."
  ),

  paste0(
    "Doubly robust scores are reported as exploratory model-adjusted ",
    "contrasts, not identified causal ATEs."
  ),

  paste0(
    "Predicted contrasts, RMSE, correlations, and sign agreement relative ",
    "to the realised QQQ-TLT difference are descriptive predictive metrics."
  ),

  paste0(
    "Augmented policy scores are exploratory scores and are not interpreted ",
    "as identified causal policy values."
  ),

  paste0(
    "No E-values are calculated."
  ),

  "",
  "COVARIATES AND REPRESENTATION",
  "------------------------------------------------------------",

  paste0(
    "B = window mean and standard deviation of each standardised asset series."
  ),

  paste0(
    "H = learned 32-dimensional CNN-LSTM representation."
  ),

  paste0(
    "W = [B, H]."
  ),

  paste0(
    "Representation learning uses an unsupervised MSE autoencoder; ",
    "A and Y are not used in the reconstruction loss."
  ),

  "",
  "NEURAL ARCHITECTURE",
  "------------------------------------------------------------",

  paste0(
    "Conv1D(32,3)-BN-Dropout(0.10)-Conv1D(32,3)-BN-LSTM(32)-Dense(32)."
  ),

  paste0(
    "Optimizer: Adam; learning rate = ",
    LEARNING_RATE,
    "; batch size = ",
    BATCH_SIZE,
    "; maximum epochs = ",
    EPOCHS,
    "; early-stopping patience = ",
    PATIENCE,
    "."
  ),

  "",
  "NUISANCE MODELS",
  "------------------------------------------------------------",

  paste0(
    "Propensity model: ranger probability forest."
  ),

  paste0(
    "Outcome models: separate ranger regression forests by observed treatment."
  ),

  paste0(
    "Nuisance models are trained using the chronological training and ",
    "validation periods."
  ),

  paste0(
    "Propensity scores are reported raw and clipped. Clipping is used ",
    "only for numerical stabilization."
  ),

  "",
  "SAMPLE SPLITTING",
  "------------------------------------------------------------",

  paste0(
    "Chronological training, validation, and test splits."
  ),

  paste0(
    "Embargo = ",
    GAP,
    " windows between adjacent splits."
  ),

  paste0(
    "Forward-only expanding-window cross-fitting is conducted within ",
    "the training period as a nuisance-model diagnostic."
  ),

  "",
  "INFERENCE",
  "------------------------------------------------------------",

  paste0(
    "Newey-West HAC standard errors and moving-block-bootstrap ",
    "percentile confidence intervals."
  ),

  paste0(
    "These quantify uncertainty in exploratory adjusted contrasts ",
    "under the specified procedure; they do not resolve identification."
  ),

  "",
  "GRAPH",
  "------------------------------------------------------------",

  paste0(
    "Nodes = financial return series."
  ),

  paste0(
    "Edges are defined by absolute training-period correlation exceeding ",
    "the selected threshold."
  ),

  paste0(
    "Edge weights are absolute correlations or binary adjacency weights."
  ),

  paste0(
    "Placebo graph = graph-node permutation while retaining feature order."
  ),

  "",
  "BACKTEST",
  "------------------------------------------------------------",

  paste0(
    "Predicted-contrast policy holds QQQ if the predicted contrast is positive ",
    "and TLT otherwise."
  ),

  paste0(
    "Transaction cost = two trade legs times ",
    COST_BPS_ONE_WAY,
    " basis points per one-way leg."
  ),

  paste0(
    "Strategy metrics are realised historical backtest results, ",
    "not causal policy values."
  )

)

writeLines(
  design_text,
  file.path(
    OUTPUT_DIR,
    "design_specification.txt"
  )
)

###############################################################################
# 17.1 RUN CONFIGURATION
###############################################################################

configuration <- data.frame(
  parameter = c(
    "SEED",
    "LOOKBACK",
    "GAP",
    "TRAIN_PROP",
    "VALID_PROP",
    "NUM_TREES",
    "MIN_NODE_SIZE",
    "MIN_PS",
    "MAX_PS",
    "TRIM_LO",
    "TRIM_HI",
    "EPOCHS",
    "BATCH_SIZE",
    "LEARNING_RATE",
    "LATENT_DIM",
    "PATIENCE",
    "GRAPH_THRESHOLD",
    "GRAPH_WEIGHTED",
    "MAX_ASSETS",
    "N_SEEDS",
    "SENS_N_SEEDS",
    "K_GRID",
    "BOOT_B",
    "COST_BPS_ONE_WAY",
    "PRICE_MODE",
    "RETURN_UNIT",
    "n_raw_rows",
    "n_rows_dropped_missing",
    "prices_converted",
    "percent_converted"
  ),

  value = as.character(
    c(
      SEED,
      LOOKBACK,
      GAP,
      TRAIN_PROP,
      VALID_PROP,
      NUM_TREES,
      MIN_NODE_SIZE,
      MIN_PS,
      MAX_PS,
      TRIM_LO,
      TRIM_HI,
      EPOCHS,
      BATCH_SIZE,
      LEARNING_RATE,
      LATENT_DIM,
      PATIENCE,
      GRAPH_THRESHOLD,
      GRAPH_WEIGHTED,
      MAX_ASSETS,
      N_SEEDS,
      SENS_N_SEEDS,
      paste(K_GRID, collapse = ","),
      BOOT_B,
      COST_BPS_ONE_WAY,
      PRICE_MODE,
      RETURN_UNIT,
      n_raw_rows,
      n_dropped,
      is_price,
      is_pct
    )
  )
)

write.csv(
  configuration,
  file.path(
    OUTPUT_DIR,
    "run_configuration.csv"
  ),
  row.names = FALSE
)

###############################################################################
# 17.2 SAVE R OBJECTS
###############################################################################

saveRDS(
  list(
    A_main = A_main,
    op_main = op_main,
    assets = ASSETS,
    variants = variants,
    metrics_all = metrics_all,
    crossfit_all = crossfit_all,
    strategy_all = strategy_all,
    contrast_results = contrast_results,
    main_results = main_results,
    graph_summary = graph_summary,
    frequency_energy = freq_energy_tbl
  ),
  file.path(
    OUTPUT_DIR,
    "financial_graph_analysis_objects.rds"
  )
)

###############################################################################
# 17.3 SESSION INFORMATION
###############################################################################

writeLines(
  capture.output(sessionInfo()),
  file.path(
    OUTPUT_DIR,
    "sessionInfo.txt"
  )
)

###############################################################################
# 18. FINAL RESULTS
###############################################################################

banner(
  "FINAL GRAPH-REPRESENTATION FINANCIAL ANALYSIS"
)

cat(
  "Data object:",
  DATA_OBJECT,
  "\n"
)

cat(
  "Number of windows:",
  N,
  "\n"
)

cat(
  "Number of graph nodes:",
  N_ASSETS,
  "\n"
)

cat(
  "Number of graph edges:",
  nrow(graph_edges),
  "\n"
)

cat(
  "Connected components:",
  graph_summary$n_connected_components,
  "\n"
)

cat(
  "Treatment definition: cumulative",
  TREATMENT_ASSET,
  "return exceeds cumulative",
  CONTROL_ASSET,
  "return over the preceding window.\n"
)

cat(
  "Mean realised QQQ-TLT next-day return difference:",
  round(
    MEAN_REALIZED_CROSS_ASSET_DIFFERENCE,
    6
  ),
  "\n\n"
)

###############################################################################
# 18.1 MAIN MODEL COMPARISON
###############################################################################

key_columns <- c(
  "Model",
  "n_seeds",
  "Adjusted_Contrast__mean",
  "Adjusted_Contrast__sd",
  "Contrast_SE_HAC__mean",
  "Sign_agreement_with_realised_cross_asset_difference__mean",
  "RMSE_vs_realised_cross_asset_difference__mean",
  "Augmented_policy_score__mean",
  "ps_clipped_share__mean",
  "ps_outside_05_95__mean",
  "ESS_treated__mean",
  "ESS_control__mean"
)

key_columns <- intersect(
  key_columns,
  names(main_results)
)

key <- main_results |>
  select(
    all_of(key_columns)
  )

print(
  as.data.frame(key),
  row.names = FALSE
)

###############################################################################
# 18.2 IDENTIFICATION WARNING
###############################################################################

banner(
  "IDENTIFICATION AND OVERLAP DIAGNOSTICS"
)

cat(
  paste(
    "IMPORTANT: Treatment is deterministically defined by the historical",
    "QQQ-TLT return difference.",
    "\nThe same historical returns are included in the covariates.",
    "\nTherefore, positivity may fail by construction.",
    "\nPropensity-score clipping does not repair this identification problem.",
    "\nThe reported adjusted contrasts are exploratory model-adjusted",
    "comparisons, not identified causal effects.\n"
  )
)

if (
  "ps_outside_05_95__mean" %in% names(main_results) &&
    any(
      main_results$ps_outside_05_95__mean > 0.5,
      na.rm = TRUE
    )
) {

  cat(
    "\nWARNING: More than half of the test observations have raw propensity",
    "scores outside [0.05, 0.95].\n"
  )

  cat(
    "This indicates substantial lack of overlap and unstable weighting.\n"
  )

}

###############################################################################
# 18.3 STRATEGY BACKTEST
###############################################################################

banner(
  "STRATEGY BACKTEST: MAIN SPECIFICATION, NET OF COSTS"
)

main_strategy <- strategy_summary_tbl |>
  filter(variant == "main") |>
  select(
    Strategy,
    Treatment_Rate,
    Ann_Return_Net,
    Ann_Vol,
    Sharpe_Net,
    Cumulative_Net,
    Max_Drawdown,
    Switches_Per_Year
  )

print(
  as.data.frame(main_strategy),
  row.names = FALSE
)

cat(
  "\nOutputs written to:",
  normalizePath(OUTPUT_DIR),
  "\n"
)

###############################################################################
# END OF SCRIPT
###############################################################################
