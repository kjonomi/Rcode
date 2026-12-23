###############################################################################
# GRAPH-FREQUENCY VS GRAPH-CONVOLUTION REPRESENTATION LEARNING
# FOR CAUSAL INFERENCE WITH FUNCTIONAL-TEMPORAL DATA
#
# Revised implementation:
#   1. CNN-LSTM, GF-CNN-LSTM, GCN-CNN-LSTM representation learners
#   2. Disjoint representation-training / validation / causal-evaluation split
#   3. Stratified K-fold cross-fitting on the independent causal-evaluation set
#   4. Raw propensity diagnostics and common-support summaries
#   5. AIPW ATE, influence-function SE/CI, CATE and policy evaluation
#   6. Graph sparsity, graph misspecification, frequency truncation,
#      unmeasured-confounding and K-fold sensitivity studies
#   7. Reproducibility, computational-cost and paired-test outputs
#   8. Strictly audited, disabled-by-default financial-data template
#
# IMPORTANT:
# - This is a simulation framework. The 50/10/40 split reduces representation-
#   evaluation reuse; the causal estimators still require consistency,
#   conditional exchangeability, positivity, and appropriate nuisance fits.
# - Propensity clipping is for numerical stability, not a repair for positivity.
# - Increase N_REP substantially before making precise CI-coverage claims.
###############################################################################

rm(list = ls())
invisible(gc())

###############################################################################
# 0. PACKAGES
###############################################################################

required_packages <- c("keras3", "tensorflow", "ranger", "Matrix",
                       "dplyr", "tidyr", "ggplot2")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}
suppressPackageStartupMessages({
  library(keras3)
  library(tensorflow)
  library(ranger)
  library(Matrix)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

###############################################################################
# 1. GLOBAL SETTINGS
###############################################################################

SEED_BASE <- 20260830
N <- 1000
P <- 20
NT <- 30

# For publication-level coverage assessment, use at least 100-200 replications
# if computational resources permit. Thirty replications give imprecise MCSEs.
N_REP <- 100
N_REP_ABL <- 30

# Disjoint sample partition: representation train / representation validation /
# causal evaluation. No evaluation observations are used to fit the encoder.
REP_TRAIN_PROP <- 0.50
REP_VALID_PROP <- 0.10
CAUSAL_EVAL_PROP <- 0.40

EPOCHS <- 40
BATCH_SIZE <- 32
LEARNING_RATE <- 0.001
LATENT_DIM <- 32
CONV_FILTERS <- 32
KERNEL_SIZE <- 3
DROPOUT <- 0.10
PATIENCE <- 7

RHO_TIME <- 0.70
GRAPH_STRENGTH <- 0.50
MIN_PS <- 0.05
MAX_PS <- 0.95
OVERLAP_DIAGNOSTIC_LO <- 0.05
OVERLAP_DIAGNOSTIC_HI <- 0.95

K_MAIN <- 5
K_GRID <- c(2, 5, 10)
N_TREES <- 300
MIN_NODE <- 10

RUN_MAIN <- TRUE
RUN_SPARSITY <- TRUE
RUN_MISSPEC <- TRUE
RUN_FREQ_TRUNC <- TRUE
RUN_UNOBSERVED <- TRUE
RUN_FINANCIAL <- FALSE

ALL_MODELS <- c("CNN-LSTM", "GF-CNN-LSTM", "GCN-CNN-LSTM")

OUTPUT_DIR <- "graph_causal_results_revised"
FIGURE_DIR <- file.path(OUTPUT_DIR, "figures")
dir.create(FIGURE_DIR, recursive = TRUE, showWarnings = FALSE)

stopifnot(abs(REP_TRAIN_PROP + REP_VALID_PROP + CAUSAL_EVAL_PROP - 1) < 1e-10)
stopifnot(REP_TRAIN_PROP > 0, REP_VALID_PROP > 0, CAUSAL_EVAL_PROP > 0)
stopifnot(all(K_GRID >= 2), K_MAIN >= 2)

set.seed(SEED_BASE)
try(tensorflow::tf$random$set_seed(SEED_BASE), silent = TRUE)
# If needed, set CUDA_VISIBLE_DEVICES=-1 BEFORE loading TensorFlow.
try(tensorflow::tf$config$set_visible_devices(list(), device_type = "GPU"),
    silent = TRUE)

###############################################################################
# 2. GENERAL HELPERS
###############################################################################

safe_scale <- function(x) {
  mu <- mean(x, na.rm = TRUE)
  sig <- sd(as.numeric(x), na.rm = TRUE)
  if (!is.finite(sig) || sig < 1e-8) sig <- 1
  (x - mu) / sig
}

validate_numeric <- function(x, name = "object") {
  if (!length(x)) stop(name, " is empty.")
  if (any(!is.finite(x))) stop(name, " contains non-finite values.")
  invisible(TRUE)
}

name_mat <- function(M) {
  nm <- paste0("X", seq_len(nrow(M)))
  dimnames(M) <- list(nm, nm)
  M
}

split_sample <- function(n, seed) {
  set.seed(seed)
  idx <- sample.int(n)
  n_tr <- floor(REP_TRAIN_PROP * n)
  n_va <- floor(REP_VALID_PROP * n)
  train <- idx[seq_len(n_tr)]
  valid <- idx[n_tr + seq_len(n_va)]
  eval <- idx[(n_tr + n_va + 1L):n]
  if (!length(eval)) stop("Causal evaluation split is empty.")
  stopifnot(length(intersect(train, valid)) == 0L,
            length(intersect(train, eval)) == 0L,
            length(intersect(valid, eval)) == 0L)
  list(train = train, valid = valid, eval = eval)
}

###############################################################################
# 3. GRAPH CONSTRUCTION
###############################################################################

make_chain_graph <- function(p) {
  A <- matrix(0, p, p)
  if (p > 1) for (j in seq_len(p - 1L)) {
    A[j, j + 1L] <- 1
    A[j + 1L, j] <- 1
  }
  name_mat(A)
}

make_lattice_graph <- function(p) {
  side <- ceiling(sqrt(p))
  coords <- expand.grid(row = seq_len(side), col = seq_len(side))[seq_len(p), ]
  A <- matrix(0, p, p)
  for (i in seq_len(p)) for (j in seq_len(p)) {
    if (i != j) {
      d <- abs(coords$row[i] - coords$row[j]) +
        abs(coords$col[i] - coords$col[j])
      if (d == 1) A[i, j] <- 1
    }
  }
  name_mat(A)
}

make_hub_graph <- function(p) {
  A <- matrix(0, p, p)
  if (p > 1) for (j in 2:p) {
    A[1, j] <- 1
    A[j, 1] <- 1
  }
  name_mat(A)
}

make_random_graph <- function(p, prob = 0.15) {
  A <- matrix(0, p, p)
  if (p > 1) {
    ij <- which(upper.tri(A), arr.ind = TRUE)
    z <- rbinom(nrow(ij), 1, prob)
    A[ij] <- z
    A[cbind(ij[, 2], ij[, 1])] <- z
  }
  name_mat(A)
}

make_graph <- function(p, type = "chain", edge_prob = 0.15) {
  switch(type,
    chain = make_chain_graph(p),
    lattice = make_lattice_graph(p),
    hub = make_hub_graph(p),
    random = make_random_graph(p, edge_prob),
    stop("Unknown graph type: ", type)
  )
}

graph_density <- function(A) {
  p <- nrow(A)
  if (p < 2) return(0)
  sum(A[upper.tri(A)] > 0) / choose(p, 2)
}

make_laplacian <- function(A) {
  A <- as.matrix(A)
  L <- diag(rowSums(A), nrow(A)) - A
  name_mat((L + t(L)) / 2)
}

make_normalized_adjacency <- function(A) {
  A <- as.matrix(A)
  p <- nrow(A)
  At <- A + diag(p)
  deg <- rowSums(At)
  deg[deg < 1e-8] <- 1
  Dm <- diag(1 / sqrt(deg), nrow = p)
  name_mat((Dm %*% At %*% Dm + t(Dm %*% At %*% Dm)) / 2)
}

graph_fourier_basis <- function(A) {
  ee <- eigen(make_laplacian(A), symmetric = TRUE)
  ord <- order(ee$values)
  U <- ee$vectors[, ord, drop = FALSE]
  dimnames(U) <- list(paste0("X", seq_len(nrow(A))),
                      paste0("GF", seq_len(nrow(A))))
  list(U = U, lambda = ee$values[ord])
}

###############################################################################
# 4. GRAPH MISSPECIFICATION
###############################################################################

perturb_graph <- function(A, type = "flip", rate = 0.30, A_alt = NULL) {
  A <- as.matrix(A)
  An <- A
  ut <- which(upper.tri(A), arr.ind = TRUE)
  is_edge <- A[ut] > 0
  e_idx <- which(is_edge)
  n_idx <- which(!is_edge)

  pick <- function(idx, k) {
    if (k <= 0 || !length(idx)) return(integer(0))
    idx[sample.int(length(idx), min(k, length(idx)))]
  }
  setv <- function(M, idx, val) {
    if (!length(idx)) return(M)
    ij <- ut[idx, , drop = FALSE]
    M[ij] <- val
    M[cbind(ij[, 2], ij[, 1])] <- val
    M
  }

  if (type == "flip") {
    idx <- pick(seq_len(nrow(ut)), floor(nrow(ut) * rate))
    An <- setv(An, idx[is_edge[idx]], 0)
    An <- setv(An, idx[!is_edge[idx]], 1)
  } else if (type == "delete") {
    An <- setv(An, pick(e_idx, floor(length(e_idx) * rate)), 0)
  } else if (type == "add") {
    An <- setv(An, pick(n_idx, floor(length(e_idx) * rate)), 1)
  } else if (type == "rewire") {
    k <- floor(length(e_idx) * rate)
    del <- pick(e_idx, k)
    An <- setv(An, del, 0)
    remaining_non <- which(An[ut] <= 0)
    An <- setv(An, pick(remaining_non, length(del)), 1)
  } else if (type == "wrong_topology") {
    if (is.null(A_alt)) stop("A_alt is required for wrong_topology.")
    An <- as.matrix(A_alt)
  } else if (type == "empty") {
    An[,] <- 0
  } else if (type == "noisy_weights") {
    if (length(e_idx)) {
      ij <- ut[e_idx, , drop = FALSE]
      w <- A[ij] * exp(rate * rnorm(length(e_idx)))
      An[ij] <- w
      An[cbind(ij[, 2], ij[, 1])] <- w
    }
  } else stop("Unknown misspecification type: ", type)

  diag(An) <- 0
  name_mat(An)
}

###############################################################################
# 5. GRAPH TRANSFORMS AND FREQUENCY SELECTION
###############################################################################

apply_p_matrix <- function(X, M) {
  d <- dim(X)
  if (ncol(M) != d[3]) stop("Transform dimension does not match X.")
  array(matrix(X, d[1] * d[2], d[3]) %*% M,
        dim = c(d[1], d[2], ncol(M)))
}

make_graph_frequency_data <- function(X, U, keep = NULL) {
  if (!is.null(keep)) U <- U[, keep, drop = FALSE]
  apply_p_matrix(X, U)
}

make_graph_convolution_data <- function(X, A_norm) {
  apply_p_matrix(X, A_norm)
}

select_freq_keep <- function(X_train, U, energy_target = 1) {
  if (energy_target >= 1) return(NULL)
  if (energy_target <= 0 || energy_target > 1)
    stop("energy_target must lie in (0,1].")
  Z <- apply_p_matrix(X_train, U)
  e <- colSums(matrix(Z, ncol = ncol(U))^2)
  if (!is.finite(sum(e)) || sum(e) <= 0) return(seq_len(ncol(U)))
  e <- e / sum(e)
  ord <- order(e, decreasing = TRUE)
  k <- which(cumsum(e[ord]) >= energy_target)[1]
  sort(ord[seq_len(k)])
}

graph_smoothness <- function(x, L) {
  x <- as.numeric(x)
  den <- sum(x^2)
  if (den < 1e-12) return(0)
  as.numeric(crossprod(x, L %*% x)) / den
}

###############################################################################
# 6. FUNCTIONAL-TEMPORAL DATA GENERATION
###############################################################################

simulate_functional_data <- function(N, P, NT, A_graph, scenario = 1,
                                     rho_time = 0.70, unobs_gamma = 0) {
  L <- make_laplacian(A_graph)
  Ugraph <- graph_fourier_basis(A_graph)$U

  # Generate baseline covariates on their population scale. Do not estimate
  # scaling constants using the held-out causal-evaluation observations.
  B <- matrix(rnorm(N * 3), N, 3)
  colnames(B) <- paste0("B", 1:3)
  U_hid <- rnorm(N)

  time_grid <- seq(0, 1, length.out = NT)
  smooth_component <- outer(time_grid, seq_len(P),
    function(t, j) sin(2 * pi * t * (1 + j / P)))

  lat <- array(0, c(N, NT, P))
  lat[, 1, ] <- matrix(rnorm(N * P), N, P)
  for (tt in 2:NT) {
    lat[, tt, ] <- rho_time * lat[, tt - 1, ] +
      sqrt(1 - rho_time^2) * matrix(rnorm(N * P), N, P)
  }

  G <- solve(diag(P) + GRAPH_STRENGTH * L)
  X <- apply_p_matrix(lat, t(G))
  for (tt in seq_len(NT)) {
    X[, tt, ] <- X[, tt, ] +
      0.30 * matrix(smooth_component[tt, ], N, P, byrow = TRUE)
  }
  # Retain the generated scale. Any empirical preprocessing in a real-data
  # application must be estimated on train_idx and then applied to valid/eval.

  X_mean <- apply(X, c(1, 3), mean)
  X_freq <- apply_p_matrix(X, Ugraph)
  freq_avg <- apply(X_freq, c(1, 3), mean)
  kfreq <- min(3, P)
  low_freq <- freq_avg[, seq_len(kfreq), drop = FALSE]
  high_freq <- freq_avg[, (P - kfreq + 1):P, drop = FALSE]

  x1 <- X_mean[, 1]
  x2 <- X_mean[, min(2, P)]
  x3 <- X_mean[, min(3, P)]

  edge_ij <- which(upper.tri(A_graph) & A_graph > 0, arr.ind = TRUE)
  edge_prod <- if (nrow(edge_ij)) {
    rowSums(X_mean[, edge_ij[, 1], drop = FALSE] *
              X_mean[, edge_ij[, 2], drop = FALSE])
  } else rep(0, N)
  edge_scale <- (P - 1) / max(nrow(edge_ij), 1)

  # Observed treatment logit excludes the hidden confounder.
  ts_obs <- 0.35 * B[, 1] - 0.25 * B[, 2] +
    0.40 * x1 + 0.20 * x2
  if (scenario %in% c(2, 4))
    ts_obs <- ts_obs + 0.35 * low_freq[, 1]
  if (scenario == 3)
    ts_obs <- ts_obs + 0.25 * x1 * x2

  ts_full <- ts_obs + unobs_gamma * U_hid
  ts_full <- ts_full - mean(ts_full)
  propensity <- pmin(pmax(plogis(ts_full), MIN_PS), MAX_PS)
  A <- rbinom(N, 1, propensity)

  # Smaller baseline creates meaningful treatment-effect heterogeneity and
  # avoids making nearly every unit's optimal policy treatment=1.
  cate <- 0.15 + 0.30 * sin(x1) + 0.20 * x2
  if (scenario == 1) cate <- cate + 0.10 * B[, 1]
  if (scenario == 2)
    cate <- cate + 0.60 * low_freq[, 1] + 0.35 * low_freq[, 2]
  if (scenario == 3)
    cate <- cate + 0.04 * edge_scale * edge_prod
  if (scenario == 4) {
    cate <- cate + 0.40 * low_freq[, 1] + 0.25 * low_freq[, 2] +
      0.025 * edge_scale * edge_prod
  }

  # Conditional potential-outcome means; used for oracle policy value/regret.
  mu0 <- 0.50 * B[, 1] - 0.30 * B[, 2] +
    0.25 * x1 + 0.20 * x2 + 0.10 * x3 + unobs_gamma * U_hid
  mu1 <- mu0 + cate

  Y0 <- mu0 + rnorm(N)
  Y1 <- mu1 + rnorm(N)
  Y <- A * Y1 + (1 - A) * Y0

  list(X = X, B = B, A = A, Y = Y, Y0 = Y0, Y1 = Y1,
       mu0 = mu0, mu1 = mu1, CATE = cate,
       propensity = propensity, ts_obs = ts_obs,
       X_mean = X_mean, low_freq = low_freq,
       high_freq = high_freq, U = Ugraph, L = L)
}

###############################################################################
# 7. CNN-LSTM AUTOENCODER
###############################################################################

prepare_cnn_input <- function(X) {
  d <- dim(X)
  out <- array(0, c(d[1], d[2], d[3], 1))
  out[, , , 1] <- X
  out
}

build_cnn_lstm <- function(NT, P, latent_dim = LATENT_DIM) {
  input <- layer_input(shape = c(NT, P, 1))
  x <- input |>
    layer_reshape(target_shape = c(NT, P)) |>
    layer_conv_1d(filters = CONV_FILTERS, kernel_size = KERNEL_SIZE,
                  padding = "same", activation = "relu") |>
    layer_batch_normalization() |>
    layer_dropout(rate = DROPOUT) |>
    layer_conv_1d(filters = CONV_FILTERS, kernel_size = KERNEL_SIZE,
                  padding = "same", activation = "relu") |>
    layer_batch_normalization() |>
    layer_lstm(units = latent_dim, return_sequences = FALSE) |>
    layer_dense(units = latent_dim, activation = "relu")
  keras_model(inputs = input, outputs = x)
}

train_representation <- function(X_train, X_valid, seed) {
  try(keras3::clear_session(), silent = TRUE)
  try(tensorflow::tf$random$set_seed(as.integer(seed)), silent = TRUE)

  NT_l <- dim(X_train)[2]
  P_l <- dim(X_train)[3]
  encoder <- build_cnn_lstm(NT_l, P_l)
  decoder <- encoder$output |>
    layer_dense(units = NT_l * P_l, activation = "linear") |>
    layer_reshape(target_shape = c(NT_l, P_l))
  autoencoder <- keras_model(inputs = encoder$input, outputs = decoder)
  autoencoder |> compile(
    optimizer = optimizer_adam(learning_rate = LEARNING_RATE),
    loss = "mse"
  )

  elapsed <- system.time(
    autoencoder |> fit(
      x = prepare_cnn_input(X_train), y = X_train,
      validation_data = list(prepare_cnn_input(X_valid), X_valid),
      epochs = EPOCHS, batch_size = BATCH_SIZE,
      callbacks = list(callback_early_stopping(
        monitor = "val_loss", patience = PATIENCE,
        restore_best_weights = TRUE
      )),
      verbose = 0
    )
  )[["elapsed"]]

  n_params <- tryCatch(as.numeric(count_params(encoder)),
                       error = function(e) NA_real_)
  list(encoder = encoder, seconds = elapsed, n_params = n_params)
}

extract_representation <- function(encoder, X) {
  H <- as.matrix(predict(encoder, prepare_cnn_input(X), verbose = 0))
  H <- matrix(as.numeric(H), nrow = dim(X)[1], ncol = ncol(H))
  colnames(H) <- paste0("H", seq_len(ncol(H)))
  validate_numeric(H, "latent representation")
  H
}

# Return representations only for eval_idx. The encoder never trains on these
# rows, and frequency truncation is selected using representation-training rows.
learn_representations <- function(X, train_idx, valid_idx, eval_idx, A_model,
                                  models = ALL_MODELS, freq_energy = 1,
                                  seed = SEED_BASE) {
  gf_time <- system.time(gf <- graph_fourier_basis(A_model))[["elapsed"]]
  gcn_time <- system.time(
    A_norm <- make_normalized_adjacency(A_model)
  )[["elapsed"]]
  Ugraph <- gf$U

  inputs <- list()
  prep_time <- list()
  if ("CNN-LSTM" %in% models) {
    inputs[["CNN-LSTM"]] <- X
    prep_time[["CNN-LSTM"]] <- 0
  }
  if ("GF-CNN-LSTM" %in% models) {
    keep <- select_freq_keep(X[train_idx, , , drop = FALSE],
                             Ugraph, freq_energy)
    inputs[["GF-CNN-LSTM"]] <- make_graph_frequency_data(X, Ugraph, keep)
    prep_time[["GF-CNN-LSTM"]] <- gf_time
  }
  if ("GCN-CNN-LSTM" %in% models) {
    inputs[["GCN-CNN-LSTM"]] <- make_graph_convolution_data(X, A_norm)
    prep_time[["GCN-CNN-LSTM"]] <- gcn_time
  }

  H <- list()
  diagnostics <- list()
  for (mi in seq_along(inputs)) {
    m <- names(inputs)[mi]
    Z <- inputs[[m]]
    # Same initialization seed across methods for a paired comparison.
    fit <- train_representation(
      Z[train_idx, , , drop = FALSE],
      Z[valid_idx, , , drop = FALSE],
      seed = seed + 10000
    )
    H[[m]] <- extract_representation(
      fit$encoder, Z[eval_idx, , , drop = FALSE]
    )
    diagnostics[[m]] <- data.frame(
      model = m,
      train_seconds = fit$seconds,
      n_params = fit$n_params,
      input_mb = as.numeric(object.size(Z[train_idx, , , drop = FALSE])) / 1024^2,
      n_input_features = dim(Z)[3],
      graph_prep_seconds = prep_time[[m]]
    )
    rm(fit)
    try(keras3::clear_session(), silent = TRUE)
  }
  list(H = H, diag = bind_rows(diagnostics))
}

###############################################################################
# 8. CROSS-FITTED CAUSAL NUISANCE ESTIMATION
###############################################################################

make_stratified_folds <- function(A, K, seed) {
  if (K < 2 || K > length(A)) stop("Invalid number of folds.")
  if (length(unique(A)) != 2) stop("Both treatment groups must be observed.")
  set.seed(seed)
  folds <- integer(length(A))
  for (a in c(0, 1)) {
    ii <- which(A == a)
    if (length(ii) < K) {
      stop("Each treatment group must have at least K observations; group ",
           a, " has ", length(ii), ", K=", K, ".")
    }
    folds[ii] <- sample(rep(seq_len(K), length.out = length(ii)))
  }
  folds
}

fit_propensity <- function(W, A, seed) {
  d <- as.data.frame(W)
  colnames(d) <- paste0("W", seq_len(ncol(d)))
  d$A <- factor(as.integer(A), levels = c(0, 1))
  if (any(table(d$A) == 0))
    stop("Training fold does not contain both treatment groups.")
  ranger(A ~ ., data = d, probability = TRUE, num.trees = N_TREES,
         min.node.size = MIN_NODE, seed = seed)
}

predict_propensity <- function(fit, W) {
  d <- as.data.frame(W)
  colnames(d) <- paste0("W", seq_len(ncol(d)))
  p <- predict(fit, data = d)$predictions[, "1"]
  as.numeric(p)
}

fit_outcome <- function(W, A, Y, seed) {
  d <- as.data.frame(W)
  colnames(d) <- paste0("W", seq_len(ncol(W)))
  d$Y <- as.numeric(Y)
  d$A <- as.integer(A)
  d0 <- d[d$A == 0, setdiff(names(d), "A"), drop = FALSE]
  d1 <- d[d$A == 1, setdiff(names(d), "A"), drop = FALSE]
  if (nrow(d0) < 20 || nrow(d1) < 20) {
    stop("Insufficient treatment observations in training fold: n0=",
         nrow(d0), ", n1=", nrow(d1))
  }
  list(
    fit0 = ranger(Y ~ ., data = d0, num.trees = N_TREES,
                  min.node.size = MIN_NODE, seed = seed + 1),
    fit1 = ranger(Y ~ ., data = d1, num.trees = N_TREES,
                  min.node.size = MIN_NODE, seed = seed + 2)
  )
}

predict_outcome <- function(fits, W) {
  d <- as.data.frame(W)
  colnames(d) <- paste0("W", seq_len(ncol(W)))
  list(
    m0 = as.numeric(predict(fits$fit0, data = d)$predictions),
    m1 = as.numeric(predict(fits$fit1, data = d)$predictions)
  )
}

crossfit_nuisance <- function(W, A, Y, K = K_MAIN, seed = SEED_BASE) {
  W <- as.matrix(W)
  A <- as.integer(A)
  Y <- as.numeric(Y)
  n <- nrow(W)
  if (length(A) != n || length(Y) != n) stop("W, A and Y sizes differ.")
  if (any(!is.finite(W))) stop("W contains non-finite values.")
  folds <- make_stratified_folds(A, K, seed)

  ps_raw <- m0 <- m1 <- rep(NA_real_, n)
  for (k in seq_len(K)) {
    tr <- which(folds != k)
    te <- which(folds == k)
    pf <- fit_propensity(W[tr, , drop = FALSE], A[tr], seed + k)
    ps_raw[te] <- predict_propensity(pf, W[te, , drop = FALSE])
    of <- fit_outcome(W[tr, , drop = FALSE], A[tr], Y[tr],
                      seed + 100L * k)
    pr <- predict_outcome(of, W[te, , drop = FALSE])
    m0[te] <- pr$m0
    m1[te] <- pr$m1
  }

  validate_numeric(ps_raw, "raw propensity predictions")
  validate_numeric(m0, "cross-fitted m0")
  validate_numeric(m1, "cross-fitted m1")
  # Clipping is used only in the score calculations. Keep ps_raw unchanged
  # for diagnostics so clipping cannot conceal poor overlap.
  ps_score <- pmin(pmax(ps_raw, MIN_PS), MAX_PS)

  list(ps_raw = ps_raw, ps_score = ps_score, m0 = m0, m1 = m1,
       folds = folds)
}

###############################################################################
# 9. AIPW SCORES, OVERLAP DIAGNOSTICS AND EVALUATION
###############################################################################

dr_score <- function(A, Y, ps, m0, m1) {
  m1 - m0 + A * (Y - m1) / ps -
    (1 - A) * (Y - m0) / (1 - ps)
}

dr_policy_value <- function(A, Y, ps, m0, m1, pi) {
  mean(pi * m1 + (1 - pi) * m0 +
         pi * A * (Y - m1) / ps -
         (1 - pi) * (1 - A) * (Y - m0) / (1 - ps))
}

overlap_diagnostics <- function(ps_raw, A) {
  p0 <- ps_raw[A == 0]
  p1 <- ps_raw[A == 1]
  lo <- max(min(p0), min(p1))
  hi <- min(max(p0), max(p1))
  data.frame(
    n0 = sum(A == 0),
    n1 = sum(A == 1),
    ps_raw_min = min(ps_raw),
    ps_raw_max = max(ps_raw),
    ps_raw_mean = mean(ps_raw),
    ps_outside_05_95 = mean(ps_raw < OVERLAP_DIAGNOSTIC_LO |
                              ps_raw > OVERLAP_DIAGNOSTIC_HI),
    ps_min_a0 = min(p0),
    ps_max_a0 = max(p0),
    ps_min_a1 = min(p1),
    ps_max_a1 = max(p1),
    common_support_lower = lo,
    common_support_upper = hi,
    common_support_nonempty = as.integer(lo <= hi)
  )
}

evaluate_fit <- function(nu, A, Y, truth = NULL) {
  sc <- dr_score(A, Y, nu$ps_score, nu$m0, nu$m1)
  ate <- mean(sc)
  se <- sd(sc) / sqrt(length(sc))
  cate_hat <- nu$m1 - nu$m0
  pol <- as.integer(cate_hat > 0)

  out <- data.frame(
    ate = ate,
    ate_se = se,
    ci_lo = ate - 1.96 * se,
    ci_hi = ate + 1.96 * se,
    ci_width = 2 * 1.96 * se,
    policy_value_dr = dr_policy_value(
      A, Y, nu$ps_score, nu$m0, nu$m1, pol
    ),
    treatment_rate = mean(pol),
    ps_clipped_share = mean(nu$ps_raw < MIN_PS | nu$ps_raw > MAX_PS)
  )
  out <- cbind(out, overlap_diagnostics(nu$ps_raw, A))

  if (!is.null(truth)) {
    true_ate <- mean(truth$cate)
    optimal_policy <- as.integer(truth$cate > 0)
    # Use conditional means, not noisy realized Y(0),Y(1), to evaluate the
    # expected value of a policy. This makes regret nonnegative by definition.
    value_hat <- mean(pol * truth$mu1 + (1 - pol) * truth$mu0)
    value_opt <- mean(optimal_policy * truth$mu1 +
                        (1 - optimal_policy) * truth$mu0)

    out$true_ate <- true_ate
    out$bias <- ate - true_ate
    out$abs_bias <- abs(ate - true_ate)
    out$ci_cover <- as.numeric(out$ci_lo <= true_ate &&
                                 true_ate <= out$ci_hi)
    out$pehe <- sqrt(mean((cate_hat - truth$cate)^2))
    out$cate_cor <- if (sd(cate_hat) < 1e-10 ||
                         sd(truth$cate) < 1e-10) NA_real_ else
      cor(cate_hat, truth$cate)
    out$policy_value_oracle <- value_hat
    out$optimal_policy_value <- value_opt
    out$policy_regret <- max(0, value_opt - value_hat)
    out$policy_accuracy <- mean(pol == optimal_policy)
  }
  out
}

conf_r2 <- function(W, target, seed = SEED_BASE) {
  d <- as.data.frame(W)
  colnames(d) <- paste0("W", seq_len(ncol(W)))
  d$target <- as.numeric(target)
  fit <- ranger(target ~ ., data = d, num.trees = 100,
                seed = seed, respect.unordered.factors = "order")
  as.numeric(fit$r.squared)
}

###############################################################################
# 10. STUDY DESIGN
###############################################################################

make_cfg <- function(study, label, dgp, graph_type = "chain",
                     edge_prob = 0.15, misspec_type = "none",
                     misspec_rate = NA_real_, freq_energy = 1,
                     unobs_gamma = 0,
                     models = paste(ALL_MODELS, collapse = ";"),
                     k_grid = as.character(K_MAIN), n_rep = N_REP_ABL) {
  data.frame(
    study = study, label = label, dgp = dgp, graph_type = graph_type,
    edge_prob = edge_prob, misspec_type = misspec_type,
    misspec_rate = misspec_rate, freq_energy = freq_energy,
    unobs_gamma = unobs_gamma, models = models, k_grid = k_grid,
    n_rep = n_rep, stringsAsFactors = FALSE
  )
}

scenario_labels <- c(
  "No graph-specific causal signal",
  "Graph-frequency causal signal",
  "Local graph causal signal",
  "Mixed graph signal",
  "Graph misspecification"
)

cfgs <- list()
add_cfg <- function(x) cfgs[[length(cfgs) + 1L]] <<- x

if (RUN_MAIN) {
  for (s in 1:5) {
    add_cfg(make_cfg(
      "main", scenario_labels[s], dgp = if (s == 5) 2 else s,
      misspec_type = if (s == 5) "flip" else "none",
      misspec_rate = if (s == 5) 0.30 else NA_real_,
      k_grid = paste(K_GRID, collapse = ";"), n_rep = N_REP
    ))
  }
}

if (RUN_SPARSITY) {
  for (pr in c(0.05, 0.10, 0.20, 0.40)) {
    add_cfg(make_cfg("sparsity", sprintf("random p=%.2f", pr),
                     dgp = 4, graph_type = "random", edge_prob = pr))
  }
  for (g in c("chain", "hub", "lattice")) {
    add_cfg(make_cfg("sparsity", g, dgp = 4, graph_type = g))
  }
}

if (RUN_MISSPEC) {
  for (ty in c("flip", "delete", "add", "rewire")) {
    for (rt in c(0.20, 0.50)) {
      add_cfg(make_cfg("misspec", sprintf("%s %.0f%%", ty, 100 * rt),
                       dgp = 4, misspec_type = ty, misspec_rate = rt))
    }
  }
  add_cfg(make_cfg("misspec", "wrong topology (lattice)", dgp = 4,
                   misspec_type = "wrong_topology"))
  add_cfg(make_cfg("misspec", "empty graph", dgp = 4,
                   misspec_type = "empty"))
  add_cfg(make_cfg("misspec", "noisy weights (sd=1)", dgp = 4,
                   misspec_type = "noisy_weights", misspec_rate = 1))
}

if (RUN_FREQ_TRUNC) {
  for (d in c(2, 4)) for (e in c(1, 0.95, 0.80, 0.60)) {
    add_cfg(make_cfg("freq_trunc",
                     sprintf("DGP%d energy>=%.2f", d, e),
                     dgp = d, freq_energy = e,
                     models = "GF-CNN-LSTM"))
  }
}

if (RUN_UNOBSERVED) {
  for (g in c(0, 0.5, 1.0)) {
    add_cfg(make_cfg("unobserved", sprintf("gamma=%.1f", g),
                     dgp = 2, unobs_gamma = g))
  }
}

cfg_table <- bind_rows(cfgs)
if (!nrow(cfg_table)) stop("No studies selected.")
cfg_table$config_id <- seq_len(nrow(cfg_table))
write.csv(cfg_table, file.path(OUTPUT_DIR, "study_design_table.csv"),
          row.names = FALSE)

###############################################################################
# 11. SINGLE REPLICATION
###############################################################################

run_one <- function(cfg, rep_id) {
  cfg <- as.list(cfg[1, , drop = FALSE])
  seed <- SEED_BASE + rep_id + cfg$dgp * 1000
  set.seed(seed)
  try(tensorflow::tf$random$set_seed(as.integer(seed)), silent = TRUE)

  # Paired configurations sharing DGP and graph_type share the same data seed.
  A_true <- make_graph(P, cfg$graph_type, cfg$edge_prob)
  sim <- simulate_functional_data(
    N, P, NT, A_true, cfg$dgp, RHO_TIME, cfg$unobs_gamma
  )

  set.seed(seed + 777)
  A_model <- A_true
  if (cfg$misspec_type != "none") {
    alt_type <- if (cfg$graph_type == "lattice") "chain" else "lattice"
    A_alt <- make_graph(P, alt_type)
    A_model <- perturb_graph(A_true, cfg$misspec_type,
                             cfg$misspec_rate, A_alt)
  }

  idx <- split_sample(N, seed + 1)
  models <- strsplit(cfg$models, ";", fixed = TRUE)[[1]]
  ks <- as.integer(strsplit(cfg$k_grid, ";", fixed = TRUE)[[1]])

  reps <- learn_representations(
    sim$X, idx$train, idx$valid, idx$eval, A_model,
    models = models, freq_energy = cfg$freq_energy, seed = seed
  )

  # All causal estimation and evaluation are restricted to the held-out
  # causal-evaluation sample.
  ii <- idx$eval
  A_eval <- sim$A[ii]
  Y_eval <- sim$Y[ii]
  B_eval <- sim$B[ii, , drop = FALSE]
  truth <- list(
    cate = sim$CATE[ii],
    mu0 = sim$mu0[ii],
    mu1 = sim$mu1[ii]
  )
  W_oracle <- cbind(B_eval, sim$X_mean[ii, , drop = FALSE],
                    sim$low_freq[ii, , drop = FALSE])
  r2_oracle <- conf_r2(W_oracle, sim$ts_obs[ii], seed + 800)
  L_model <- make_laplacian(A_model)
  smooth <- mean(apply(sim$X_mean[ii, , drop = FALSE], 1,
                       graph_smoothness, L = L_model))

  rows <- list()
  for (m in names(reps$H)) {
    W <- cbind(B_eval, reps$H[[m]])
    r2 <- conf_r2(W, sim$ts_obs[ii], seed + 900)
    dg <- reps$diag[reps$diag$model == m, , drop = FALSE]
    dg$model <- NULL

    for (K in ks) {
      nu <- crossfit_nuisance(
        W, A_eval, Y_eval, K = K, seed = seed + 100 * K
      )
      ev <- evaluate_fit(nu, A_eval, Y_eval, truth)
      rows[[length(rows) + 1L]] <- cbind(
        cfg,
        data.frame(
          rep = rep_id, model = m, K = K,
          n_representation_train = length(idx$train),
          n_representation_valid = length(idx$valid),
          n_causal_eval = length(idx$eval),
          graph_density_true = graph_density(A_true),
          graph_density_model = graph_density(A_model),
          graph_smoothness = smooth,
          conf_r2 = r2, conf_r2_oracle = r2_oracle
        ),
        ev, dg
      )
    }
  }
  out <- bind_rows(rows)
  rownames(out) <- NULL
  out
}

###############################################################################
# 12. DEBUG TEST
###############################################################################

cat("\nRUNNING SINGLE-REPLICATION DEBUG TEST\n")
dbg <- tryCatch(run_one(cfg_table[1, , drop = FALSE], 1),
                error = function(e) {
                  cat("DEBUG TEST FAILED:", conditionMessage(e), "\n")
                  NULL
                })
if (is.null(dbg)) stop("Single-replication test failed; fix before full run.")
cat("Single-replication test PASSED.\n")

###############################################################################
# 13. RUN ALL STUDIES WITH CHECKPOINTS
###############################################################################

all_results <- list()
for (ci in seq_len(nrow(cfg_table))) {
  cfg <- cfg_table[ci, , drop = FALSE]
  cat(sprintf("\n[%d/%d] study=%s | %s | %d reps\n",
              ci, nrow(cfg_table), cfg$study, cfg$label, cfg$n_rep))
  for (r in seq_len(cfg$n_rep)) {
    res <- tryCatch(
      run_one(cfg, r),
      error = function(e) {
        message("Replication failed: config ", ci, " rep ", r,
                " | ", conditionMessage(e))
        NULL
      }
    )
    if (!is.null(res)) all_results[[length(all_results) + 1L]] <- res
    invisible(gc())
  }
  if (length(all_results)) {
    write.csv(bind_rows(all_results),
              file.path(OUTPUT_DIR, "raw_results_checkpoint.csv"),
              row.names = FALSE)
  }
}

if (!length(all_results)) stop("FATAL: no successful replications.")
results <- bind_rows(all_results)
rownames(results) <- NULL
write.csv(results, file.path(OUTPUT_DIR, "raw_results.csv"),
          row.names = FALSE)

success_counts <- results |>
  distinct(config_id, rep) |>
  count(config_id, name = "successful_reps") |>
  left_join(cfg_table |> select(config_id, study, label, n_rep),
            by = "config_id")
write.csv(success_counts, file.path(OUTPUT_DIR, "successful_replications.csv"),
          row.names = FALSE)
cat("\nSuccessful configuration-replication pairs:", nrow(distinct(
  results, config_id, rep)), "\n")

###############################################################################
# 14. SUMMARIES: SD, MONTE CARLO SE AND 95% CI
###############################################################################

GROUP_VARS <- c("study", "label", "dgp", "graph_type", "edge_prob",
                "misspec_type", "misspec_rate", "freq_energy",
                "unobs_gamma", "K", "model")

METRICS <- c(
  "ate", "bias", "abs_bias", "ate_se", "ci_cover", "ci_width", "pehe",
  "cate_cor", "policy_value_oracle", "policy_value_dr",
  "optimal_policy_value", "policy_regret", "policy_accuracy",
  "treatment_rate", "ps_clipped_share", "ps_raw_min", "ps_raw_max",
  "ps_raw_mean", "ps_outside_05_95", "common_support_lower",
  "common_support_upper", "common_support_nonempty", "conf_r2",
  "conf_r2_oracle", "graph_density_model", "train_seconds", "n_params",
  "input_mb", "n_input_features", "graph_prep_seconds"
)

summary_long <- results |>
  pivot_longer(cols = any_of(METRICS),
               names_to = "metric", values_to = "value") |>
  group_by(across(all_of(c(GROUP_VARS, "metric")))) |>
  summarise(
    n = sum(is.finite(value)),
    mean = if (all(!is.finite(value))) NA_real_ else
      mean(value, na.rm = TRUE),
    sd = if (sum(is.finite(value)) < 2) NA_real_ else
      sd(value, na.rm = TRUE),
    .groups = "drop"
  ) |>
  mutate(
    mc_se = sd / sqrt(pmax(n, 1)),
    ci_lo = mean - qt(0.975, pmax(n - 1, 1)) * mc_se,
    ci_hi = mean + qt(0.975, pmax(n - 1, 1)) * mc_se
  )
write.csv(summary_long, file.path(OUTPUT_DIR, "summary_long.csv"),
          row.names = FALSE)

rmse_tbl <- results |>
  group_by(across(all_of(GROUP_VARS))) |>
  summarise(
    n = n(),
    ATE_RMSE = sqrt(mean(bias^2, na.rm = TRUE)),
    Policy_Regret_RMSE = sqrt(mean(policy_regret^2, na.rm = TRUE)),
    .groups = "drop"
  )
write.csv(rmse_tbl, file.path(OUTPUT_DIR, "rmse_table.csv"),
          row.names = FALSE)

report_metrics <- c("abs_bias", "ci_cover", "pehe", "cate_cor",
                    "policy_value_oracle", "optimal_policy_value",
                    "policy_regret", "policy_accuracy")
main_table <- summary_long |>
  filter(study == "main", K == K_MAIN, metric %in% report_metrics) |>
  mutate(txt = ifelse(is.finite(mean),
                      sprintf("%.3f (%.3f)", mean, sd), NA_character_)) |>
  select(label, model, metric, txt) |>
  pivot_wider(names_from = metric, values_from = txt) |>
  arrange(match(label, scenario_labels), match(model, ALL_MODELS))
write.csv(main_table, file.path(OUTPUT_DIR, "table_main_mean_sd.csv"),
          row.names = FALSE)

cost_table <- results |>
  filter(study == "main", K == K_MAIN) |>
  group_by(model) |>
  summarise(
    train_seconds_mean = mean(train_seconds, na.rm = TRUE),
    train_seconds_sd = sd(train_seconds, na.rm = TRUE),
    graph_prep_seconds = mean(graph_prep_seconds, na.rm = TRUE),
    n_params = mean(n_params, na.rm = TRUE),
    input_mb = mean(input_mb, na.rm = TRUE),
    n_input_features = mean(n_input_features, na.rm = TRUE),
    .groups = "drop"
  )
write.csv(cost_table, file.path(OUTPUT_DIR, "table_computational_cost.csv"),
          row.names = FALSE)

###############################################################################
# 15. PAIRED WILCOXON TESTS WITH HOLM ADJUSTMENT
###############################################################################

paired_tests <- function(df, metrics,
                         group_vars = setdiff(GROUP_VARS, "model")) {
  keys <- distinct(df, across(all_of(group_vars)))
  rows <- list()
  for (i in seq_len(nrow(keys))) {
    sub <- semi_join(df, keys[i, , drop = FALSE], by = group_vars)
    mods <- unique(sub$model)
    if (length(mods) < 2) next
    for (pr in combn(mods, 2, simplify = FALSE)) {
      for (met in metrics) {
        a <- sub[sub$model == pr[1], , drop = FALSE]
        b <- sub[sub$model == pr[2], , drop = FALSE]
        common_rep <- intersect(a$rep, b$rep)
        x <- a[[met]][match(common_rep, a$rep)]
        y <- b[[met]][match(common_rep, b$rep)]
        ok <- is.finite(x) & is.finite(y)
        if (sum(ok) < 5) next
        dd <- x[ok] - y[ok]
        pv <- tryCatch(
          wilcox.test(x[ok], y[ok], paired = TRUE,
                      exact = FALSE)$p.value,
          error = function(e) NA_real_
        )
        rows[[length(rows) + 1L]] <- cbind(
          keys[i, , drop = FALSE],
          data.frame(
            metric = met, model_a = pr[1], model_b = pr[2],
            n_pairs = sum(ok), mean_diff_a_minus_b = mean(dd),
            cohens_dz = if (sd(dd) > 0) mean(dd) / sd(dd) else NA_real_,
            p_value = pv
          )
        )
      }
    }
  }
  if (!length(rows)) return(NULL)
  bind_rows(rows) |>
    group_by(across(all_of(c(group_vars, "metric")))) |>
    mutate(p_holm = p.adjust(p_value, method = "holm")) |>
    ungroup()
}

test_df <- results |> filter(K == K_MAIN)
tests <- paired_tests(test_df,
                      c("pehe", "cate_cor", "abs_bias", "policy_regret"))
if (!is.null(tests)) {
  write.csv(tests, file.path(OUTPUT_DIR, "paired_tests.csv"),
            row.names = FALSE)
}

###############################################################################
# 16. FIGURES
###############################################################################

publication_theme <- theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
    axis.title = element_text(face = "bold"),
    axis.text.x = element_text(size = 9, angle = 30, hjust = 1),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    strip.text = element_text(face = "bold", size = 10),
    panel.grid.minor = element_blank()
  )

plot_study <- function(study_name, xvar, met, ylab, file, facet = NULL,
                       kfilter = K_MAIN, width = 12, height = 5.5) {
  d <- summary_long |>
    filter(study == study_name, metric == met)
  if (!is.null(kfilter)) d <- d |> filter(K == kfilter)
  if (!nrow(d)) return(invisible(NULL))
  if (!xvar %in% names(d)) stop("Unknown x variable in plot_study: ", xvar)

  xvals <- unique(d[[xvar]])
  if (is.numeric(d[[xvar]])) xvals <- sort(xvals)
  d$xf <- factor(d[[xvar]], levels = xvals)

  p <- ggplot(d, aes(x = xf, y = mean, colour = model, shape = model)) +
    geom_pointrange(aes(ymin = ci_lo, ymax = ci_hi),
                    position = position_dodge(width = 0.5),
                    na.rm = TRUE) +
    labs(title = ylab, x = NULL, y = ylab) +
    publication_theme

  if (!is.null(facet)) {
    p <- p + facet_wrap(as.formula(paste("~", facet)), scales = "free_x")
  }
  ggsave(file.path(FIGURE_DIR, paste0(file, ".png")),
         p, width = width, height = height, dpi = 300)
  ggsave(file.path(FIGURE_DIR, paste0(file, ".pdf")),
         p, width = width, height = height)
  invisible(p)
}

plot_study("main", "model", "abs_bias", "Absolute ATE bias",
           "Fig1_abs_bias", "label")
plot_study("main", "model", "ci_cover", "95% CI coverage of ATE",
           "Fig2_ci_coverage", "label")
plot_study("main", "model", "pehe", "PEHE", "Fig3_pehe", "label")
plot_study("main", "model", "cate_cor", "CATE correlation",
           "Fig4_cate_cor", "label")
plot_study("main", "model", "policy_regret", "Policy regret (oracle)",
           "Fig5_policy_regret", "label")
plot_study("main", "model", "policy_accuracy", "Agreement with optimal policy",
           "Fig6_policy_accuracy", "label")
plot_study("main", "K", "pehe", "PEHE vs number of cross-fitting folds K",
           "FigS1_K_pehe", "label", kfilter = NULL)
plot_study("main", "K", "abs_bias", "Absolute ATE bias vs K",
           "FigS2_K_abs_bias", "label", kfilter = NULL)
plot_study("sparsity", "label", "pehe", "PEHE across graph sparsity",
           "FigS3_sparsity_pehe")
plot_study("sparsity", "label", "policy_regret",
           "Policy regret across graph sparsity", "FigS4_sparsity_regret")
plot_study("misspec", "label", "pehe", "PEHE under graph misspecification",
           "FigS5_misspec_pehe", width = 14)
plot_study("misspec", "label", "abs_bias", "ATE bias under graph misspecification",
           "FigS6_misspec_bias", width = 14)
plot_study("freq_trunc", "freq_energy", "pehe",
           "PEHE vs retained frequency energy", "FigS7_freq_trunc_pehe", "dgp")
plot_study("freq_trunc", "freq_energy", "n_input_features",
           "Retained graph frequencies", "FigS8_freq_trunc_k", "dgp")
plot_study("unobserved", "unobs_gamma", "abs_bias",
           "ATE bias vs unmeasured-confounding strength", "FigS9_unobs_bias")
plot_study("unobserved", "unobs_gamma", "ci_cover",
           "CI coverage vs unmeasured-confounding strength",
           "FigS10_unobs_coverage")
plot_study("main", "model", "conf_r2",
           "Confounder retention (OOB R2 of observed treatment logit)",
           "FigS11_confounder_retention", "label")

###############################################################################
# 17. REPRODUCIBILITY ARTEFACTS
###############################################################################

config_df <- data.frame(
  parameter = c(
    "SEED_BASE", "N", "P", "NT", "N_REP_main", "N_REP_ablation",
    "REP_TRAIN_PROP", "REP_VALID_PROP", "CAUSAL_EVAL_PROP",
    "EPOCHS", "BATCH_SIZE", "LEARNING_RATE", "LATENT_DIM",
    "CONV_FILTERS", "KERNEL_SIZE", "DROPOUT", "EARLY_STOP_PATIENCE",
    "RHO_TIME", "GRAPH_STRENGTH", "MIN_PS", "MAX_PS",
    "K_MAIN", "K_GRID", "N_TREES", "MIN_NODE_SIZE"
  ),
  value = c(
    SEED_BASE, N, P, NT, N_REP, N_REP_ABL,
    REP_TRAIN_PROP, REP_VALID_PROP, CAUSAL_EVAL_PROP,
    EPOCHS, BATCH_SIZE, LEARNING_RATE, LATENT_DIM,
    CONV_FILTERS, KERNEL_SIZE, DROPOUT, PATIENCE,
    RHO_TIME, GRAPH_STRENGTH, MIN_PS, MAX_PS,
    K_MAIN, paste(K_GRID, collapse = ","), N_TREES, MIN_NODE
  )
)
write.csv(config_df, file.path(OUTPUT_DIR, "run_configuration.csv"),
          row.names = FALSE)

spec_lines <- c(
  "REPRESENTATION LEARNING",
  "Objective: unsupervised MSE reconstruction; A and Y are not encoder inputs.",
  "Disjoint split: 50% representation training, 10% validation, 40% causal evaluation.",
  "Encoder: Conv1D(32,3,relu)-BN-Dropout(0.1)-Conv1D(32,3,relu)-BN-LSTM(32)-Dense(32,relu).",
  "Adam lr=0.001; batch=32; maximum 40 epochs; early stopping patience=7.",
  "CNN-LSTM uses raw X; GF-CNN-LSTM uses U'X; GCN-CNN-LSTM uses normalized adjacency times X.",
  "",
  "CAUSAL STAGE",
  "W = [B1..B3, H1..H32], evaluated only in the independent causal-evaluation set.",
  "Propensity: ranger probability forest; outcomes: separate ranger forests by treatment.",
  "Stratified K-fold cross-fitting; K=5 headline and K in {2,5,10} sensitivity.",
  "AIPW ATE with influence-function standard error and normal 95% interval.",
  "Raw propensity values are retained for overlap diagnostics; clipping is numerical only.",
  "",
  "DATA GENERATING PROCESS",
  "N=1000, P=20, NT=30. Latent AR(1) process with rho=0.70.",
  "X_it=(I+0.5L)^(-1) z_it + 0.3 sin(2 pi t(1+j/P)); variables standardized.",
  "B is a standardized three-dimensional Gaussian baseline vector.",
  "Treatment logit: 0.35 B1 - 0.25 B2 + 0.40 xbar1 + 0.20 xbar2;",
  "add 0.35 gf1 for scenarios 2 and 4; add 0.25 xbar1*xbar2 for scenario 3;",
  "add gamma U for hidden-confounding study; propensity is generated by logistic link.",
  "CATE baseline: 0.15 + 0.30 sin(xbar1) + 0.20 xbar2, plus scenario-specific terms.",
  "mu0=0.5B1-0.3B2+0.25xbar1+0.2xbar2+0.1xbar3+gamma U; mu1=mu0+CATE.",
  "Y(0)=mu0+epsilon0; Y(1)=mu1+epsilon1; observed Y=A*Y(1)+(1-A)*Y(0).",
  "Scenario 5 shares scenario-2 data generation but supplies a perturbed graph to models.",
  "",
  "POLICY EVALUATION",
  "Estimated policy is 1{CATE_hat>0}. Oracle expected value uses conditional means mu0 and mu1.",
  "Regret is optimal conditional-mean value minus estimated-policy conditional-mean value.",
  "The CATE baseline change from 1.00 to 0.15 must also be reflected in the manuscript.",
  "",
  "LIMITATIONS",
  "Cross-fitting and sample separation do not by themselves establish exchangeability or positivity.",
  "Coverage must be assessed over substantially more replications than a small pilot study."
)
writeLines(spec_lines,
           file.path(OUTPUT_DIR, "model_and_dgp_specification.txt"))
writeLines(capture.output(sessionInfo()),
           file.path(OUTPUT_DIR, "sessionInfo.txt"))

cat("\n================ MAIN RESULTS (mean (SD), K =", K_MAIN,
    ") ================\n")
print(as.data.frame(main_table), row.names = FALSE)
cat("\nOutputs written to:", normalizePath(OUTPUT_DIR), "\n")

###############################################################################
# 18. FINANCIAL APPLICATION TEMPLATE (DISABLED BY DEFAULT)
###############################################################################
# This template deliberately fails closed. It is not enough to pass a matrix
# of returns: define a single binary intervention, a single observed outcome,
# and strictly pre-treatment covariates. Different asset returns are not the
# two potential outcomes for the same unit merely because they are observed
# over the same period.
#
# Required FIN fields:
#   X: n x time x p functional array, feature names in dimnames(X)[[3]]
#   B: optional n x q pre-treatment baseline matrix
#   A: binary treatment
#   Y: one observed outcome per unit under assigned treatment
#   R_train: training-period series used only to estimate graph structure
#   train_idx, valid_idx, eval_idx: disjoint row indices
#   assignment_is_deterministic: must be FALSE (and substantively audited)
#   treatment_definition, outcome_definition, estimand_definition: nonempty
#
# Excluded from X, B and graph inputs: A, Y, Y1, p_TLT_QQQ, identifiers.
# These name checks are safeguards, not a substitute for substantive review.

build_correlation_graph <- function(R_train, threshold) {
  R_train <- as.matrix(R_train)
  if (ncol(R_train) < 2) stop("R_train needs at least two series.")
  C <- abs(cor(R_train, use = "pairwise.complete.obs"))
  C[!is.finite(C)] <- 0
  A <- (C >= threshold) * 1
  diag(A) <- 0
  name_mat(A)
}

n_components <- function(A) {
  p <- nrow(A)
  seen <- rep(FALSE, p)
  count <- 0L
  for (v in seq_len(p)) {
    if (!seen[v]) {
      count <- count + 1L
      queue <- v
      seen[v] <- TRUE
      while (length(queue)) {
        u <- queue[1]
        queue <- queue[-1]
        nb <- which(A[u, ] > 0 & !seen)
        if (length(nb)) {
          seen[nb] <- TRUE
          queue <- c(queue, nb)
        }
      }
    }
  }
  count
}

validate_financial_data <- function(FIN) {
  required <- c("X", "A", "Y", "R_train", "train_idx", "valid_idx",
                "eval_idx", "assignment_is_deterministic",
                "treatment_definition", "outcome_definition",
                "estimand_definition")
  missing <- setdiff(required, names(FIN))
  if (length(missing))
    stop("FIN is missing required fields: ", paste(missing, collapse = ", "))
  if (length(dim(FIN$X)) != 3)
    stop("FIN$X must be an n x time x p array.")
  n <- dim(FIN$X)[1]
  p <- dim(FIN$X)[3]
  if (length(FIN$A) != n || length(FIN$Y) != n)
    stop("FIN$A and FIN$Y must each have length nrow(FIN$X).")
  if (!all(FIN$A %in% c(0, 1)) || length(unique(FIN$A)) != 2)
    stop("FIN$A must contain both binary treatment levels.")
  if (isTRUE(FIN$assignment_is_deterministic))
    stop("Deterministic treatment assignment is incompatible with the intended overlap analysis.")
  for (nm in c("treatment_definition", "outcome_definition",
               "estimand_definition")) {
    if (!is.character(FIN[[nm]]) || length(FIN[[nm]]) != 1 ||
        !nzchar(trimws(FIN[[nm]])))
      stop("FIN$", nm, " must be a nonempty, explicit definition.")
  }
  feature_names <- dimnames(FIN$X)[[3]]
  if (is.null(feature_names) || length(feature_names) != p ||
      any(!nzchar(feature_names)))
    stop("FIN$X must have nonempty feature names in dimnames(X)[[3]].")

  forbidden <- c("a", "treatment", "y", "y1", "outcome",
                 "p_tlt_qqq", "id", "observation_id", "obs_id")
  check_names <- function(nms, object_name) {
    if (is.null(nms)) return(invisible(TRUE))
    bad <- nms[tolower(nms) %in% forbidden]
    if (length(bad))
      stop("Forbidden post-treatment/outcome/identifier columns in ",
           object_name, ": ", paste(bad, collapse = ", "))
    invisible(TRUE)
  }
  check_names(feature_names, "FIN$X")
  if (!is.null(FIN$B)) {
    if (nrow(as.matrix(FIN$B)) != n)
      stop("FIN$B must have n rows.")
    check_names(colnames(FIN$B), "FIN$B")
  }
  if (is.null(colnames(as.matrix(FIN$R_train))))
    stop("FIN$R_train must have named pre-treatment series columns.")
  check_names(colnames(as.matrix(FIN$R_train)), "FIN$R_train")

  parts <- list(FIN$train_idx, FIN$valid_idx, FIN$eval_idx)
  if (any(vapply(parts, length, integer(1)) == 0))
    stop("Financial train, validation and evaluation indices must be nonempty.")
  all_idx <- unlist(parts)
  if (anyDuplicated(all_idx))
    stop("Financial train, validation and evaluation indices must be disjoint.")
  if (any(all_idx < 1 | all_idx > n))
    stop("Financial indices are outside the data range.")
  if (!setequal(all_idx, seq_len(n)))
    stop("Financial indices must partition all observations.")
  if (!is.null(FIN$Y0) || !is.null(FIN$Y1))
    stop("Do not supply separate asset returns as observed potential outcomes. Supply one Y.")
  invisible(TRUE)
}

financial_threshold_sensitivity <- function(
    FIN, thresholds = c(0.10, 0.15, 0.20, 0.25, 0.30),
    K = K_MAIN, freq_energy = 1) {

  validate_financial_data(FIN)
  rows <- list()
  ii <- FIN$eval_idx

  for (th in thresholds) {
    A_graph <- build_correlation_graph(FIN$R_train, th)
    if (nrow(A_graph) != dim(FIN$X)[3])
      stop("Number of graph nodes must equal number of FIN$X features.")

    reps <- learn_representations(
      FIN$X, FIN$train_idx, FIN$valid_idx, ii, A_graph,
      ALL_MODELS, freq_energy, seed = SEED_BASE
    )
    for (m in names(reps$H)) {
      W <- if (is.null(FIN$B)) reps$H[[m]] else
        cbind(as.matrix(FIN$B)[ii, , drop = FALSE], reps$H[[m]])
      nu <- crossfit_nuisance(W, FIN$A[ii], FIN$Y[ii], K, seed = SEED_BASE)
      ev <- evaluate_fit(nu, FIN$A[ii], FIN$Y[ii], NULL)
      rows[[length(rows) + 1L]] <- cbind(
        data.frame(
          threshold = th,
          n_edges = sum(A_graph[upper.tri(A_graph)] > 0),
          density = graph_density(A_graph),
          n_components = n_components(A_graph),
          model = m
        ),
        ev
      )
    }
  }
  bind_rows(rows)
}

if (RUN_FINANCIAL) {
  if (!exists("FIN", inherits = TRUE))
    stop("RUN_FINANCIAL=TRUE but FIN was not supplied.")
  fin_res <- financial_threshold_sensitivity(FIN)
  write.csv(fin_res,
            file.path(OUTPUT_DIR, "financial_threshold_sensitivity.csv"),
            row.names = FALSE)
  print(fin_res)
}

###############################################################################
# END OF SCRIPT
###############################################################################
