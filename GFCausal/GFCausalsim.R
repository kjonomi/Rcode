###############################################################################
# GRAPH-FREQUENCY VS GRAPH-CONVOLUTION REPRESENTATION LEARNING
# FOR CAUSAL INFERENCE WITH FUNCTIONAL-TEMPORAL DATA   --  REVISED VERSION
#
# Models:  1. CNN-LSTM   2. GF-CNN-LSTM   3. GCN-CNN-LSTM
#
# ---------------------------------------------------------------------------
# SUMMARY OF CHANGES (mapped to reviewer comments; R1/R3/R5/R6 = reviewer)
# ---------------------------------------------------------------------------
# [A] Real K-fold CROSS-FITTING of propensity / outcome nuisances; the original
#     script fit nuisances on a train split only.                      (R1-7)
# [B] Sensitivity to the number of folds K in {2,5,10} (main study).   (R1-7)
# [C] Graph SPARSITY ablation (chain, hub, lattice, random graphs of
#     several densities; density recorded).                            (R1-2)
# [D] Seven forms of GRAPH MISSPECIFICATION (flip, delete, add, rewire,
#     wrong topology, empty graph, noisy weights) x several rates.
#                                                  (R1-8, R5-6, R5-27, R3-6)
# [E] Frequency TRUNCATION with a data-driven rule (retain the smallest set
#     of graph frequencies holding a target share of training-set energy). (R1-5)
# [F] UNMEASURED-CONFOUNDING stress test (hidden U in treatment and outcome). (R1-9)
# [G] Confounder-retention diagnostic: out-of-bag R^2 of the true observed
#     treatment logit given [B, H], versus an oracle covariate set.
#                                                               (R5-4, R5-5)
# [H] Computational cost: training seconds, parameter counts, input memory,
#     graph-preparation time per model.                       (R1-4, R5-22)
# [I] SDs, MC standard errors, 95% CIs, CI coverage of the ATE, and PAIRED
#     Wilcoxon tests (Holm-adjusted) between models.      (R5-9, R5-10, R5-11)
# [J] POLICY-VALUE FIX: the old IPW "policy value" was noisy and could exceed
#     the optimal value (R5-12). Now: oracle value of the estimated policy
#     (uses simulated potential outcomes, so regret >= 0 always), a DR
#     estimate, and policy accuracy against the optimal policy.     (R5-12)
# [K] Paired design: scenario 5 uses the same data as scenario 2 (only the
#     graph given to the models differs). Local-signal term uses the edges of
#     the TRUE graph, scaled for comparability across densities. (R3-6)
# [L] Full architecture/training spec + DGP equations written to disk, plus
#     sessionInfo, for reproducibility.            (R3-4, R5-1..3, 7, 8, 23)
# [M] Vectorised data generation and graph transforms (large speed-up).
# [N] Reusable pipeline + threshold-sensitivity template for the financial
#     application (needs your data; disabled by default).         (R1-3, R5-20)
#
# NOT addressable in code (handle in the manuscript): dynamic graphs (R1-10),
# CATE identification theory (R1-6), literature/novelty/framing (R3-1..3),
# real-data definitions and cost/turnover analysis (R5-13..19, 25, 26),
# readability and references (R3-7, R6-12).
###############################################################################

rm(list = ls())
gc()

###############################################################################
# 0. PACKAGES
###############################################################################

required_packages <- c("keras3", "tensorflow", "ranger", "Matrix",
                       "dplyr", "tidyr", "ggplot2")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}
library(keras3); library(tensorflow); library(ranger); library(Matrix)
library(dplyr); library(tidyr); library(ggplot2)

###############################################################################
# 1. GLOBAL SETTINGS
###############################################################################

SEED_BASE  <- 20260830
N <- 1000; P <- 20; NT <- 30

N_REP      <- 30     # replications, main study
N_REP_ABL  <- 10     # replications, each ablation configuration

# Representation learning (unsupervised autoencoder; never sees A or Y)
ENC_TRAIN_PROP <- 0.80
ENC_VALID_PROP <- 0.20
EPOCHS <- 40; BATCH_SIZE <- 32; LEARNING_RATE <- 0.001
LATENT_DIM <- 32; CONV_FILTERS <- 32; KERNEL_SIZE <- 3
DROPOUT <- 0.10; PATIENCE <- 7

# Data generating process
RHO_TIME <- 0.70; GRAPH_STRENGTH <- 0.50
MIN_PS <- 0.05; MAX_PS <- 0.95

# Causal stage
K_MAIN <- 5                # folds used in all headline results
K_GRID <- c(2, 5, 10)      # fold sensitivity (main study only)
N_TREES <- 300; MIN_NODE <- 10

# Which studies to run (ablations are the expensive part)
RUN_MAIN <- TRUE; RUN_SPARSITY <- TRUE; RUN_MISSPEC <- TRUE
RUN_FREQ_TRUNC <- TRUE; RUN_UNOBSERVED <- TRUE
RUN_FINANCIAL <- FALSE     # needs user-supplied data, see Section 28

ALL_MODELS <- c("CNN-LSTM", "GF-CNN-LSTM", "GCN-CNN-LSTM")

OUTPUT_DIR <- "graph_causal_results_revised"
FIGURE_DIR <- file.path(OUTPUT_DIR, "figures")
dir.create(FIGURE_DIR, recursive = TRUE, showWarnings = FALSE)

set.seed(SEED_BASE)
try(tensorflow::tf$random$set_seed(SEED_BASE), silent = TRUE)
# Uncomment BEFORE loading TensorFlow if GPU problems occur:
# Sys.setenv(CUDA_VISIBLE_DEVICES = "-1")
try(tensorflow::tf$config$set_visible_devices(list(), device_type = "GPU"),
    silent = TRUE)

###############################################################################
# 2. GENERAL HELPERS
###############################################################################

safe_scale <- function(x) {
  mu <- mean(x, na.rm = TRUE); sdv <- sd(as.numeric(x), na.rm = TRUE)
  if (!is.finite(sdv) || sdv < 1e-8) sdv <- 1
  (x - mu) / sdv
}

validate_numeric <- function(x, name = "object") {
  if (length(x) == 0) stop(name, " is empty.")
  if (any(!is.finite(x))) stop(name, " contains non-finite values.")
  invisible(TRUE)
}

name_mat <- function(M) {
  nm <- paste0("X", seq_len(nrow(M))); dimnames(M) <- list(nm, nm); M
}

###############################################################################
# 3. GRAPHS
###############################################################################

make_chain_graph <- function(p) {
  A <- matrix(0, p, p)
  if (p > 1) for (j in seq_len(p - 1)) { A[j, j + 1] <- 1; A[j + 1, j] <- 1 }
  name_mat(A)
}

make_lattice_graph <- function(p) {
  side <- ceiling(sqrt(p))
  coords <- expand.grid(row = seq_len(side), col = seq_len(side))[seq_len(p), ]
  A <- matrix(0, p, p)
  for (i in seq_len(p)) for (j in seq_len(p)) if (i != j) {
    d <- abs(coords$row[i] - coords$row[j]) + abs(coords$col[i] - coords$col[j])
    if (d == 1) A[i, j] <- 1
  }
  name_mat(A)
}

make_hub_graph <- function(p) {
  A <- matrix(0, p, p)
  if (p > 1) for (j in 2:p) { A[1, j] <- 1; A[j, 1] <- 1 }
  name_mat(A)
}

make_random_graph <- function(p, prob = 0.15) {
  A <- matrix(0, p, p)
  for (i in seq_len(p - 1)) for (j in (i + 1):p) {
    v <- rbinom(1, 1, prob); A[i, j] <- v; A[j, i] <- v
  }
  name_mat(A)
}

make_graph <- function(p, type = "chain", edge_prob = 0.15) {
  switch(type,
         chain = make_chain_graph(p), lattice = make_lattice_graph(p),
         hub = make_hub_graph(p), random = make_random_graph(p, edge_prob),
         stop("Unknown graph type."))
}

graph_density <- function(A) {
  p <- nrow(A); sum(A[upper.tri(A)] > 0) / (p * (p - 1) / 2)
}

make_laplacian <- function(A) {
  A <- as.matrix(A); L <- diag(rowSums(A), nrow = nrow(A)) - A
  name_mat((L + t(L)) / 2)
}

make_normalized_adjacency <- function(A) {
  A <- as.matrix(A); p <- nrow(A); A_t <- A + diag(p)
  d <- rowSums(A_t); d[d < 1e-8] <- 1
  Dm <- diag(1 / sqrt(d), nrow = p)
  An <- Dm %*% A_t %*% Dm
  name_mat((An + t(An)) / 2)
}

graph_fourier_basis <- function(A) {
  eig <- eigen(make_laplacian(A), symmetric = TRUE)
  ord <- order(eig$values)
  U <- eig$vectors[, ord, drop = FALSE]
  p <- nrow(A)
  dimnames(U) <- list(paste0("X", seq_len(p)), paste0("GF", seq_len(p)))
  list(U = U, lambda = eig$values[ord])
}

###############################################################################
# 4. GRAPH MISSPECIFICATION  (7 forms)                      [R1-8, R5-6, R3-6]
###############################################################################
# type = "flip"            : flip `rate` share of ALL node pairs (original)
#        "delete"          : remove `rate` share of true edges (missing edges)
#        "add"             : add spurious edges = `rate` x (# true edges)
#        "rewire"          : delete AND add `rate` x (# true edges), same count
#        "wrong_topology"  : replace the graph by A_alt (different family)
#        "empty"           : no graph information at all
#        "noisy_weights"   : keep topology, multiply edge weights by
#                            exp(rate * N(0,1))  (rate = log-scale SD)

perturb_graph <- function(A, type = "flip", rate = 0.30, A_alt = NULL) {
  A <- as.matrix(A); An <- A
  ut <- which(upper.tri(A), arr.ind = TRUE)
  is_edge <- A[ut] > 0
  e_idx <- which(is_edge); n_idx <- which(!is_edge)

  pick <- function(idx, k) {
    if (k <= 0 || length(idx) == 0) return(integer(0))
    idx[sample.int(length(idx), min(k, length(idx)))]
  }
  setv <- function(M, idx, v) {
    if (length(idx) == 0) return(M)
    M[ut[idx, , drop = FALSE]] <- v
    M[ut[idx, 2:1, drop = FALSE]] <- v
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
    An <- setv(An, pick(e_idx, k), 0)
    An <- setv(An, pick(n_idx, k), 1)
  } else if (type == "wrong_topology") {
    stopifnot(!is.null(A_alt)); An <- as.matrix(A_alt)
  } else if (type == "empty") {
    An[] <- 0
  } else if (type == "noisy_weights") {
    if (length(e_idx) > 0) {
      w <- A[ut[e_idx, , drop = FALSE]] * exp(rate * rnorm(length(e_idx)))
      An[ut[e_idx, , drop = FALSE]] <- w
      An[ut[e_idx, 2:1, drop = FALSE]] <- w
    }
  } else stop("Unknown misspecification type.")

  diag(An) <- 0
  name_mat(An)
}

###############################################################################
# 5. GRAPH TRANSFORMS (vectorised)  AND  FREQUENCY SELECTION   [R1-5, R1-4]
###############################################################################

apply_p_matrix <- function(X, M) {          # (N,NT,P) %*% (P,Q) -> (N,NT,Q)
  d <- dim(X)
  array(matrix(X, d[1] * d[2], d[3]) %*% M, dim = c(d[1], d[2], ncol(M)))
}

make_graph_frequency_data <- function(X, U, keep = NULL) {
  if (!is.null(keep)) U <- U[, keep, drop = FALSE]
  apply_p_matrix(X, U)
}

make_graph_convolution_data <- function(X, A_norm) {
  apply_p_matrix(X, A_norm)                 # A_norm symmetric: (A x)^T = x^T A
}

# Data-driven frequency subset: the smallest set of graph frequencies whose
# training-set energy share reaches `energy_target` (1 => keep all).
# Selected on TRAINING rows only (no outcome information used).
select_freq_keep <- function(X_train, U, energy_target = 1) {
  if (energy_target >= 1) return(NULL)
  Z <- apply_p_matrix(X_train, U)
  e <- colSums(matrix(Z, ncol = ncol(U))^2); e <- e / sum(e)
  ord <- order(e, decreasing = TRUE)
  k <- which(cumsum(e[ord]) >= energy_target)[1]
  sort(ord[seq_len(k)])
}

graph_smoothness <- function(x, L) {
  x <- as.numeric(x); den <- sum(x^2)
  if (den < 1e-12) return(0)
  as.numeric(crossprod(x, L %*% x)) / den
}

###############################################################################
# 6. SIMULATION OF FUNCTIONAL-TEMPORAL DATA                       [R5-7, R3-6]
###############################################################################
# scenario 1: no graph signal            scenario 2: low-frequency signal
# scenario 3: local (edge-product) signal scenario 4: mixed (2 + 3)
# `unobs_gamma` > 0 adds a hidden confounder U (not given to any model).

simulate_functional_data <- function(N, P, NT, A_graph, scenario = 1,
                                     rho_time = 0.70, unobs_gamma = 0) {

  L <- make_laplacian(A_graph)
  U <- graph_fourier_basis(A_graph)$U

  B <- apply(matrix(rnorm(N * 3), N, 3), 2, safe_scale)
  colnames(B) <- paste0("B", 1:3)
  U_hid <- rnorm(N)

  time_grid <- seq(0, 1, length.out = NT)
  smooth_component <- outer(time_grid, seq_len(P),
                            function(t, j) sin(2 * pi * t * (1 + j / P)))

  # AR(1) latent process, vectorised over units
  lat <- array(0, c(N, NT, P))
  lat[, 1, ] <- matrix(rnorm(N * P), N, P)
  for (t in 2:NT) {
    lat[, t, ] <- rho_time * lat[, t - 1, ] +
      sqrt(1 - rho_time^2) * matrix(rnorm(N * P), N, P)
  }

  G <- solve(diag(P) + GRAPH_STRENGTH * L)          # graph smoothing operator
  X <- apply_p_matrix(lat, t(G))
  for (t in seq_len(NT)) {
    X[, t, ] <- X[, t, ] + 0.30 * matrix(smooth_component[t, ], N, P, byrow = TRUE)
  }
  for (j in seq_len(P)) X[, , j] <- safe_scale(X[, , j])

  X_mean <- apply(X, c(1, 3), mean)
  X_freq <- apply_p_matrix(X, U)
  freq_avg <- apply(X_freq, c(1, 3), mean)
  K_FREQ <- min(3, P)
  low_freq  <- freq_avg[, seq_len(K_FREQ), drop = FALSE]
  high_freq <- freq_avg[, (P - K_FREQ + 1):P, drop = FALSE]

  x1 <- X_mean[, 1]; x2 <- X_mean[, min(2, P)]; x3 <- X_mean[, min(3, P)]

  # Local signal built on the TRUE graph's edges, rescaled so that the total
  # signal size is comparable across graph densities.
  ut <- which(upper.tri(A_graph) & A_graph > 0, arr.ind = TRUE)
  edge_prod <- if (nrow(ut) > 0) {
    rowSums(X_mean[, ut[, 1], drop = FALSE] * X_mean[, ut[, 2], drop = FALSE])
  } else rep(0, N)
  edge_scale <- (P - 1) / max(nrow(ut), 1)

  # Treatment assignment
  ts_obs <- 0.35 * B[, 1] - 0.25 * B[, 2] + 0.40 * x1 + 0.20 * x2
  if (scenario %in% c(2, 4)) ts_obs <- ts_obs + 0.35 * low_freq[, 1]
  if (scenario == 3)         ts_obs <- ts_obs + 0.25 * x1 * x2
  ts_full <- ts_obs + unobs_gamma * U_hid
  ts_full <- ts_full - mean(ts_full)
  propensity <- pmin(pmax(plogis(ts_full), MIN_PS), MAX_PS)
  A <- rbinom(N, 1, propensity)

  # True CATE
  cate <- 1.00 + 0.30 * sin(x1) + 0.20 * x2
  if (scenario == 1) cate <- cate + 0.10 * B[, 1]
  if (scenario == 2) cate <- cate + 0.60 * low_freq[, 1] + 0.35 * low_freq[, 2]
  if (scenario == 3) cate <- cate + 0.04 * edge_scale * edge_prod
  if (scenario == 4) {
    cate <- cate + 0.40 * low_freq[, 1] + 0.25 * low_freq[, 2] +
      0.025 * edge_scale * edge_prod
  }

  # Potential outcomes
  mu_y <- 0.50 * B[, 1] - 0.30 * B[, 2] + 0.25 * x1 + 0.20 * x2 + 0.10 * x3 +
    unobs_gamma * U_hid
  Y0 <- mu_y + rnorm(N)
  Y1 <- mu_y + cate + rnorm(N)
  Y  <- A * Y1 + (1 - A) * Y0

  list(X = X, B = B, A = A, Y = Y, Y0 = Y0, Y1 = Y1, CATE = cate,
       propensity = propensity, ts_obs = ts_obs, X_mean = X_mean,
       low_freq = low_freq, high_freq = high_freq, U = U, L = L)
}

###############################################################################
# 7. ENCODER (CNN-LSTM AUTOENCODER)                         [R3-4, R5-1..3, 23]
###############################################################################
# Objective : MSE reconstruction of the (transformed) functional input.
#             UNSUPERVISED: treatment and outcome labels are never used.
# Encoder   : Conv1D(32,k=3,relu) -> BN -> Dropout(0.1) -> Conv1D(32,k=3,relu)
#             -> BN -> LSTM(32) -> Dense(32,relu)   => latent dim = 32
#             (time = sequence axis, graph/variable coordinates = channels)
# Decoder   : Dense(NT*P, linear) -> reshape
# Training  : Adam(lr=0.001), batch 32, <= 40 epochs, early stopping on
#             validation loss (patience 7, restore best weights).
# All three models share the SAME architecture, optimiser and budget; only the
# input transform differs (identity / graph Fourier / graph convolution).

prepare_cnn_input <- function(X) {
  d <- dim(X); out <- array(0, c(d[1], d[2], d[3], 1)); out[, , , 1] <- X; out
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

train_representation <- function(X_train, X_valid) {
  NT_l <- dim(X_train)[2]; P_l <- dim(X_train)[3]
  encoder <- build_cnn_lstm(NT_l, P_l)
  decoder <- encoder$output |>
    layer_dense(units = NT_l * P_l, activation = "linear") |>
    layer_reshape(target_shape = c(NT_l, P_l))
  autoencoder <- keras_model(inputs = encoder$input, outputs = decoder)
  autoencoder |> compile(optimizer = optimizer_adam(learning_rate = LEARNING_RATE),
                         loss = "mse")
  secs <- system.time(
    autoencoder |> fit(
      x = prepare_cnn_input(X_train), y = X_train,
      validation_data = list(prepare_cnn_input(X_valid), X_valid),
      epochs = EPOCHS, batch_size = BATCH_SIZE,
      callbacks = list(callback_early_stopping(monitor = "val_loss",
                                               patience = PATIENCE,
                                               restore_best_weights = TRUE)),
      verbose = 0)
  )[["elapsed"]]
  n_params <- tryCatch(as.numeric(count_params(encoder)), error = function(e) NA_real_)
  list(encoder = encoder, seconds = secs, n_params = n_params)
}

extract_representation <- function(encoder, X) {
  H <- as.matrix(predict(encoder, prepare_cnn_input(X), verbose = 0))
  H <- matrix(as.numeric(H), nrow = dim(X)[1], ncol = ncol(H))
  colnames(H) <- paste0("H", seq_len(ncol(H)))
  validate_numeric(H, "latent representation")
  H
}

# Learn representations for the requested models; returns H for ALL N units
# (the encoder is unsupervised, so using all rows leaks no A/Y information).
learn_representations <- function(X, train_idx, valid_idx, A_model,
                                  models = ALL_MODELS, freq_energy = 1) {
  gf_secs <- system.time(gf <- graph_fourier_basis(A_model))[["elapsed"]]
  gc_secs <- system.time(A_norm <- make_normalized_adjacency(A_model))[["elapsed"]]
  U <- gf$U

  inputs <- list(); prep <- list()
  if ("CNN-LSTM" %in% models) { inputs[["CNN-LSTM"]] <- X; prep[["CNN-LSTM"]] <- 0 }
  if ("GF-CNN-LSTM" %in% models) {
    keep <- select_freq_keep(X[train_idx, , , drop = FALSE], U, freq_energy)
    inputs[["GF-CNN-LSTM"]] <- make_graph_frequency_data(X, U, keep)
    prep[["GF-CNN-LSTM"]] <- gf_secs
  }
  if ("GCN-CNN-LSTM" %in% models) {
    inputs[["GCN-CNN-LSTM"]] <- make_graph_convolution_data(X, A_norm)
    prep[["GCN-CNN-LSTM"]] <- gc_secs
  }

  H <- list(); dg <- list()
  for (m in names(inputs)) {
    Z <- inputs[[m]]
    fit <- train_representation(Z[train_idx, , , drop = FALSE],
                                Z[valid_idx, , , drop = FALSE])
    H[[m]] <- extract_representation(fit$encoder, Z)
    dg[[m]] <- data.frame(
      model = m, train_seconds = fit$seconds, n_params = fit$n_params,
      input_mb = as.numeric(object.size(Z)) / 1024^2,
      n_input_features = dim(Z)[3], graph_prep_seconds = prep[[m]])
  }
  try(keras3::clear_session(), silent = TRUE)
  list(H = H, diag = dg)
}

###############################################################################
# 8. CAUSAL STAGE: K-FOLD CROSS-FITTED AIPW                    [R1-7, R5-9]
###############################################################################

fit_propensity <- function(W, A, seed) {
  d <- as.data.frame(W); colnames(d) <- paste0("W", seq_len(ncol(d)))
  d$A <- factor(A, levels = c(0, 1))
  if (nlevels(droplevels(d$A)) < 2) stop("Treatment has only one observed level.")
  ranger(A ~ ., data = d, probability = TRUE, num.trees = N_TREES,
         min.node.size = MIN_NODE, seed = seed)
}

predict_propensity <- function(fit, W) {
  d <- as.data.frame(W); colnames(d) <- paste0("W", seq_len(ncol(d)))
  p <- predict(fit, data = d)$predictions[, "1"]
  pmin(pmax(as.numeric(p), MIN_PS), MAX_PS)
}

fit_outcome <- function(W, A, Y, seed) {
  d <- as.data.frame(W); colnames(d) <- paste0("W", seq_len(ncol(d)))
  d$Y <- as.numeric(Y); d$A <- as.integer(A)
  d0 <- d[d$A == 0, names(d) != "A"]; d1 <- d[d$A == 1, names(d) != "A"]
  if (nrow(d0) < 20 || nrow(d1) < 20) {
    stop("Insufficient treatment observations: n0 = ", nrow(d0), ", n1 = ", nrow(d1))
  }
  list(fit0 = ranger(Y ~ ., data = d0, num.trees = N_TREES,
                     min.node.size = MIN_NODE, seed = seed + 1),
       fit1 = ranger(Y ~ ., data = d1, num.trees = N_TREES,
                     min.node.size = MIN_NODE, seed = seed + 2))
}

predict_outcome <- function(fits, W) {
  d <- as.data.frame(W); colnames(d) <- paste0("W", seq_len(ncol(d)))
  list(m0 = as.numeric(predict(fits$fit0, data = d)$predictions),
       m1 = as.numeric(predict(fits$fit1, data = d)$predictions))
}

crossfit_nuisance <- function(W, A, Y, K = K_MAIN, seed = SEED_BASE) {
  n <- nrow(W)
  set.seed(seed)
  folds <- sample(rep_len(seq_len(K), n))
  ps <- m0 <- m1 <- numeric(n)
  for (k in seq_len(K)) {
    tr <- which(folds != k); te <- which(folds == k)
    pf <- fit_propensity(W[tr, , drop = FALSE], A[tr], seed + k)
    ps[te] <- predict_propensity(pf, W[te, , drop = FALSE])
    of <- fit_outcome(W[tr, , drop = FALSE], A[tr], Y[tr], seed + 100 * k)
    pr <- predict_outcome(of, W[te, , drop = FALSE])
    m0[te] <- pr$m0; m1[te] <- pr$m1
  }
  validate_numeric(ps, "propensity"); validate_numeric(m0, "m0"); validate_numeric(m1, "m1")
  list(ps = ps, m0 = m0, m1 = m1)
}

dr_score <- function(A, Y, ps, m0, m1) {
  m1 - m0 + A * (Y - m1) / ps - (1 - A) * (Y - m0) / (1 - ps)
}

# DR (AIPW) value of a deterministic policy pi in {0,1}
dr_policy_value <- function(A, Y, ps, m0, m1, pi) {
  mean(pi * m1 + (1 - pi) * m0 +
         pi * A * (Y - m1) / ps - (1 - pi) * (1 - A) * (Y - m0) / (1 - ps))
}

###############################################################################
# 9. EVALUATION                                              [R5-11, R5-12]
###############################################################################
# `truth` (simulation only): list(cate, Y0, Y1).  Without truth only the
# estimation-side quantities (ATE, SE, CI, DR policy value) are returned.

evaluate_fit <- function(nu, A, Y, truth = NULL) {
  sc <- dr_score(A, Y, nu$ps, nu$m0, nu$m1)
  ate <- mean(sc); se <- sd(sc) / sqrt(length(sc))
  cate_hat <- nu$m1 - nu$m0
  pol <- as.integer(cate_hat > 0)

  out <- data.frame(
    ate = ate, ate_se = se, ci_lo = ate - 1.96 * se, ci_hi = ate + 1.96 * se,
    ci_width = 2 * 1.96 * se,
    policy_value_dr = dr_policy_value(A, Y, nu$ps, nu$m0, nu$m1, pol),
    treatment_rate = mean(pol),
    ps_clipped_share = mean(nu$ps <= MIN_PS + 1e-12 | nu$ps >= MAX_PS - 1e-12))

  if (!is.null(truth)) {
    true_ate <- mean(truth$cate)
    opt <- as.integer(truth$cate > 0)
    v_hat <- mean(pol * truth$Y1 + (1 - pol) * truth$Y0)     # oracle value
    v_opt <- mean(opt * truth$Y1 + (1 - opt) * truth$Y0)
    out$true_ate <- true_ate
    out$bias <- ate - true_ate
    out$abs_bias <- abs(ate - true_ate)
    out$ci_cover <- as.numeric(out$ci_lo <= true_ate & true_ate <= out$ci_hi)
    out$pehe <- sqrt(mean((cate_hat - truth$cate)^2))
    out$cate_cor <- if (sd(cate_hat) < 1e-10 || sd(truth$cate) < 1e-10) NA_real_
                    else cor(cate_hat, truth$cate)
    out$policy_value_oracle <- v_hat
    out$optimal_policy_value <- v_opt
    out$policy_regret <- v_opt - v_hat                       # >= 0 by design
    out$policy_accuracy <- mean(pol == opt)
  }
  out
}

# Confounder retention: OOB R^2 of the true observed treatment logit
conf_r2 <- function(W, target) {
  d <- as.data.frame(W); colnames(d) <- paste0("W", seq_len(ncol(d)))
  d$target <- target
  ranger(target ~ ., data = d, num.trees = 100, seed = SEED_BASE)$r.squared
}

###############################################################################
# 10. STUDY DESIGN TABLE
###############################################################################

make_cfg <- function(study, label, dgp, graph_type = "chain", edge_prob = 0.15,
                     misspec_type = "none", misspec_rate = NA_real_,
                     freq_energy = 1, unobs_gamma = 0,
                     models = paste(ALL_MODELS, collapse = ";"),
                     k_grid = as.character(K_MAIN), n_rep = N_REP_ABL) {
  data.frame(study = study, label = label, dgp = dgp, graph_type = graph_type,
             edge_prob = edge_prob, misspec_type = misspec_type,
             misspec_rate = misspec_rate, freq_energy = freq_energy,
             unobs_gamma = unobs_gamma, models = models, k_grid = k_grid,
             n_rep = n_rep, stringsAsFactors = FALSE)
}

scenario_labels <- c("No graph dependence", "Graph-frequency causal signal",
                     "Local graph causal signal", "Mixed graph signal",
                     "Graph misspecification")
cfgs <- list()
add_cfg <- function(x) cfgs[[length(cfgs) + 1]] <<- x

if (RUN_MAIN) for (s in 1:5) {
  add_cfg(make_cfg("main", scenario_labels[s], dgp = if (s == 5) 2 else s,
                   misspec_type = if (s == 5) "flip" else "none",
                   misspec_rate = if (s == 5) 0.30 else NA_real_,
                   k_grid = paste(K_GRID, collapse = ";"), n_rep = N_REP))
}

if (RUN_SPARSITY) {   # DGP 4 (mixed signal) on graphs of varying sparsity
  for (pr in c(0.05, 0.10, 0.20, 0.40)) {
    add_cfg(make_cfg("sparsity", sprintf("random p=%.2f", pr), dgp = 4,
                     graph_type = "random", edge_prob = pr))
  }
  for (g in c("chain", "hub", "lattice")) {
    add_cfg(make_cfg("sparsity", g, dgp = 4, graph_type = g))
  }
}

if (RUN_MISSPEC) {    # DGP 4 on a chain; models receive a corrupted graph
  for (ty in c("flip", "delete", "add", "rewire")) for (rt in c(0.20, 0.50)) {
    add_cfg(make_cfg("misspec", sprintf("%s %.0f%%", ty, 100 * rt), dgp = 4,
                     misspec_type = ty, misspec_rate = rt))
  }
  add_cfg(make_cfg("misspec", "wrong topology (lattice)", dgp = 4,
                   misspec_type = "wrong_topology"))
  add_cfg(make_cfg("misspec", "empty graph", dgp = 4, misspec_type = "empty"))
  add_cfg(make_cfg("misspec", "noisy weights (sd=1)", dgp = 4,
                   misspec_type = "noisy_weights", misspec_rate = 1.0))
}

if (RUN_FREQ_TRUNC) { # only the graph-frequency model is affected by truncation
  for (d in c(2, 4)) for (e in c(1, 0.95, 0.80, 0.60)) {
    add_cfg(make_cfg("freq_trunc", sprintf("DGP%d energy>=%.2f", d, e), dgp = d,
                     freq_energy = e, models = "GF-CNN-LSTM"))
  }
}

if (RUN_UNOBSERVED) { # hidden confounder; models never observe it
  for (g in c(0, 0.5, 1.0)) {
    add_cfg(make_cfg("unobserved", sprintf("gamma=%.1f", g), dgp = 2,
                     unobs_gamma = g))
  }
}

cfg_table <- do.call(rbind, cfgs)
cfg_table$config_id <- seq_len(nrow(cfg_table))
if (nrow(cfg_table) == 0) stop("No studies selected.")
write.csv(cfg_table, file.path(OUTPUT_DIR, "study_design_table.csv"), row.names = FALSE)

###############################################################################
# 11. SINGLE REPLICATION
###############################################################################
# Seeds depend on (rep, DGP) only, so configurations that share a DGP are
# PAIRED: scenario 5 sees exactly the scenario-2 data, and every ablation
# differs from its reference only in the graph given to the models.

run_one <- function(cfg, rep_id) {
  seed <- SEED_BASE + rep_id + cfg$dgp * 1000
  set.seed(seed); try(tensorflow::tf$random$set_seed(seed), silent = TRUE)

  A_true <- make_graph(P, cfg$graph_type, cfg$edge_prob)
  sim <- simulate_functional_data(N, P, NT, A_true, cfg$dgp, RHO_TIME, cfg$unobs_gamma)

  set.seed(seed + 777)
  A_model <- A_true
  if (cfg$misspec_type != "none") {
    alt <- make_graph(P, if (cfg$graph_type == "lattice") "chain" else "lattice")
    A_model <- perturb_graph(A_true, cfg$misspec_type, cfg$misspec_rate, alt)
  }

  set.seed(seed + 1)
  idx <- sample(seq_len(N))
  n_tr <- floor(ENC_TRAIN_PROP * N)
  train_idx <- idx[seq_len(n_tr)]
  valid_idx <- idx[(n_tr + 1):N]

  models <- strsplit(cfg$models, ";")[[1]]
  ks <- as.integer(strsplit(cfg$k_grid, ";")[[1]])
  reps <- learn_representations(sim$X, train_idx, valid_idx, A_model, models,
                                cfg$freq_energy)

  truth <- list(cate = sim$CATE, Y0 = sim$Y0, Y1 = sim$Y1)
  W_oracle <- cbind(sim$B, sim$X_mean, sim$low_freq)
  r2_oracle <- conf_r2(W_oracle, sim$ts_obs)
  L_model <- make_laplacian(A_model)
  smooth <- mean(apply(sim$X_mean, 1, graph_smoothness, L = L_model))

  rows <- list()
  for (m in names(reps$H)) {
    W <- cbind(sim$B, reps$H[[m]])
    r2 <- conf_r2(W, sim$ts_obs)
    dg <- reps$diag[[m]]; dg$model <- NULL
    for (K in ks) {
      nu <- crossfit_nuisance(W, sim$A, sim$Y, K, seed = seed + 100 * K)
      ev <- evaluate_fit(nu, sim$A, sim$Y, truth)
      rows[[length(rows) + 1]] <- cbind(
        cfg, data.frame(rep = rep_id, model = m, K = K,
                        graph_density_true = graph_density(A_true),
                        graph_density_model = graph_density(A_model),
                        graph_smoothness = smooth,
                        conf_r2 = r2, conf_r2_oracle = r2_oracle),
        ev, dg)
    }
  }
  out <- do.call(rbind, rows); rownames(out) <- NULL; out
}

###############################################################################
# 12. DEBUG TEST
###############################################################################

cat("\nRUNNING SINGLE-REPLICATION DEBUG TEST\n")
dbg <- tryCatch(run_one(cfg_table[1, ], 1), error = function(e) {
  cat("DEBUG TEST FAILED:", conditionMessage(e), "\n"); NULL })
if (is.null(dbg)) stop("Single-replication test failed; fix before the full run.")
cat("Single-replication test PASSED.\n")

###############################################################################
# 13. RUN ALL STUDIES
###############################################################################

all_results <- list()
for (ci in seq_len(nrow(cfg_table))) {
  cfg <- cfg_table[ci, , drop = FALSE]
  cat(sprintf("\n[%d/%d] study=%s | %s | %d reps\n", ci, nrow(cfg_table),
              cfg$study, cfg$label, cfg$n_rep))
  for (r in seq_len(cfg$n_rep)) {
    res <- tryCatch(run_one(cfg, r), error = function(e) {
      message("Replication failed: config ", ci, " rep ", r, " | ", conditionMessage(e))
      NULL })
    if (!is.null(res)) all_results[[length(all_results) + 1]] <- res
    gc()
  }
  # checkpoint
  if (length(all_results) > 0) {
    write.csv(do.call(rbind, all_results),
              file.path(OUTPUT_DIR, "raw_results_checkpoint.csv"), row.names = FALSE)
  }
}

if (length(all_results) == 0) stop("FATAL: no successful replications.")
results <- do.call(rbind, all_results); rownames(results) <- NULL

n_ok  <- nrow(distinct(results, config_id, rep))
n_exp <- sum(cfg_table$n_rep)
cat("\nSuccessful replications:", n_ok, "/", n_exp, "\n")

write.csv(results, file.path(OUTPUT_DIR, "raw_results.csv"), row.names = FALSE)

###############################################################################
# 14. SUMMARIES WITH SD, MC-SE AND 95% CI                     [R5-9, R5-10]
###############################################################################

GROUP_VARS <- c("study", "label", "dgp", "graph_type", "edge_prob", "misspec_type",
                "misspec_rate", "freq_energy", "unobs_gamma", "K", "model")

METRICS <- c("ate", "bias", "abs_bias", "ate_se", "ci_cover", "ci_width", "pehe",
             "cate_cor", "policy_value_oracle", "policy_value_dr",
             "optimal_policy_value", "policy_regret", "policy_accuracy",
             "treatment_rate", "ps_clipped_share", "conf_r2", "conf_r2_oracle",
             "graph_density_model", "train_seconds", "n_params", "input_mb",
             "n_input_features", "graph_prep_seconds")

summary_long <- results |>
  pivot_longer(all_of(METRICS), names_to = "metric", values_to = "value") |>
  group_by(across(all_of(c(GROUP_VARS, "metric")))) |>
  summarise(n = sum(is.finite(value)), mean = mean(value, na.rm = TRUE),
            sd = sd(value, na.rm = TRUE), .groups = "drop") |>
  mutate(se = sd / sqrt(pmax(n, 1)),
         ci_lo = mean - qt(0.975, pmax(n - 1, 1)) * se,
         ci_hi = mean + qt(0.975, pmax(n - 1, 1)) * se)

write.csv(summary_long, file.path(OUTPUT_DIR, "summary_long.csv"), row.names = FALSE)

# ATE RMSE (root of mean squared bias over replications)
rmse_tbl <- results |>
  group_by(across(all_of(GROUP_VARS))) |>
  summarise(n = n(), ATE_RMSE = sqrt(mean(bias^2, na.rm = TRUE)),
            Policy_Regret_RMSE = sqrt(mean(policy_regret^2, na.rm = TRUE)),
            .groups = "drop")
write.csv(rmse_tbl, file.path(OUTPUT_DIR, "rmse_table.csv"), row.names = FALSE)

# Main-text table: mean (SD), K = K_MAIN
report_metrics <- c("abs_bias", "ci_cover", "pehe", "cate_cor", "policy_value_oracle",
                    "optimal_policy_value", "policy_regret", "policy_accuracy")
main_table <- summary_long |>
  filter(study == "main", K == K_MAIN, metric %in% report_metrics) |>
  mutate(txt = sprintf("%.3f (%.3f)", mean, sd)) |>
  select(label, model, metric, txt) |>
  pivot_wider(names_from = metric, values_from = txt) |>
  arrange(match(label, scenario_labels),
          match(model, ALL_MODELS))
write.csv(main_table, file.path(OUTPUT_DIR, "table_main_mean_sd.csv"), row.names = FALSE)

# Computational cost per model (main study, K = K_MAIN)            [R1-4, R5-22]
cost_table <- results |>
  filter(study == "main", K == K_MAIN) |>
  group_by(model) |>
  summarise(train_seconds_mean = mean(train_seconds), train_seconds_sd = sd(train_seconds),
            graph_prep_seconds = mean(graph_prep_seconds),
            n_params = mean(n_params), input_mb = mean(input_mb),
            n_input_features = mean(n_input_features), .groups = "drop")
write.csv(cost_table, file.path(OUTPUT_DIR, "table_computational_cost.csv"), row.names = FALSE)

###############################################################################
# 15. PAIRED STATISTICAL TESTS BETWEEN MODELS                        [R5-11]
###############################################################################
# Models are evaluated on identical simulated datasets, so replications are
# paired. Two-sided Wilcoxon signed-rank test per metric and model pair, with
# Holm adjustment across the pairs of a given configuration x metric.

paired_tests <- function(df, metrics, group_vars = setdiff(GROUP_VARS, "model")) {
  keys <- distinct(df, across(all_of(group_vars)))
  rows <- list()
  for (i in seq_len(nrow(keys))) {
    sub <- semi_join(df, keys[i, , drop = FALSE], by = group_vars)
    mods <- unique(sub$model)
    if (length(mods) < 2) next
    for (pr in combn(mods, 2, simplify = FALSE)) for (met in metrics) {
      a <- sub[sub$model == pr[1], ]; b <- sub[sub$model == pr[2], ]
      reps <- intersect(a$rep, b$rep)
      x <- a[[met]][match(reps, a$rep)]; y <- b[[met]][match(reps, b$rep)]
      ok <- is.finite(x) & is.finite(y)
      if (sum(ok) < 5) next
      d <- x[ok] - y[ok]
      p <- tryCatch(wilcox.test(x[ok], y[ok], paired = TRUE, exact = FALSE)$p.value,
                    error = function(e) NA_real_)
      rows[[length(rows) + 1]] <- cbind(
        keys[i, , drop = FALSE],
        data.frame(metric = met, model_a = pr[1], model_b = pr[2], n_pairs = sum(ok),
                   mean_diff_a_minus_b = mean(d),
                   cohens_dz = ifelse(sd(d) > 0, mean(d) / sd(d), NA_real_),
                   p_value = p))
    }
  }
  if (length(rows) == 0) return(NULL)
  do.call(rbind, rows) |>
    group_by(across(all_of(c(group_vars, "metric")))) |>
    mutate(p_holm = p.adjust(p_value, method = "holm")) |>
    ungroup()
}

test_df <- results |> filter(K == K_MAIN)
tests <- paired_tests(test_df, c("pehe", "cate_cor", "abs_bias", "policy_regret"))
if (!is.null(tests)) {
  write.csv(tests, file.path(OUTPUT_DIR, "paired_tests.csv"), row.names = FALSE)
}

###############################################################################
# 16. FIGURES  (mean and 95% CI over replications)
###############################################################################

publication_theme <- theme_bw(base_size = 12) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
        axis.title = element_text(face = "bold"),
        axis.text.x = element_text(size = 9, angle = 30, hjust = 1),
        legend.position = "bottom", legend.title = element_text(face = "bold"),
        strip.text = element_text(face = "bold", size = 10),
        panel.grid.minor = element_blank())

plot_study <- function(study_name, xvar, met, ylab, file, facet = NULL,
                       kfilter = K_MAIN, width = 12, height = 5.5) {
  d <- summary_long |> filter(study == study_name, metric == met)
  if (!is.null(kfilter)) d <- d |> filter(K == kfilter)
  if (nrow(d) == 0) return(invisible(NULL))
  lv <- if (is.character(d[[xvar]])) intersect(unique(cfg_table[[xvar]]), unique(d[[xvar]]))
        else sort(unique(d[[xvar]]))
  d$xf <- factor(d[[xvar]], levels = lv)
  p <- ggplot(d, aes(x = xf, y = mean, colour = model, shape = model)) +
    geom_pointrange(aes(ymin = ci_lo, ymax = ci_hi),
                    position = position_dodge(width = 0.5)) +
    labs(title = ylab, x = NULL, y = ylab) + publication_theme
  if (!is.null(facet)) p <- p + facet_wrap(as.formula(paste("~", facet)), scales = "free_x")
  ggsave(file.path(FIGURE_DIR, paste0(file, ".png")), p, width = width, height = height, dpi = 300)
  ggsave(file.path(FIGURE_DIR, paste0(file, ".pdf")), p, width = width, height = height)
  invisible(p)
}

# Main study
plot_study("main", "model", "abs_bias", "Absolute ATE bias", "Fig1_abs_bias", "label")
plot_study("main", "model", "ci_cover", "95% CI coverage of ATE", "Fig2_ci_coverage", "label")
plot_study("main", "model", "pehe", "PEHE", "Fig3_pehe", "label")
plot_study("main", "model", "cate_cor", "CATE correlation", "Fig4_cate_cor", "label")
plot_study("main", "model", "policy_regret", "Policy regret (oracle)", "Fig5_policy_regret", "label")
plot_study("main", "model", "policy_accuracy", "Agreement with optimal policy", "Fig6_policy_accuracy", "label")
# Fold sensitivity
plot_study("main", "K", "pehe", "PEHE vs number of cross-fitting folds K",
           "FigS1_K_pehe", "label", kfilter = NULL)
plot_study("main", "K", "abs_bias", "Absolute ATE bias vs K",
           "FigS2_K_abs_bias", "label", kfilter = NULL)
# Ablations
plot_study("sparsity", "label", "pehe", "PEHE across graph sparsity", "FigS3_sparsity_pehe")
plot_study("sparsity", "label", "policy_regret", "Policy regret across graph sparsity", "FigS4_sparsity_regret")
plot_study("misspec", "label", "pehe", "PEHE under graph misspecification", "FigS5_misspec_pehe", width = 14)
plot_study("misspec", "label", "abs_bias", "ATE bias under graph misspecification", "FigS6_misspec_bias", width = 14)
plot_study("freq_trunc", "freq_energy", "pehe", "PEHE vs retained frequency energy",
           "FigS7_freq_trunc_pehe", "dgp")
plot_study("freq_trunc", "freq_energy", "n_input_features", "Retained graph frequencies",
           "FigS8_freq_trunc_k", "dgp")
plot_study("unobserved", "unobs_gamma", "abs_bias", "ATE bias vs unmeasured-confounding strength",
           "FigS9_unobs_bias")
plot_study("unobserved", "unobs_gamma", "ci_cover", "CI coverage vs unmeasured-confounding strength",
           "FigS10_unobs_coverage")
plot_study("main", "model", "conf_r2", "Confounder retention (OOB R2 of true treatment logit)",
           "FigS11_confounder_retention", "label")

###############################################################################
# 17. REPRODUCIBILITY ARTEFACTS                  [R3-4, R5-1..3,7,8,23,24]
###############################################################################

config_df <- data.frame(
  parameter = c("SEED_BASE", "N", "P", "NT", "N_REP_main", "N_REP_ablation",
                "ENC_TRAIN_PROP", "ENC_VALID_PROP", "EPOCHS", "BATCH_SIZE",
                "LEARNING_RATE", "LATENT_DIM", "CONV_FILTERS", "KERNEL_SIZE",
                "DROPOUT", "EARLY_STOP_PATIENCE", "RHO_TIME", "GRAPH_STRENGTH",
                "MIN_PS", "MAX_PS", "K_MAIN", "K_GRID", "N_TREES", "MIN_NODE_SIZE"),
  value = c(SEED_BASE, N, P, NT, N_REP, N_REP_ABL, ENC_TRAIN_PROP, ENC_VALID_PROP,
            EPOCHS, BATCH_SIZE, LEARNING_RATE, LATENT_DIM, CONV_FILTERS, KERNEL_SIZE,
            DROPOUT, PATIENCE, RHO_TIME, GRAPH_STRENGTH, MIN_PS, MAX_PS, K_MAIN,
            paste(K_GRID, collapse = ","), N_TREES, MIN_NODE))
write.csv(config_df, file.path(OUTPUT_DIR, "run_configuration.csv"), row.names = FALSE)

writeLines(c(
  "REPRESENTATION LEARNING",
  "  Objective : MSE reconstruction of the transformed input (unsupervised;",
  "              treatment and outcome are NOT used).",
  "  Encoder   : Conv1D(32,3,relu)-BN-Dropout(0.1)-Conv1D(32,3,relu)-BN-LSTM(32)-Dense(32,relu)",
  "  Latent dim: 32 for all three models. Identical architecture, optimiser (Adam, lr 0.001),",
  "              batch 32, <=40 epochs, early stopping (patience 7) for all models.",
  "  Models    : CNN-LSTM (raw X); GF-CNN-LSTM (U'x, optionally truncated);",
  "              GCN-CNN-LSTM (A_norm x, A_norm = D^-1/2 (A+I) D^-1/2).",
  "",
  "CAUSAL STAGE",
  "  W = [B1..B3, H1..H32]. Propensity: ranger probability forest.",
  "  Outcomes: separate ranger regression forests for A=0 and A=1 (T-learner).",
  "  K-fold cross-fitting (K=5 headline; K in {2,5,10} sensitivity); AIPW ATE.",
  "  CATE_hat = m1 - m0; policy = 1{CATE_hat > 0}. 95% CI = ATE +/- 1.96 SE.",
  "",
  "DATA GENERATING PROCESS (N=1000, P=20, NT=30)",
  "  z_i1 ~ N(0,I); z_it = 0.7 z_i,t-1 + sqrt(1-0.7^2) e_t.",
  "  X_it = (I + 0.5 L)^-1 z_it + 0.3 s(t), s_j(t)=sin(2 pi t (1+j/P)), t in [0,1];",
  "  every variable then standardised. xbar_j = time mean of X_j.",
  "  gf1,gf2 = time-mean of the 1st/2nd graph-Fourier coordinates (lowest frequencies).",
  "  B ~ N(0,I_3), standardised.",
  "  Treatment logit: 0.35 B1 - 0.25 B2 + 0.40 xbar1 + 0.20 xbar2",
  "      + 0.35 gf1 (scenarios 2,4) + 0.25 xbar1 xbar2 (scenario 3) + gamma U; centred.",
  "  A ~ Bernoulli(clip(plogis(logit), 0.05, 0.95)).",
  "  tau(x) = 1 + 0.3 sin(xbar1) + 0.2 xbar2 + scenario term:",
  "      S1: 0.10 B1;  S2: 0.60 gf1 + 0.35 gf2;  S3: 0.04 c sum_{(j,k) in E} xbar_j xbar_k;",
  "      S4: 0.40 gf1 + 0.25 gf2 + 0.025 c sum_E xbar_j xbar_k,   c = (P-1)/|E|.",
  "  mu(x) = 0.5 B1 - 0.3 B2 + 0.25 xbar1 + 0.2 xbar2 + 0.1 xbar3 + gamma U.",
  "  Y(0) = mu + N(0,1);  Y(1) = mu + tau + N(0,1);  Y = A Y(1) + (1-A) Y(0).",
  "  gamma = 0 except in the unmeasured-confounding study (U is never given to models).",
  "  Scenario 5 = scenario-2 data, models receive a graph with 30% of node pairs flipped.",
  "",
  "METRICS",
  "  PEHE = sqrt(mean((CATE_hat - tau)^2)); policy regret = V(optimal) - V(estimated policy),",
  "  where V uses the simulated potential outcomes (oracle value), hence regret >= 0."
), file.path(OUTPUT_DIR, "model_and_dgp_specification.txt"))

writeLines(capture.output(sessionInfo()), file.path(OUTPUT_DIR, "sessionInfo.txt"))

cat("\n================ MAIN RESULTS (mean (SD), K =", K_MAIN, ") ================\n")
print(as.data.frame(main_table), row.names = FALSE)
cat("\nOutputs written to:", normalizePath(OUTPUT_DIR), "\n")

###############################################################################
# 28. FINANCIAL APPLICATION TEMPLATE (disabled; needs your data)  [R1-3, R5-20]
###############################################################################
# Supply: FIN$X (n x T x P array), FIN$B (n x q baseline matrix or NULL),
# FIN$A (binary treatment), FIN$Y (outcome), FIN$R_train (matrix of training-
# period series used for the correlation graph), FIN$train_idx, FIN$valid_idx.
# Threshold sensitivity, edge counts and connected components are reported.
# Without simulated truth only ATE / SE / CI / DR policy value are available.
# Reminder (R5-25/26): policy value here is a causal DR estimate, not predictive
# agreement with realised returns; costs/turnover must be modelled separately.

build_correlation_graph <- function(R_train, threshold) {
  C <- abs(cor(R_train, use = "pairwise.complete.obs"))
  A <- (C >= threshold) * 1; diag(A) <- 0; name_mat(A)
}

n_components <- function(A) sum(eigen(make_laplacian(A), symmetric = TRUE,
                                      only.values = TRUE)$values < 1e-8)

financial_threshold_sensitivity <- function(FIN, thresholds = c(0.10, 0.15, 0.20, 0.25, 0.30),
                                            K = K_MAIN, freq_energy = 1) {
  rows <- list()
  for (th in thresholds) {
    A_g <- build_correlation_graph(FIN$R_train, th)
    reps <- learn_representations(FIN$X, FIN$train_idx, FIN$valid_idx, A_g,
                                  ALL_MODELS, freq_energy)
    for (m in names(reps$H)) {
      W <- if (is.null(FIN$B)) reps$H[[m]] else cbind(FIN$B, reps$H[[m]])
      nu <- crossfit_nuisance(W, FIN$A, FIN$Y, K, seed = SEED_BASE)
      rows[[length(rows) + 1]] <- cbind(
        data.frame(threshold = th, n_edges = sum(A_g[upper.tri(A_g)] > 0),
                   density = graph_density(A_g), n_components = n_components(A_g),
                   model = m), evaluate_fit(nu, FIN$A, FIN$Y, NULL))
    }
  }
  do.call(rbind, rows)
}

if (RUN_FINANCIAL && exists("FIN")) {
  fin_res <- financial_threshold_sensitivity(FIN)
  write.csv(fin_res, file.path(OUTPUT_DIR, "financial_threshold_sensitivity.csv"),
            row.names = FALSE)
  print(fin_res)
}

###############################################################################
# END
###############################################################################
