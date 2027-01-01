################################################################################
# 01_Simulation_NP_CTNN_revised.R   (JSCS revision, manuscript 269861339)
#
# Usage:
#   Rscript 01_Simulation_NP_CTNN_revised.R check   # transformation checks only
#   Rscript 01_Simulation_NP_CTNN_revised.R quick   # 2 replications per scenario
#   Rscript 01_Simulation_NP_CTNN_revised.R         # full study
#
# Tags such as [R2.1] refer to Reviewer 2, main comment 1.
################################################################################

Sys.setenv(CUDA_VISIBLE_DEVICES = "-1")

suppressPackageStartupMessages({
  library(keras3)
  library(tensorflow)
  library(MASS)
  library(dplyr)
  library(ggplot2)
  library(grf)
})

args <- commandArgs(trailingOnly = TRUE)
MODE <- if (length(args)) args[1] else "full"
stopifnot(MODE %in% c("full", "quick", "check"))

############################################################
# 1. SETTINGS
############################################################

N <- 3000
P <- 50
R <- if (MODE == "quick") 2 else 100
TRAIN_PROP <- 0.70
VALID_PROP <- 0.15          # used for early stopping; test = remaining 15%
SEED_BASE <- 20260822

NN_EPOCHS <- 80
NN_BATCH_SIZE <- 128
NN_PATIENCE <- 10
NN_LEARNING_RATE <- 0.001
NUM_TREES <- 1000
MIN_NODE_SIZE <- 10

# NULL gives m = ceiling(n_train^(2/3)); set a number for sensitivity analysis
BERNSTEIN_DEGREE <- NULL

SCENARIOS <- c("normal", "lognormal", "exponential", "t3",
               "outliers", "discrete")      # [R1.6, R2.4]

OUT_DIR <- paste0("results_", MODE)
dir.create(file.path(OUT_DIR, "reps"), recursive = TRUE, showWarnings = FALSE)

############################################################
# 2. DATA GENERATION
############################################################
# W ~ N(0, AR(0.5)).  X is the observed covariate matrix.
# V is what the outcome and propensity functions depend on.
#  normal, lognormal, exponential, t3: V = W and X is a strictly
#    increasing transform of W (same copula, different margins).
#  outliers: 5% of entries are inflated; V = X truncated to [-3, 3].
#  discrete: X has 5 ordered categories; V = category normal score.
# V is always a function of X, so unconfoundedness holds given X.

make_covariates <- function(n, p, scenario) {
  Sigma <- 0.5^abs(outer(1:p, 1:p, "-"))
  W <- MASS::mvrnorm(n, rep(0, p), Sigma)
  V <- W
  X <- switch(scenario,
    normal      = W,
    lognormal   = exp(W),
    exponential = qexp(pnorm(W, lower.tail = FALSE, log.p = TRUE),
                       lower.tail = FALSE, log.p = TRUE),
    t3          = qt(pnorm(W), df = 3),
    outliers    = {
      hit <- matrix(runif(n * p) < 0.05, n, p)
      Xo <- ifelse(hit, 8 * W, W)
      V <- pmin(pmax(Xo, -3), 3)
      Xo
    },
    discrete    = {
      K <- matrix(findInterval(W, qnorm((1:4) / 5)) + 1, n, p)
      V <- matrix(qnorm((K - 0.5) / 5), n, p)
      K
    },
    stop("Unknown scenario: ", scenario))
  dim(X) <- dim(V) <- c(n, p)
  colnames(X) <- colnames(V) <- paste0("X", 1:p)
  list(X = X, V = V)
}

true_tau <- function(V) {
  1 + 0.5 * sin(V[, 1]) + 0.3 * V[, 2] * V[, 3] + 0.25 * (V[, 4]^2 - 1)
}

# [R1.7] Errors are independent N(0,1). The previous Clayton dependence
# between eps0 and eps1 cannot affect the observed data or the CATE.
generate_data <- function(n, p, scenario) {
  cv <- make_covariates(n, p, scenario)
  V <- cv$V
  e <- plogis(0.35 * V[, 1] - 0.25 * V[, 2] + 0.20 * V[, 3] * V[, 4] -
              0.20 * sin(V[, 5]) + 0.15 * V[, 6]^2 / 2)
  A <- rbinom(n, 1, e)
  tau <- true_tau(V)
  mu0 <- 1 + 0.5 * V[, 1] - 0.35 * V[, 2] + 0.30 * V[, 3]^2 +
         0.25 * sin(V[, 4]) + 0.20 * V[, 5] * V[, 6]
  sigma <- exp(0.15 * V[, 1] - 0.10 * V[, 2])
  Y <- mu0 + A * tau + sigma * rnorm(n)
  list(X = cv$X, Y = Y, A = A, e = e, tau = tau, mu0 = mu0)
}

# Population ATE per scenario by Monte Carlo (tau uses only V1-V4)
population_ate <- function(scenario, n = 1e6) {
  set.seed(1)
  mean(true_tau(make_covariates(n, 4, scenario)$V))
}

############################################################
# 3. MARGINAL TRANSFORMATIONS (training data only)
############################################################

# [R2.1] Bernstein-smoothed distribution function.
#   v = g(x) = pnorm((x - median) / scale)  maps x into (0, 1)
#   F_m(v) = sum_{k=0}^m F_n(k/m) * choose(m,k) v^k (1-v)^(m-k)
# F_n is the training ECDF of g(X). F_m is nondecreasing in x.
# g is not invariant to monotone transforms of X (state this in paper).
bernstein_fit <- function(Xtr, m = BERNSTEIN_DEGREE) {
  if (is.null(m)) m <- ceiling(nrow(Xtr)^(2 / 3))
  med <- apply(Xtr, 2, median)
  sc <- apply(Xtr, 2, IQR) / 1.349
  sdx <- apply(Xtr, 2, sd)
  sc <- ifelse(sc > 1e-8, sc, ifelse(sdx > 1e-8, sdx, 1))
  Fk <- sapply(seq_len(ncol(Xtr)), function(j) {
    ecdf(pnorm((Xtr[, j] - med[j]) / sc[j]))((0:m) / m)
  })
  list(m = m, med = med, sc = sc, Fk = Fk, n = nrow(Xtr))
}

bernstein_cdf <- function(X, fit) {
  sapply(seq_len(ncol(X)), function(j) {
    v <- pnorm((X[, j] - fit$med[j]) / fit$sc[j])
    B <- outer(v, 0:fit$m, function(v, k) dbinom(k, fit$m, v))
    drop(B %*% fit$Fk[, j])
  })
}

# Empirical mid-distribution function; equals (rank - 0.5)/n on training data
midrank_cdf <- function(X, Xtr) {
  sapply(seq_len(ncol(X)), function(j) {
    s <- sort(Xtr[, j])
    (findInterval(X[, j], s) +
       findInterval(X[, j], s, left.open = TRUE)) / (2 * length(s))
  })
}

to_score <- function(U, n) {
  qnorm(pmin(pmax(U, 1 / (2 * n)), 1 - 1 / (2 * n)))
}

scale_by_train <- function(Mtr, M) {
  ctr <- colMeans(Mtr)
  sc <- apply(Mtr, 2, sd)
  sc[!is.finite(sc) | sc < 1e-8] <- 1
  sweep(sweep(M, 2, ctr, "-"), 2, sc, "/")
}

# Returns list(std, bern, emp), each a list of train/val/test matrices
make_representations <- function(X) {
  Xtr <- X$train
  n <- nrow(Xtr)
  bf <- bernstein_fit(Xtr)
  raw <- list(
    std  = X,
    bern = lapply(X, function(M) to_score(bernstein_cdf(M, bf), n)),
    emp  = lapply(X, function(M) to_score(midrank_cdf(M, Xtr), n)))
  lapply(raw, function(r) lapply(r, function(M) scale_by_train(r$train, M)))
}

# Checks to run before any model fitting (also gives the worked example)
check_transforms <- function() {
  set.seed(1)
  Xtr <- matrix(rlnorm(2100), ncol = 1)
  grid <- matrix(sort(c(Xtr, seq(0, 20, 0.01))), ncol = 1)
  bf <- bernstein_fit(Xtr)
  Fb <- bernstein_cdf(grid, bf)[, 1]
  Fe <- midrank_cdf(grid, Xtr)[, 1]
  stopifnot(all(diff(Fb) >= -1e-10), all(diff(Fe) >= 0),
            all(Fb >= 0 & Fb <= 1 + 1e-10))
  ex <- matrix(c(0.25, 0.5, 1, 2, 4), ncol = 1)
  cat("Bernstein degree:", bf$m, "\n")
  print(data.frame(x = ex[, 1], true = plnorm(ex[, 1]),
                   bernstein = bernstein_cdf(ex, bf)[, 1],
                   midrank = midrank_cdf(ex, Xtr)[, 1]), digits = 3)
  cat("Max |Bernstein - true CDF|:", max(abs(Fb - plnorm(grid[, 1]))), "\n")
}

check_transforms()
if (MODE == "check") quit(save = "no")

############################################################
# 4. NETWORKS
############################################################

# Channel variants [R1.6, R2.4]
#   S = standardized X, U = transformed X, A = treatment
make_tensor <- function(S, U, A, variant) {
  Am <- matrix(A, nrow(S), ncol(S))
  ch <- switch(variant,
    base     = list(S, Am),               # no transform, no interaction
    base_int = list(S, Am, Am * S),       # interaction without transform
    no_int   = list(S, U, Am),            # transform without interaction
    full     = list(S, U, Am, Am * U))
  array(unlist(ch), dim = c(nrow(S), ncol(S), length(ch)))
}

# pooling = "gap" is the manuscript network. Global average pooling largely
# discards which covariate is which; "flatten" is a diagnostic for that.
build_cnn <- function(p, n_ch, pooling = "gap") {
  input <- keras_input(shape = c(p, n_ch))
  x <- input |>
    layer_conv_1d(32, 3, padding = "same", activation = "relu") |>
    layer_batch_normalization() |>
    layer_conv_1d(32, 3, padding = "same", activation = "relu") |>
    layer_dropout(0.10)
  x <- if (pooling == "gap") layer_global_average_pooling_1d(x) else
    layer_flatten(x)
  output <- x |>
    layer_dense(64, activation = "relu") |>
    layer_dropout(0.10) |>
    layer_dense(32, activation = "relu") |>
    layer_dense(16, activation = "relu") |>
    layer_dense(1)
  keras_model(input, output)
}

build_mlp <- function(input_dim) {
  keras_model_sequential(input_shape = input_dim) |>
    layer_dense(64, activation = "relu") |>
    layer_dropout(0.10) |>
    layer_dense(32, activation = "relu") |>
    layer_dense(16, activation = "relu") |>
    layer_dense(1)
}

train_and_predict <- function(model, xtr, ytr, xva, yva, x1, x0) {
  model |> compile(optimizer = optimizer_adam(NN_LEARNING_RATE), loss = "mse")
  model |> fit(
    xtr, ytr, validation_data = list(xva, yva),
    epochs = NN_EPOCHS, batch_size = NN_BATCH_SIZE, verbose = 0,
    callbacks = list(callback_early_stopping(
      monitor = "val_loss", patience = NN_PATIENCE,
      restore_best_weights = TRUE)))
  as.numeric(predict(model, x1, verbose = 0)) -
    as.numeric(predict(model, x0, verbose = 0))
}

fit_cnn <- function(rep_data, d, type, variant, seed,
                    pooling = "gap", perm = NULL) {
  set_random_seed(seed)
  cols <- if (is.null(perm)) seq_len(ncol(d$train$X)) else perm
  tens <- function(part, A) {
    make_tensor(rep_data$std[[part]][, cols], rep_data[[type]][[part]][, cols],
                A, variant)
  }
  xtr <- tens("train", d$train$A)
  model <- build_cnn(length(cols), dim(xtr)[3], pooling)
  n_te <- length(d$test$Y)
  train_and_predict(model, xtr, d$train$Y,
                    tens("val", d$val$A), d$val$Y,
                    tens("test", rep(1, n_te)), tens("test", rep(0, n_te)))
}

# Neural S-learner on standardized ("std") or normal-score ("emp") inputs
fit_slearner <- function(rep_data, d, type, seed) {
  set_random_seed(seed)
  Z <- rep_data[[type]]
  n_te <- length(d$test$Y)
  model <- build_mlp(ncol(Z$train) + 1)
  train_and_predict(model,
                    cbind(Z$train, d$train$A), d$train$Y,
                    cbind(Z$val, d$val$A), d$val$Y,
                    cbind(Z$test, rep(1, n_te)), cbind(Z$test, rep(0, n_te)))
}

############################################################
# 5. EVALUATION
############################################################

# policy_true uses the known potential-outcome means (noise free);
# policy_ipw is the estimator used in the manuscript.  [R2.3, R2.4]
policy_metrics <- function(policy, te) {
  prob <- ifelse(policy == 1, te$e, 1 - te$e)
  c(policy_true = mean(te$mu0 + policy * te$tau),
    policy_ipw = mean(te$Y * (te$A == policy) / pmax(prob, 0.05)),
    floor_rate = mean(prob < 0.05))
}

evaluate <- function(cate, te, ate_pop) {
  c(ATE = mean(cate),
    AbsBias = abs(mean(cate) - ate_pop),
    AbsBiasSample = abs(mean(cate) - mean(te$tau)),
    PEHE = sqrt(mean((cate - te$tau)^2)),
    policy_metrics(as.numeric(cate > 0), te))
}

############################################################
# 6. ONE REPLICATION
############################################################

run_replication <- function(scenario, r, ate_pop) {
  seed <- as.integer(SEED_BASE + 1000 * match(scenario, SCENARIOS) + r)
  clear_session()
  set_random_seed(seed)

  dat <- generate_data(N, P, scenario)
  idx <- sample(N)
  ntr <- round(TRAIN_PROP * N)
  nva <- round(VALID_PROP * N)
  ids <- list(train = idx[1:ntr], val = idx[ntr + 1:nva],
              test = idx[(ntr + nva + 1):N])
  d <- lapply(ids, function(i) list(
    X = dat$X[i, , drop = FALSE], Y = dat$Y[i], A = dat$A[i],
    e = dat$e[i], tau = dat$tau[i], mu0 = dat$mu0[i]))
  rd <- make_representations(lapply(d, `[[`, "X"))
  perm <- sample(P)                      # covariate-order check [R2.4]

  cates <- list(
    "NP-Bernstein-CTNN" = fit_cnn(rd, d, "bern", "full", seed),
    "NP-Empirical-CTNN" = fit_cnn(rd, d, "emp", "full", seed),
    "CNN-NoTransform" = fit_cnn(rd, d, "emp", "base", seed),
    "CNN-NoTransform-Interaction" = fit_cnn(rd, d, "emp", "base_int", seed),
    "CNN-Empirical-NoInteraction" = fit_cnn(rd, d, "emp", "no_int", seed),
    "NP-Empirical-CTNN-Permuted" =
      fit_cnn(rd, d, "emp", "full", seed, perm = perm),
    "NP-Empirical-CTNN-Flatten" =
      fit_cnn(rd, d, "emp", "full", seed, pooling = "flatten"),
    "Neural S-learner" = fit_slearner(rd, d, "std", seed),
    "Neural S-learner (normal scores)" = fit_slearner(rd, d, "emp", seed))

  cf <- causal_forest(rd$std$train, d$train$Y, d$train$A,
                      num.trees = NUM_TREES, min.node.size = MIN_NODE_SIZE,
                      seed = seed)
  cates[["Causal Forest"]] <- as.numeric(predict(cf, rd$std$test)$predictions)

  rows <- lapply(names(cates), function(m) {
    data.frame(Method = m, t(evaluate(cates[[m]], d$test, ate_pop)))
  })

  # Reference policies [R2.4]
  n_te <- length(d$test$Y)
  ref <- list("Treat all" = rep(1, n_te), "Treat none" = rep(0, n_te),
              "Oracle" = as.numeric(d$test$tau > 0))
  ref_rows <- lapply(names(ref), function(m) {
    data.frame(Method = m, t(policy_metrics(ref[[m]], d$test)))
  })

  cbind(Scenario = scenario, Replication = r, bind_rows(rows, ref_rows))
}

############################################################
# 7. RUN (resumable: finished replications are skipped)
############################################################

for (s in SCENARIOS) {
  ate_pop <- population_ate(s)
  for (r in seq_len(R)) {
    f <- file.path(OUT_DIR, "reps", sprintf("%s_%03d.rds", s, r))
    if (file.exists(f)) next
    cat(sprintf("%s: replication %d/%d\n", s, r, R))
    res <- tryCatch(run_replication(s, r, ate_pop), error = function(err) {
      cat("  ERROR:", conditionMessage(err), "\n")
      NULL
    })
    if (!is.null(res)) saveRDS(res, f)
    gc()
  }
}

############################################################
# 8. SUMMARIES
############################################################

files <- list.files(file.path(OUT_DIR, "reps"), "rds$", full.names = TRUE)
if (!length(files)) stop("No replication completed.")
results <- bind_rows(lapply(files, readRDS))

summary_table <- results |>
  group_by(Scenario, Method) |>
  summarise(n_rep = n(),
            across(c(PEHE, AbsBias, AbsBiasSample, ATE,
                     policy_true, policy_ipw, floor_rate),
                   list(mean = mean, sd = sd)),
            .groups = "drop")

# Paired differences (method minus reference) with 95% t intervals [R2.4]
paired_diff <- function(reference) {
  ref <- results |>
    filter(Method == reference) |>
    select(Scenario, Replication, ref_PEHE = PEHE, ref_value = policy_true)
  results |>
    filter(!is.na(PEHE), Method != reference) |>
    inner_join(ref, by = c("Scenario", "Replication")) |>
    mutate(PEHE = PEHE - ref_PEHE, Value = policy_true - ref_value) |>
    group_by(Scenario, Method) |>
    summarise(
      n_rep = n(),
      dPEHE = mean(PEHE),
      dPEHE_half = qt(0.975, n() - 1) * sd(PEHE) / sqrt(n()),
      dValue = mean(Value),
      dValue_half = qt(0.975, n() - 1) * sd(Value) / sqrt(n()),
      .groups = "drop") |>
    mutate(Reference = reference)
}
paired <- bind_rows(paired_diff("NP-Empirical-CTNN"),
                    paired_diff("NP-Bernstein-CTNN"))

write.csv(results, file.path(OUT_DIR, "all_replications.csv"), row.names = FALSE)
write.csv(summary_table, file.path(OUT_DIR, "summary.csv"), row.names = FALSE)
write.csv(paired, file.path(OUT_DIR, "paired_differences.csv"),
          row.names = FALSE)

p_pehe <- ggplot(filter(results, !is.na(PEHE)), aes(Method, PEHE)) +
  geom_boxplot(outlier.size = 0.6) +
  facet_wrap(~ Scenario, scales = "free_x") +
  coord_flip() +
  theme_minimal(base_size = 10) +
  labs(x = NULL, y = "PEHE")
ggsave(file.path(OUT_DIR, "pehe_by_scenario.pdf"), p_pehe,
       width = 13, height = 8)

# Software versions [R1.8]
writeLines(c(
  capture.output(sessionInfo()),
  paste("TensorFlow:", tf$`__version__`),
  paste("Keras:", reticulate::import("keras")$`__version__`),
  capture.output(reticulate::py_config())),
  file.path(OUT_DIR, "software_versions.txt"))

print(as.data.frame(summary_table[, c("Scenario", "Method", "n_rep",
                                      "PEHE_mean", "PEHE_sd",
                                      "policy_true_mean")]), digits = 4)
cat("\nDone. Output in", OUT_DIR, "\n")
