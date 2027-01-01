################################################################################
# 02_RealData_NP_CTNN_revised.R   (JSCS revision, manuscript 269861339)
# Data: Criteo Uplift v2.1
#   https://ailab.criteo.com/criteo-uplift-prediction-dataset/        [R2.5]
#
# Usage:
#   Rscript 02_RealData_NP_CTNN_revised.R quick   # small trial run
#   Rscript 02_RealData_NP_CTNN_revised.R         # full study
#
# TARGET POPULATION [R2.2]: the users in the released v2.1 file. The release
# pools randomized incrementality tests and was subsampled non-uniformly, so
# results do not describe the original campaigns' effect sizes.
#
# DESIGNS (all evaluated on the SAME random test sample):
#   random                 simple random training sample (primary analysis)
#   stratified_weighted    equal numbers per visit/conversion stratum, with
#                          inverse selection-probability weights
#   stratified_unweighted  the previous design, kept only to show its effect
################################################################################

Sys.setenv(CUDA_VISIBLE_DEVICES = "-1")

suppressPackageStartupMessages({
  library(keras3)
  library(tensorflow)
  library(data.table)
  library(dplyr)
  library(ggplot2)
  library(grf)
})

args <- commandArgs(trailingOnly = TRUE)
MODE <- if (length(args)) args[1] else "full"
stopifnot(MODE %in% c("full", "quick"))
quick <- MODE == "quick"

############################################################
# 1. SETTINGS
############################################################

DATA_FILE <- "criteo-uplift-v2.1.csv"
OUTCOME <- "conversion"        # set to "visit" for a secondary analysis

# About 0.29% of users convert, so N = 1000 gives only about 3 conversions.
N_TRAIN <- if (quick) 6000 else 70000
N_VALID <- if (quick) 1500 else 15000
N_TEST  <- if (quick) 20000 else 200000
N_NUIS  <- if (quick) 20000 else 200000   # propensity model only
N_REPS  <- if (quick) 2 else 100
SEED_BASE <- 20260822

NN_EPOCHS <- 80
NN_BATCH_SIZE <- 128
NN_PATIENCE <- 10
NN_LEARNING_RATE <- 0.001
NUM_TREES <- 1000
MIN_NODE_SIZE <- 10
BERNSTEIN_MAX_DEGREE <- 200    # m = min(ceiling(n^(2/3)), this)
MIN_PROPENSITY <- 0.05

DESIGNS <- c("random", "stratified_weighted", "stratified_unweighted")

OUT_DIR <- paste0("criteo_", OUTCOME, "_", MODE)
dir.create(file.path(OUT_DIR, "reps"), recursive = TRUE, showWarnings = FALSE)

############################################################
# 2. DATA AND POPULATION DIAGNOSTICS
############################################################

features <- paste0("f", 0:11)
D <- fread(DATA_FILE, select = c(features, "treatment", "visit", "conversion"))
Xall <- as.matrix(D[, ..features])
A <- as.integer(D$treatment)
Y <- as.integer(D[[OUTCOME]])
stratum <- ifelse(D$conversion == 1, 3L, ifelse(D$visit == 1, 2L, 1L))
rm(D); gc()
NPOP <- length(Y)
stopifnot(all(is.finite(Xall)), all(A %in% 0:1), all(Y %in% 0:1))
strata_rows <- split(seq_len(NPOP), stratum)
pop_share <- lengths(strata_rows) / NPOP

# Covariate balance: checks whether a constant treatment probability holds
m1 <- colMeans(Xall[A == 1, ]); m0 <- colMeans(Xall[A == 0, ])
smd <- (m1 - m0) / apply(Xall, 2, sd)
write.csv(data.frame(feature = features, std_mean_diff = smd),
          file.path(OUT_DIR, "balance.csv"), row.names = FALSE)
write.csv(data.frame(
  n = NPOP, treated = mean(A), outcome_rate = mean(Y),
  diff_in_means = mean(Y[A == 1]) - mean(Y[A == 0])),
  file.path(OUT_DIR, "population_summary.csv"), row.names = FALSE)

############################################################
# 3. TRANSFORMATIONS (training data only)
############################################################

# Corrected Bernstein-smoothed distribution function [R2.1]:
#   F_m(v) = sum_k F_n(k/m) choose(m,k) v^k (1-v)^(m-k),
#   v = pnorm((x - median) / robust scale)
bernstein_fit <- function(Xtr) {
  m <- min(ceiling(nrow(Xtr)^(2 / 3)), BERNSTEIN_MAX_DEGREE)
  med <- apply(Xtr, 2, median)
  sc <- apply(Xtr, 2, IQR) / 1.349
  sdx <- apply(Xtr, 2, sd)
  sc <- ifelse(sc > 1e-8, sc, ifelse(sdx > 1e-8, sdx, 1))
  Fk <- sapply(seq_len(ncol(Xtr)), function(j)
    ecdf(pnorm((Xtr[, j] - med[j]) / sc[j]))((0:m) / m))
  list(m = m, med = med, sc = sc, Fk = Fk)
}

bernstein_cdf <- function(X, fit, chunk = 20000) {
  sapply(seq_len(ncol(X)), function(j) {
    v <- pnorm((X[, j] - fit$med[j]) / fit$sc[j])
    parts <- split(v, ceiling(seq_along(v) / chunk))
    unlist(lapply(parts, function(u) {
      B <- outer(u, 0:fit$m, function(u, k) dbinom(k, fit$m, u))
      drop(B %*% fit$Fk[, j])
    }), use.names = FALSE)
  })
}

midrank_cdf <- function(X, Xtr) {
  sapply(seq_len(ncol(X)), function(j) {
    s <- sort(Xtr[, j])
    (findInterval(X[, j], s) +
       findInterval(X[, j], s, left.open = TRUE)) / (2 * length(s))
  })
}

scale_by_train <- function(L) {
  ctr <- colMeans(L$train)
  sc <- apply(L$train, 2, sd)
  sc[!is.finite(sc) | sc < 1e-8] <- 1
  lapply(L, function(M) sweep(sweep(M, 2, ctr, "-"), 2, sc, "/"))
}

make_representations <- function(X) {
  n <- nrow(X$train)
  score <- function(U) qnorm(pmin(pmax(U, 1 / (2 * n)), 1 - 1 / (2 * n)))
  bf <- bernstein_fit(X$train)
  list(std  = scale_by_train(X),
       bern = scale_by_train(lapply(X, function(M) score(bernstein_cdf(M, bf)))),
       emp  = scale_by_train(lapply(X, function(M) score(midrank_cdf(M, X$train)))))
}

############################################################
# 4. NETWORKS
############################################################

make_tensor <- function(S, U, a, variant) {
  Am <- matrix(a, nrow(S), ncol(S))
  ch <- switch(variant,
    full     = list(S, U, Am, Am * U),
    base_int = list(S, Am, Am * S))     # no transformed channels [R2.4]
  array(unlist(ch), dim = c(nrow(S), ncol(S), length(ch)))
}

build_cnn <- function(p, n_ch) {
  input <- keras_input(shape = c(p, n_ch))
  output <- input |>
    layer_conv_1d(32, 3, padding = "same", activation = "relu") |>
    layer_batch_normalization() |>
    layer_conv_1d(32, 3, padding = "same", activation = "relu") |>
    layer_dropout(0.10) |>
    layer_global_average_pooling_1d() |>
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

train_and_predict <- function(model, xtr, d, xva, x1, x0) {
  model |> compile(optimizer = optimizer_adam(NN_LEARNING_RATE), loss = "mse")
  model |> fit(
    xtr, d$train$Y, sample_weight = d$train$w,
    validation_data = list(xva, d$val$Y, d$val$w),
    epochs = NN_EPOCHS, batch_size = NN_BATCH_SIZE, verbose = 0,
    callbacks = list(callback_early_stopping(
      monitor = "val_loss", patience = NN_PATIENCE,
      restore_best_weights = TRUE)))
  cate <- as.numeric(predict(model, x1, batch_size = 4096, verbose = 0)) -
          as.numeric(predict(model, x0, batch_size = 4096, verbose = 0))
  stopifnot(all(is.finite(cate)))
  cate
}

fit_cnn <- function(rd, d, type, variant, seed) {
  set_random_seed(seed)
  tens <- function(part, a)
    make_tensor(rd$std[[part]], rd[[type]][[part]], a, variant)
  xtr <- tens("train", d$train$A)
  model <- build_cnn(ncol(rd$std$train), dim(xtr)[3])
  n_te <- nrow(rd$std$test)
  train_and_predict(model, xtr, d, tens("val", d$val$A),
                    tens("test", rep(1, n_te)), tens("test", rep(0, n_te)))
}

fit_slearner <- function(rd, d, type, seed) {
  set_random_seed(seed)
  Z <- rd[[type]]
  n_te <- nrow(Z$test)
  model <- build_mlp(ncol(Z$train) + 1)
  train_and_predict(model, cbind(Z$train, d$train$A), d,
                    cbind(Z$val, d$val$A),
                    cbind(Z$test, rep(1, n_te)), cbind(Z$test, rep(0, n_te)))
}

############################################################
# 5. EVALUATION [R2.3, R2.4]
############################################################

# e = P(A = 1 | X) from an independent random sample, never from the test set
policy_value <- function(policy, y, a, e) {
  prob <- ifelse(policy == 1, e, 1 - e)
  w <- (a == policy) / pmax(prob, MIN_PROPENSITY)
  c(value = mean(w * y), value_hajek = sum(w * y) / sum(w),
    floor_rate = mean(prob < MIN_PROPENSITY))
}

evaluate <- function(method, policy, cate, te, e_x, e_const) {
  v <- policy_value(policy, te$Y, te$A, e_x)
  data.frame(
    Method = method,
    Estimated_ATE = if (is.null(cate)) NA_real_ else mean(cate),
    share_treated = mean(policy),
    PolicyValue = v[["value"]],
    PolicyValue_Hajek = v[["value_hajek"]],
    PolicyValue_const_e =
      policy_value(policy, te$Y, te$A, e_const)[["value"]],
    floor_rate = v[["floor_rate"]])
}

############################################################
# 6. SAMPLING AND ONE REPLICATION
############################################################

take <- function(i, w = rep(1, length(i)))
  list(X = Xall[i, , drop = FALSE], Y = Y[i], A = A[i], w = w)

sample_design <- function(design, random_ids, held) {
  if (design == "random")
    return(list(train = take(random_ids$train), val = take(random_ids$val)))
  n_g <- c(train = N_TRAIN, val = N_VALID) %/% 3
  picks <- lapply(strata_rows, function(rows)
    sample(setdiff(rows, held), sum(n_g)))
  part <- function(name, pos) {
    i <- unlist(lapply(picks, `[`, pos), use.names = FALSE)
    share <- as.numeric(pop_share[as.character(stratum[i])])
    w <- if (design == "stratified_weighted") share / (1 / 3) else
      rep(1, length(i))
    o <- sample(length(i))
    take(i[o], w[o] / mean(w))
  }
  list(train = part("train", seq_len(n_g[["train"]])),
       val = part("val", n_g[["train"]] + seq_len(n_g[["val"]])))
}

run_replication <- function(r) {
  seed <- as.integer(SEED_BASE + r)
  set.seed(seed)

  # Disjoint random samples: test, nuisance, random train, random validation
  sizes <- c(test = N_TEST, nuis = N_NUIS, train = N_TRAIN, val = N_VALID)
  ids <- split(sample.int(NPOP, sum(sizes)),
               factor(rep(names(sizes), sizes), levels = names(sizes)))
  te <- take(ids$test)

  # Treatment probability: logistic model versus a constant
  nd <- data.frame(A = A[ids$nuis], Xall[ids$nuis, ])
  g1 <- glm(A ~ ., binomial(), nd)
  g0 <- glm(A ~ 1, binomial(), nd)
  e_const <- mean(nd$A)
  e_of <- function(X) as.numeric(
    predict(g1, data.frame(X), type = "response"))
  e_te <- e_of(te$X)
  e_diag <- data.frame(
    e_const = e_const, e_sd = sd(e_te), e_min = min(e_te), e_max = max(e_te),
    lr_p = anova(g0, g1, test = "Chisq")[2, "Pr(>Chi)"])

  one_design <- function(design) {
    set.seed(seed + 100000L * match(design, DESIGNS))
    clear_session()
    tv <- sample_design(design, ids, c(ids$test, ids$nuis))
    d <- list(train = tv$train, val = tv$val)
    rd <- make_representations(
      list(train = d$train$X, val = d$val$X, test = te$X))

    cates <- list(
      "NP-Bernstein-CTNN" = fit_cnn(rd, d, "bern", "full", seed),
      "NP-Empirical-CTNN" = fit_cnn(rd, d, "emp", "full", seed),
      "CNN-NoTransform-Interaction" = fit_cnn(rd, d, "emp", "base_int", seed),
      "Neural S-learner" = fit_slearner(rd, d, "std", seed),
      "Neural S-learner (normal scores)" = fit_slearner(rd, d, "emp", seed))

    cf_args <- list(X = rd$std$train, Y = d$train$Y, W = d$train$A,
                    num.trees = NUM_TREES, min.node.size = MIN_NODE_SIZE,
                    seed = seed)
    if (design != "stratified_unweighted") {
      cf_args$W.hat <- e_of(d$train$X)
      cf_args$sample.weights <- d$train$w
    }
    cf <- do.call(causal_forest, cf_args)
    cates[["Causal Forest"]] <-
      as.numeric(predict(cf, rd$std$test)$predictions)

    rows <- bind_rows(lapply(names(cates), function(m)
      evaluate(m, as.numeric(cates[[m]] > 0), cates[[m]], te, e_te, e_const)))
    ref <- bind_rows(
      evaluate("Treat all", rep(1, N_TEST), NULL, te, e_te, e_const),
      evaluate("Treat none", rep(0, N_TEST), NULL, te, e_te, e_const))

    cbind(Replication = r, Design = design,
          bind_rows(rows, ref), e_diag,
          train_outcomes = sum(d$train$Y),
          test_outcomes = sum(te$Y),
          ess = sum(d$train$w)^2 / sum(d$train$w^2))
  }

  bind_rows(lapply(DESIGNS, one_design))
}

############################################################
# 7. RUN (resumable)
############################################################

for (r in seq_len(N_REPS)) {
  f <- file.path(OUT_DIR, "reps", sprintf("rep_%03d.rds", r))
  if (file.exists(f)) next
  cat(sprintf("Replication %d/%d\n", r, N_REPS))
  saveRDS(run_replication(r), f)
  gc()
}

############################################################
# 8. SUMMARIES
############################################################

results <- bind_rows(lapply(
  list.files(file.path(OUT_DIR, "reps"), "rds$", full.names = TRUE), readRDS))

summary_table <- results |>
  group_by(Design, Method) |>
  summarise(n_rep = n(),
            across(c(Estimated_ATE, share_treated, PolicyValue,
                     PolicyValue_Hajek, PolicyValue_const_e, floor_rate),
                   list(mean = mean, sd = sd)),
            .groups = "drop")

# Paired difference from "Treat all" within each replication and design.
# Replications resample one dataset, so describe the spread with quantiles.
paired <- results |>
  inner_join(results |> filter(Method == "Treat all") |>
               select(Replication, Design, ref = PolicyValue_Hajek),
             by = c("Replication", "Design")) |>
  filter(Method != "Treat all") |>
  group_by(Design, Method) |>
  summarise(mean_diff = mean(PolicyValue_Hajek - ref),
            q025 = quantile(PolicyValue_Hajek - ref, 0.025),
            q975 = quantile(PolicyValue_Hajek - ref, 0.975),
            .groups = "drop")

write.csv(results, file.path(OUT_DIR, "all_replications.csv"), row.names = FALSE)
write.csv(summary_table, file.path(OUT_DIR, "summary.csv"), row.names = FALSE)
write.csv(paired, file.path(OUT_DIR, "paired_vs_treat_all.csv"),
          row.names = FALSE)

p <- ggplot(results, aes(Method, PolicyValue_Hajek)) +
  geom_boxplot(outlier.size = 0.6) +
  facet_wrap(~ Design, scales = "free_x") +
  coord_flip() +
  theme_minimal(base_size = 10) +
  labs(x = NULL, y = "Policy value (self-normalized IPW)")
ggsave(file.path(OUT_DIR, "policy_value.pdf"), p, width = 13, height = 5)

writeLines(c(capture.output(sessionInfo()),
             paste("TensorFlow:", tf$`__version__`),
             paste("Keras:", reticulate::import("keras")$`__version__`),
             capture.output(reticulate::py_config())),
           file.path(OUT_DIR, "software_versions.txt"))

print(as.data.frame(summary_table[, c("Design", "Method", "n_rep",
                                      "PolicyValue_Hajek_mean")]), digits = 4)
cat("\nDone. Output in", OUT_DIR, "\n")
