###############################################################################
# Revised simulation study: multichannel functional confounders + AIPW
# (fully simulated data; no MIMIC-IV data are used in this script)
###############################################################################
rm(list = ls())

SEED      <- 20260828
R_REPS    <- 100L    # use 2 for a first test run
N_CORES   <- max(1L, parallel::detectCores() - 1L)
USE_XGB   <- FALSE   # TRUE: add XGBoost nuisances (package "xgboost")
USE_TORCH <- FALSE   # TRUE: add a real CNN-LSTM (package "torch")
N_FOLDS   <- 2L
L <- 30L; P <- 5L; K <- 5L
CLIP <- c(0.025, 0.975)
FVE  <- 0.95; MAX_PC <- 30L
OUT  <- "results_revision"
dir.create(OUT, showWarnings = FALSE)

pkgs <- c("glmnet", "ggplot2", if (USE_XGB) "xgboost", if (USE_TORCH) "torch")
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
library(glmnet); library(ggplot2)

## ---- 1. Data generation ----------------------------------------------------
# Basis orthonormal under <f,g> = mean(f*g) (Gram-Schmidt via QR)
make_basis <- function(L) {
  t <- (seq_len(L) - 0.5) / L
  raw <- cbind(sin(2*pi*t), cos(2*pi*t), sin(4*pi*t), cos(4*pi*t), t - 0.5)
  B <- qr.Q(qr(raw)) * sqrt(L)
  stopifnot(max(abs(crossprod(B) / L - diag(ncol(B)))) < 1e-8)
  B
}

channel_cor <- function(structure, rho, P) {
  d <- abs(outer(seq_len(P), seq_len(P), "-"))
  C <- switch(structure,
    equi  = matrix(rho, P, P),
    chain = rho^d,
    block = rho * outer(seq_len(P) <= 2, seq_len(P) <= 2, "=="))
  diag(C) <- 1
  C
}

# signal = "shared":   confounding lies in the cross-channel mean
# signal = "specific": confounding lies in channel-minus-mean contrasts
gen_data <- function(N, rho, structure, signal) {
  B <- make_basis(L)
  lam <- c(1.0, 0.7, 0.5, 0.3, 0.2)
  C <- channel_cor(structure, rho, P)
  R <- chol(C)
  X <- array(0, c(N, L, P)); S <- array(0, c(N, P, K))
  for (k in seq_len(K))
    S[, , k] <- sqrt(lam[k]) * matrix(rnorm(N * P), N, P) %*% R
  for (p in seq_len(P))
    X[, , p] <- S[, p, ] %*% t(B) / sqrt(sum(lam))   # population scaling

  # z_k has mean 0 and variance 1 in every scenario
  z <- sapply(seq_len(K), function(k) {
    w <- if (signal == "shared") rep(1/P, P) else replace(rep(-1/P, P), k, 1 - 1/P)
    drop(S[, , k] %*% w) / sqrt(lam[k] * drop(t(w) %*% C %*% w))
  })

  lp  <- 0.5*z[,1] - 0.4*z[,2] + 0.3*z[,3] - 0.2*(z[,4]^2 - 1)
  e   <- pmin(pmax(plogis(lp), CLIP[1]), CLIP[2])
  A   <- rbinom(N, 1, e)
  mu0 <- 0.8*z[,1] + 0.5*z[,2] - 0.4*z[,3] + 0.3*(z[,4]^2 - 1)
  tau <- 1 + 0.5*z[,1] - 0.4*z[,2] + 0.3*z[,3] - 0.2*z[,5]
  Y   <- mu0 + A * tau + rnorm(N, sd = 0.5)
  list(X = X, A = A, Y = Y, tau = tau, e = e, z = z, ATE = 1)  # population ATE
}

## ---- 2. Representations (everything estimated on the training fold) --------
scale_channels <- function(Xtr, Xte) {
  for (p in seq_len(dim(Xtr)[3])) {
    m <- mean(Xtr[, , p]); s <- sd(as.vector(Xtr[, , p]))
    Xtr[, , p] <- (Xtr[, , p] - m) / s
    Xte[, , p] <- (Xte[, , p] - m) / s
  }
  list(tr = Xtr, te = Xte)
}

# Channel graph: absolute partial correlations estimated from training data
estimate_graph <- function(Xtr) {
  Th <- solve(cor(matrix(Xtr, ncol = P)) + diag(1e-3, P))
  W <- abs(-cov2cor(Th)); diag(W) <- 0
  W
}
norm_adj <- function(W) {
  d <- rowSums(W); Di <- diag(ifelse(d > 0, 1/sqrt(d), 0))
  Di %*% W %*% Di
}
graph_operator <- function(type, W, gamma = 1) {
  eig <- eigen(diag(P) - norm_adj(W), symmetric = TRUE)
  U <- eig$vectors
  switch(type,
    gft_only = U,   # pure rotation (sanity check: should match no filtering)
    lowpass  = U %*% diag(1 / (1 + gamma * pmax(eig$values, 0))) %*% t(U),
    gcn      = norm_adj(W + diag(P)))   # renormalized graph convolution
}
apply_channels <- function(X, H) array(matrix(X, ncol = P) %*% H, dim(X))

# Second-difference roughness penalty along segment position
smooth_segments <- function(X, lambda = 1) {
  D <- diff(diag(L), differences = 2)
  S <- solve(diag(L) + lambda * crossprod(D))
  for (p in seq_len(P)) X[, , p] <- X[, , p] %*% S
  X
}

fpca_scores <- function(Xtr, Xte) {
  M1 <- matrix(Xtr, nrow = dim(Xtr)[1]); M2 <- matrix(Xte, nrow = dim(Xte)[1])
  pc <- prcomp(M1, center = TRUE, scale. = FALSE)
  nv <- which(cumsum(pc$sdev^2) / sum(pc$sdev^2) >= FVE)[1]
  nv <- max(2L, min(nv, MAX_PC))
  list(tr = pc$x[, 1:nv, drop = FALSE],
       te = predict(pc, M2)[, 1:nv, drop = FALSE])
}

## ---- 3. Optional CNN-LSTM representation -----------------------------------
# Conv1d(P->16, width 3) - ReLU - MaxPool(2) - LSTM(16) - Dense(8) - 3 heads
# (propensity, Y0, Y1). Adam lr 0.005, batch 64, <=100 epochs, patience 10.
cnn_lstm_scores <- function(Xtr, Xte, A, Y) {
  library(torch)
  torch_set_num_threads(1)
  torch_manual_seed(sample.int(1e6, 1))
  Net <- nn_module(
    initialize = function() {
      self$conv <- nn_conv1d(P, 16, kernel_size = 3, padding = 1)
      self$lstm <- nn_lstm(16, 16, batch_first = TRUE)
      self$fc <- nn_linear(16, 8)
      self$hp <- nn_linear(8, 1); self$h0 <- nn_linear(8, 1); self$h1 <- nn_linear(8, 1)
    },
    encode = function(x) {
      h <- nnf_max_pool1d(nnf_relu(self$conv(x)), 2)$permute(c(1, 3, 2))
      o <- self$lstm(h)[[1]]
      nnf_relu(self$fc(o[, o$size(2), ]))
    },
    forward = function(x) {
      z <- self$encode(x)
      list(self$hp(z)$squeeze(2), self$h0(z)$squeeze(2), self$h1(z)$squeeze(2))
    })
  x <- torch_tensor(aperm(Xtr, c(1, 3, 2)))
  a <- torch_tensor(as.numeric(A)); y <- torch_tensor(as.numeric(Y))
  net <- Net(); opt <- optim_adam(net$parameters, lr = 0.005, weight_decay = 1e-4)
  val <- sample.int(length(A), floor(0.2 * length(A)))
  fit <- setdiff(seq_along(A), val)
  loss_fn <- function(i) {
    o <- net(x[i, , , drop = FALSE])
    mu <- a[i] * o[[3]] + (1 - a[i]) * o[[2]]
    nnf_mse_loss(mu, y[i]) + nnf_binary_cross_entropy_with_logits(o[[1]], a[i])
  }
  best <- Inf; wait <- 0; state <- NULL
  for (epoch in 1:100) {
    net$train()
    for (b in split(sample(fit), ceiling(seq_along(fit) / 64))) {
      opt$zero_grad(); loss <- loss_fn(b); loss$backward(); opt$step()
    }
    net$eval()
    with_no_grad({ v <- loss_fn(val)$item() })
    if (v < best) {
      best <- v; wait <- 0
      state <- lapply(net$state_dict(), function(s) s$clone())
    } else wait <- wait + 1
    if (wait >= 10) break
  }
  net$load_state_dict(state); net$eval()
  with_no_grad({
    tr <- as_array(net$encode(x))
    te <- as_array(net$encode(torch_tensor(aperm(Xte, c(1, 3, 2)))))
  })
  list(tr = tr, te = te)
}

## ---- 4. Nuisance models (outcome fitted separately by arm) -----------------
nuisance <- function(Ztr, Zte, A, Y, learner = "glmnet") {
  if (learner == "glmnet") {
    fit <- function(X, y, fam, new) as.numeric(predict(
      cv.glmnet(X, y, family = fam, alpha = 0.5, nfolds = 5),
      newx = new, s = "lambda.min", type = "response"))
  } else {
    # fixed, shallow settings; report them in the paper
    fit <- function(X, y, fam, new) {
      obj <- if (fam == "binomial") "binary:logistic" else "reg:squarederror"
      m <- xgboost::xgb.train(
        params = list(objective = obj, max_depth = 2, eta = 0.05,
                      subsample = 0.8, nthread = 1),
        data = xgboost::xgb.DMatrix(X, label = y), nrounds = 200)
      as.numeric(predict(m, xgboost::xgb.DMatrix(new)))
    }
  }
  list(e  = fit(Ztr, A, "binomial", Zte),
       m1 = fit(Ztr[A == 1, , drop = FALSE], Y[A == 1], "gaussian", Zte),
       m0 = fit(Ztr[A == 0, , drop = FALSE], Y[A == 0], "gaussian", Zte))
}

## ---- 5. Estimators ---------------------------------------------------------
METHODS <- c("Naive", "Oracle-AIPW", "Raw-AIPW", "FPCA-IPW", "FPCA-OR",
             "FPCA-AIPW", "Smooth-FPCA-AIPW", "GFT-only-AIPW",
             "LowPass-FPCA-AIPW", "GCN-FPCA-AIPW",
             if (USE_XGB) "FPCA-AIPW-XGB",
             if (USE_TORCH) c("CNN-LSTM-AIPW", "LowPass-CNN-LSTM-AIPW",
                              "GCN-CNN-LSTM-AIPW"))

represent <- function(method, Xtr, Xte, A, Y) {
  s <- scale_channels(Xtr, Xte)
  op <- if (grepl("^GFT-only", method)) "gft_only" else
        if (grepl("^LowPass", method)) "lowpass" else
        if (grepl("^GCN", method)) "gcn" else NULL
  if (!is.null(op)) {
    H <- graph_operator(op, estimate_graph(s$tr))
    s <- list(tr = apply_channels(s$tr, H), te = apply_channels(s$te, H))
  }
  if (grepl("^Smooth", method))
    s <- list(tr = smooth_segments(s$tr), te = smooth_segments(s$te))
  if (grepl("CNN-LSTM", method)) return(cnn_lstm_scores(s$tr, s$te, A, Y))
  if (method == "Raw-AIPW")
    return(list(tr = matrix(s$tr, nrow = length(A)),
                te = matrix(s$te, nrow = dim(s$te)[1])))
  fpca_scores(s$tr, s$te)
}

estimate <- function(method, d, folds) {
  N <- length(d$A)
  if (method == "Naive") {
    y1 <- d$Y[d$A == 1]; y0 <- d$Y[d$A == 0]
    est <- mean(y1) - mean(y0)
    se <- sqrt(var(y1)/length(y1) + var(y0)/length(y0))
    e <- m1 <- m0 <- rep(NA_real_, N)
  } else {
    e <- m1 <- m0 <- numeric(N)
    for (k in seq_len(N_FOLDS)) {
      tr <- which(folds != k); te <- which(folds == k)
      Z <- if (method == "Oracle-AIPW") {
        V <- cbind(d$z, d$z[, 4]^2); list(tr = V[tr, ], te = V[te, ])
      } else represent(method, d$X[tr, , , drop = FALSE],
                       d$X[te, , , drop = FALSE], d$A[tr], d$Y[tr])
      f <- nuisance(Z$tr, Z$te, d$A[tr], d$Y[tr],
                    if (grepl("XGB", method)) "xgb" else "glmnet")
      e[te] <- f$e; m1[te] <- f$m1; m0[te] <- f$m0
    }
    e <- pmin(pmax(e, CLIP[1]), CLIP[2])
    phi <- switch(method,
      "FPCA-IPW" = d$A*d$Y/e - (1 - d$A)*d$Y/(1 - e),
      "FPCA-OR"  = m1 - m0,
      m1 - m0 + d$A*(d$Y - m1)/e - (1 - d$A)*(d$Y - m0)/(1 - e))
    est <- mean(phi)
    # No simple valid SE for the plug-in IPW / outcome-regression versions
    se <- if (method %in% c("FPCA-IPW", "FPCA-OR")) NA_real_ else sd(phi)/sqrt(N)
  }
  ess <- function(w) sum(w)^2 / sum(w^2)
  is_naive <- method == "Naive"
  data.frame(
    Method = method, Est = est, SE = se,
    Cover = as.numeric(abs(est - d$ATE) <= 1.96 * se),
    Width = 3.92 * se,
    PEHE = if (is_naive || method == "FPCA-IPW") NA else sqrt(mean((m1 - m0 - d$tau)^2)),
    Outcome_RMSE = if (is_naive || method == "FPCA-IPW") NA else
      sqrt(mean((d$Y - ifelse(d$A == 1, m1, m0))^2)),
    ESS_treated = if (is_naive) NA else ess(1 / e[d$A == 1]),
    ESS_control = if (is_naive) NA else ess(1 / (1 - e[d$A == 0])),
    e_q05 = if (is_naive) NA else unname(quantile(e, 0.05)),
    e_q95 = if (is_naive) NA else unname(quantile(e, 0.95)))
}

## ---- 6. Scenarios and Monte Carlo ------------------------------------------
# Baseline, then vary one factor at a time, for both signal types
base <- data.frame(N = 1000, rho = 0.85, structure = "equi")
grid <- rbind(base,
              transform(base, N = 500),  transform(base, N = 2000),
              transform(base, rho = 0.2), transform(base, rho = 0.5),
              transform(base, structure = "chain"),
              transform(base, structure = "block"))
scen <- merge(grid, data.frame(signal = c("shared", "specific")))

one_rep <- function(r, s) {
  set.seed(SEED + r)
  d <- gen_data(s$N, s$rho, s$structure, s$signal)
  folds <- sample(rep(seq_len(N_FOLDS), length.out = s$N))
  do.call(rbind, lapply(METHODS, function(m) {
    set.seed(SEED + 10000 + r)          # same CV randomness for every method
    cbind(s, Rep = r, estimate(m, d, folds), row.names = NULL)
  }))
}

cl <- parallel::makeCluster(N_CORES)
invisible(parallel::clusterEvalQ(cl, library(glmnet)))
parallel::clusterExport(cl, ls())
raw <- list()
for (j in seq_len(nrow(scen))) {
  raw[[j]] <- do.call(rbind, parallel::parLapply(cl, seq_len(R_REPS), one_rep,
                                                 s = scen[j, ]))
  saveRDS(raw[[j]], file.path(OUT, sprintf("scenario_%02d.rds", j)))
  cat("Finished scenario", j, "of", nrow(scen), "\n")
}
parallel::stopCluster(cl)
raw <- do.call(rbind, raw)

## ---- 7. Summaries, table and figure (all computed from the results) --------
keys <- c("signal", "structure", "rho", "N", "Method")
summ <- do.call(rbind, lapply(split(raw, raw[keys], drop = TRUE), function(x) {
  err <- x$Est - 1
  cbind(x[1, keys],
        Bias = mean(err), Abs_Bias_of_Mean = abs(mean(err)),
        MCSE_Bias = sd(err) / sqrt(nrow(x)),
        ATE_RMSE = sqrt(mean(err^2)),
        Emp_SD = sd(x$Est), Mean_SE = mean(x$SE),
        Coverage = mean(x$Cover), CI_Width = mean(x$Width),
        PEHE = mean(x$PEHE), Outcome_RMSE = mean(x$Outcome_RMSE),
        ESS_treated = mean(x$ESS_treated), ESS_control = mean(x$ESS_control),
        e_q05 = mean(x$e_q05), e_q95 = mean(x$e_q95))
}))
write.csv(raw,  file.path(OUT, "replications.csv"), row.names = FALSE)
write.csv(summ, file.path(OUT, "summary.csv"), row.names = FALSE)

pd <- summ[summ$N == 1000 & summ$structure == "equi", ]
pd$Method <- factor(pd$Method, levels = METHODS)
fig <- ggplot(pd, aes(Method, ATE_RMSE, colour = factor(rho))) +
  geom_point(size = 2) + facet_wrap(~ signal) + coord_flip() +
  labs(x = NULL, y = "RMSE of ATE estimate", colour = expression(rho)) +
  theme_bw()
ggsave(file.path(OUT, "Fig_simulation.pdf"), fig, width = 9, height = 5)
writeLines(capture.output(sessionInfo()), file.path(OUT, "sessionInfo.txt"))
