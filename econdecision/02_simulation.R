# Sequential simulation with a known optimal policy.
#   s' = rho*s + kappa*a + noise                 (action changes the future)
#   r  = a*(tau(x) - cost) + 0.2*x - delta*s + noise
#   x ~ N(0,1) iid,  tau(x) = 0.5 + 0.5*x
# Reward is linear in s, so the optimal rule is exact:
#   treat iff tau(x) - cost > gamma*delta*kappa / (1 - gamma*rho)
# kappa = 0 is the negative control: sequential methods should not win.
suppressPackageStartupMessages({library(ranger)})

GAMMA <- 0.95; RHO <- 0.8; DELTA <- 0.15; COST <- 0.05
KAPPAS <- c(0, 0.5, 1); N_REP <- 100; N_TRAJ <- 200; T_LEN <- 50
FQI_ITER <- 60; RUN_DQN <- TRUE; DQN_STEPS <- 5000
OUT <- "results_sim"; dir.create(OUT, showWarnings = FALSE)
tau <- function(x) 0.5 + 0.5 * x

simulate <- function(kappa, seed) {
  set.seed(seed)
  s <- rnorm(N_TRAJ); x <- rnorm(N_TRAJ)
  out <- vector("list", T_LEN)
  for (t in seq_len(T_LEN)) {
    a <- rbinom(N_TRAJ, 1, pmin(pmax(plogis(0.8 * x - 0.3 * s), .05), .95))
    r <- a * (tau(x) - COST) + 0.2 * x - DELTA * s + rnorm(N_TRAJ, 0, 0.2)
    s2 <- RHO * s + kappa * a + rnorm(N_TRAJ, 0, 0.25)
    x2 <- rnorm(N_TRAJ)
    out[[t]] <- data.frame(s, x, a, r, s2, x2)
    s <- s2; x <- x2
  }
  do.call(rbind, out)
}

# True discounted value of a policy, by rollout with common random numbers.
true_value <- function(policy, kappa, n = 4000, horizon = 150) {
  set.seed(999)
  s <- rnorm(n); x <- rnorm(n); v <- numeric(n)
  for (t in seq_len(horizon)) {
    a <- policy(s, x)
    v <- v + GAMMA^(t - 1) * (a * (tau(x) - COST) + 0.2 * x - DELTA * s)
    s <- RHO * s + kappa * a + rnorm(n, 0, 0.25)
    x <- rnorm(n)
  }
  mean(v)
}

# One forest per action. iter = 1 is the myopic learner; iter > 1 is
# fitted Q-iteration on logged transitions (no counterfactual next states).
fit_q <- function(d, iter, seed) {
  Z <- d[, c("s", "x")]; Z2 <- data.frame(s = d$s2, x = d$x2)
  y <- d$r
  for (k in seq_len(iter)) {
    m <- lapply(0:1, function(a) ranger(x = Z[d$a == a, ], y = y[d$a == a],
      num.trees = 100, min.node.size = 20, seed = seed))
    if (k < iter)
      y <- d$r + GAMMA * pmax(predict(m[[1]], data = Z2)$predictions,
                              predict(m[[2]], data = Z2)$predictions)
  }
  function(s, x) {
    new <- data.frame(s = s, x = x)
    as.integer(predict(m[[2]], data = new)$predictions >
               predict(m[[1]], data = new)$predictions)
  }
}

# DQN with prioritized replay, same logged transitions.
fit_dqn <- function(d, seed, batch = 64, alpha = 0.6, beta0 = 0.4) {
  library(keras3)
  set_random_seed(seed); set.seed(seed)
  net <- function() keras_model_sequential(input_shape = 2) |>
    layer_dense(64, activation = "relu") |>
    layer_dense(64, activation = "relu") |>
    layer_dense(2)
  online <- net(); target <- net()
  compile(online, optimizer = optimizer_adam(1e-3), loss = loss_huber())
  set_weights(target, get_weights(online))
  S <- cbind(d$s, d$x); S2 <- cbind(d$s2, d$x2)
  q <- function(m, z) as.matrix(m(z, training = FALSE))
  n <- nrow(d); pr <- rep(1, n)
  for (step in seq_len(DQN_STEPS)) {
    P <- pr^alpha / sum(pr^alpha)
    i <- sample.int(n, batch, replace = TRUE, prob = P)
    beta <- beta0 + (1 - beta0) * step / DQN_STEPS
    w <- (n * P[i])^(-beta); w <- w / max(w)
    y <- q(online, S[i, ])
    td_target <- d$r[i] + GAMMA * apply(q(target, S2[i, ]), 1, max)
    idx <- cbind(seq_len(batch), d$a[i] + 1)
    pr[i] <- abs(td_target - y[idx]) + 1e-6
    y[idx] <- td_target
    train_on_batch(online, S[i, ], y, sample_weight = w)
    if (step %% 200 == 0) set_weights(target, get_weights(online))
  }
  function(s, x) as.integer(max.col(q(online, cbind(s, x)),
                                    ties.method = "first") - 1)
}

res <- list()
for (kappa in KAPPAS) {
  cut <- GAMMA * DELTA * kappa / (1 - GAMMA * RHO)
  optimal <- function(s, x) as.integer(tau(x) - COST > cut)
  v_opt <- true_value(optimal, kappa)
  for (rep in seq_len(N_REP)) {
    d <- simulate(kappa, rep)
    pols <- list(
      optimal = optimal,
      never = function(s, x) integer(length(s)),
      always = function(s, x) rep(1L, length(s)),
      myopic = fit_q(d, 1, rep),
      fqi = fit_q(d, FQI_ITER, rep))
    if (RUN_DQN) pols$dqn <- fit_dqn(d, rep)
    for (nm in names(pols)) {
      v <- true_value(pols[[nm]], kappa)
      res[[length(res) + 1]] <- data.frame(kappa, rep, policy = nm,
        true_value = v, regret = v_opt - v)
    }
    cat("kappa", kappa, "rep", rep, "done\n")
  }
}
res <- do.call(rbind, res)
summ <- aggregate(cbind(true_value, regret) ~ kappa + policy, res, mean)
summ$regret_se <- aggregate(regret ~ kappa + policy, res,
                            function(z) sd(z) / sqrt(length(z)))$regret
print(summ[order(summ$kappa, summ$regret), ], row.names = FALSE)
write.csv(res, file.path(OUT, "replications.csv"), row.names = FALSE)
write.csv(summ, file.path(OUT, "summary.csv"), row.names = FALSE)
