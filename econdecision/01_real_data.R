# Out-of-sample policy demonstration on monthly macro-financial data.
# Observational and associational: NOT an AI treatment or AI exposure analysis.
# No DQN here: actions do not change future states in these data.
suppressPackageStartupMessages({library(ranger)})

SEED <- 20260906; set.seed(SEED)
DATA_FILE <- "monthly_economic_data.RData"; DATA_OBJECT <- "monthly_data"
OUT <- "results_real"; dir.create(OUT, showWarnings = FALSE)
FIRST_NUIS <- 120   # first row with out-of-sample nuisance predictions
FIRST_EVAL <- 240   # first row used to evaluate policies
BLOCK <- 24; TREES <- 500; MIN_NODE <- 10; CLIP <- 0.02
COST <- 0.05        # percentage points of monthly IP growth; justify or vary
HORIZONS <- 1:12; BOOT <- 2000

## ---- data ----------------------------------------------------------------
e <- new.env(); load(DATA_FILE, envir = e); d <- as.data.frame(e[[DATA_OBJECT]])
need <- c("month","DGS10","DTB3","DGS2","BAA10Y","UNRATE","PAYEMS",
          "INDPRO","CPIAUCSL","VIXCLS")
stopifnot(all(need %in% names(d)))
d$month <- as.Date(d$month)
d <- d[order(d$month), need]
d <- d[d$month >= as.Date("1990-01-01"), ]
ok <- complete.cases(d)
d <- d[min(which(ok)):max(which(ok)), ]
# Keep every calendar month, so lags and leads never jump across a gap.
stopifnot(!anyDuplicated(d$month), format(d$month, "%d") == "01")
d <- merge(data.frame(month = seq(min(d$month), max(d$month), by = "month")),
           d, all.x = TRUE)
# Report gaps. Nothing is imputed: affected rows are left out below.
gaps <- which(!complete.cases(d))
missing_report <- data.frame(month = d$month[gaps],
  missing = vapply(gaps, function(i)
    paste(names(d)[is.na(d[i, ])], collapse = ", "), character(1)))
print(missing_report, row.names = FALSE)
write.csv(missing_report, file.path(OUT, "missing_months.csv"), row.names = FALSE)
if (length(gaps) > 3) stop("More gaps than expected; check the data file.")

growth <- function(x) c(NA, 100 * diff(log(x)))
now <- data.frame(
  term_spread = d$DGS10 - d$DTB3,
  yield_2_10  = d$DGS10 - d$DGS2,
  credit_risk = d$BAA10Y - d$DGS10,
  unemp_change = c(NA, diff(d$UNRATE)),
  payroll_growth = growth(d$PAYEMS),
  ip_growth = growth(d$INDPRO),
  inflation = growth(d$CPIAUCSL),
  vix = d$VIXCLS)

# State = information dated t-1. VIX_t is therefore not in the state.
X <- as.data.frame(lapply(now, function(v) c(NA, head(v, -1))))
# Outcomes are built on the full calendar, before any row is dropped.
Y <- sapply(HORIZONS, function(h) now$ip_growth[seq_len(nrow(now)) + h])
keep <- complete.cases(X) & !is.na(now$vix)
X <- X[keep, ]; now <- now[keep, ]; Y <- Y[keep, ]
month <- d$month[keep]; n <- nrow(X)
stopifnot(n > FIRST_EVAL + BLOCK)
threshold <- median(now$vix[seq_len(FIRST_NUIS)])
A <- as.integer(now$vix > threshold)

## ---- helpers --------------------------------------------------------------
rf <- function(x, y, ...) ranger(x = x, y = y, num.trees = TREES,
  min.node.size = MIN_NODE, seed = SEED, ...)
prd <- function(m, x) predict(m, data = x)$predictions

# Expanding window. A training row i is used only if its outcome (i + h)
# was observed before the test block starts.
crossfit <- function(h) {
  y <- Y[, h]
  res <- data.frame(y = y, A = A, p = NA_real_, p_raw = NA_real_,
                    mu0 = NA_real_, mu1 = NA_real_, dr = NA_real_,
                    tau = NA_real_)
  for (s in seq(FIRST_NUIS + 1, n, by = BLOCK)) {
    te <- s:min(s + BLOCK - 1, n)
    tr <- seq_len(s - 1 - h)
    stopifnot(table(factor(A[tr], 0:1)) >= 20)
    pm <- rf(X[tr, ], factor(A[tr], 0:1), probability = TRUE)
    res$p_raw[te] <- prd(pm, X[te, ])[, "1"]
    res$p[te] <- pmin(pmax(res$p_raw[te], CLIP), 1 - CLIP)
    for (a in 0:1) {
      i <- tr[A[tr] == a & !is.na(y[tr])]
      res[te, paste0("mu", a)] <- prd(rf(X[i, ], y[i]), X[te, ])
    }
    res$dr[te] <- with(res[te, ], mu1 - mu0 + A / p * (y - mu1) -
                         (1 - A) / (1 - p) * (y - mu0))
    past <- which(is.finite(res$dr) & seq_len(n) <= s - 1 - h)
    if (s > FIRST_EVAL - BLOCK && length(past) >= 60)
      res$tau[te] <- prd(rf(X[past, ], res$dr[past]), X[te, ])
  }
  res
}

block_ci <- function(x, len = 12) {
  m <- length(x); k <- ceiling(m / len)
  b <- replicate(BOOT, {
    st <- sample.int(m - len + 1, k, replace = TRUE)
    mean(x[as.vector(outer(0:(len - 1), st, "+"))][seq_len(m)])
  })
  quantile(b, c(.025, .975), names = FALSE)
}

nw_se <- function(x, L) {
  m <- length(x); u <- x - mean(x); v <- sum(u^2) / m
  for (l in seq_len(L))
    v <- v + 2 * (1 - l / (L + 1)) * sum(u[-seq_len(l)] * u[seq_len(m - l)]) / m
  sqrt(v / m)
}

## ---- policy evaluation (h = 1) --------------------------------------------
r <- crossfit(1)
ev <- which(seq_len(n) >= FIRST_EVAL & is.finite(r$y) & is.finite(r$tau))
z <- r[ev, ]
policies <- list(
  never = rep(0L, nrow(z)),
  always = rep(1L, nrow(z)),
  cate = as.integer(z$tau > COST),
  model_greedy = as.integer(z$mu1 - COST > z$mu0))

dr_score <- function(pi) {          # net value, one score per month
  g1 <- z$mu1 + z$A / z$p * (z$y - z$mu1)
  g0 <- z$mu0 + (1 - z$A) / (1 - z$p) * (z$y - z$mu0)
  ifelse(pi == 1, g1 - COST, g0)
}
scores <- lapply(policies, dr_score)
best_plugin <- pmax(z$mu0, z$mu1 - COST)

tab <- do.call(rbind, lapply(names(policies), function(nm) {
  pi <- policies[[nm]]
  diff <- scores[[nm]] - scores$never
  ci <- block_ci(diff)
  w <- ifelse(pi == 1, z$A / z$p, (1 - z$A) / (1 - z$p))
  data.frame(policy = nm, treat_rate = mean(pi),
    dr_value = mean(scores[[nm]]),
    dr_diff_vs_never = mean(diff), ci_low = ci[1], ci_high = ci[2],
    plugin_regret = mean(best_plugin - ifelse(pi == 1, z$mu1 - COST, z$mu0)),
    effective_n = sum(w)^2 / sum(w^2))
}))
# Plug-in regret uses one estimator on both sides, so it cannot be negative.
# It is model-relative (zero for model_greedy by construction), not evidence
# of performance. Do not subtract DR values from a "DR oracle".
stopifnot(tab$plugin_regret >= -1e-10)
print(tab, row.names = FALSE)
write.csv(tab, file.path(OUT, "policy_table.csv"), row.names = FALSE)

overlap <- data.frame(n = nrow(z), start = month[min(ev)], end = month[max(ev)],
  share_clipped = mean(z$p_raw < CLIP | z$p_raw > 1 - CLIP),
  min_p = min(z$p_raw), max_p = max(z$p_raw), vix_threshold = threshold)
print(overlap)
write.csv(overlap, file.path(OUT, "overlap.csv"), row.names = FALSE)

## ---- effects by horizon -----------------------------------------------------
dyn <- do.call(rbind, lapply(HORIZONS, function(h) {
  q <- if (h == 1) r else crossfit(h)
  s <- q$dr[seq_len(n) >= FIRST_EVAL & is.finite(q$dr)]
  se <- nw_se(s, max(h, 6))
  data.frame(horizon = h, n = length(s), estimate = mean(s), se = se,
             ci_low = mean(s) - 1.96 * se, ci_high = mean(s) + 1.96 * se)
}))
print(dyn, row.names = FALSE)
write.csv(dyn, file.path(OUT, "effects_by_horizon.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(OUT, "session_info.txt"))