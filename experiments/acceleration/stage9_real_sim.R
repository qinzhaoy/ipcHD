# Stage 9: Real-World 500-dim 200-Rep Simulation Validation (Model I & Model III, 400 IPC-RCV calls)
# Uses exact archived data_seed and split_seed from ipcHD/results/simulation-full-joint/raw_results.csv!
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

root <- "D:/2024zhang_zhu2/2024zhang_zhu/accel-process"
out_dir <- file.path(root, "results/stage9")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage0_profile.cpp"))
Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage8_unified_engine.cpp"))

# Load exact archived 500-dim Model I & Model III IPC-RCV records (400 trials)
arch_path <- "D:/2024zhang_zhu2/2024zhang_zhu/ipcHD/results/simulation-full-joint/raw_results.csv"
arch <- read.csv(arch_path)
trials <- subset(arch, d == 500L & method == "IPC-RCV" & model %in% c("I", "III"))
trials <- trials[order(trials$model, trials$replicate), ]
stopifnot(nrow(trials) == 400L)

# Exact same generator as ipcHD/experiments/simulate_paper.R
n <- 150L; d <- 500L; s <- 6L
upper <- chol(0.5^abs(outer(seq_len(d), seq_len(d), "-")))
gen_data <- function(model_id, data_seed) {
  set.seed(data_seed)
  x <- matrix(rnorm(n * d), n, d) %*% upper
  noise <- matrix(rnorm(n * d), n, d)
  y <- noise
  if (model_id == "III") y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  list(x = x, y = y)
}
# Exact same split generation as ipcHD (sample.int / rep(1:2) with seed)
# Let's check exact split logic from ipcHD::ipc_rcv_test by reading split from a single test call,
# OR call ipcHD's internal .ipc_split! Let's use ipcHD:::.ipc_make_split or pass seed via exact logic!
# Even cleaner: inspect ipcHD:::ipc_rcv_test's split once or extract split cleanly:
make_split_exact <- function(n, split_seed) {
  old <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
    get(".Random.seed", envir = .GlobalEnv) else NULL
  on.exit({
    if (is.null(old)) {
      if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
        rm(".Random.seed", envir = .GlobalEnv)
    } else assign(".Random.seed", old, envir = .GlobalEnv)
  }, add = TRUE)
  set.seed(split_seed)
  # Match ipcHD R/ipc_helpers.R exact split generation:
  ipcHD:::ipc_split_labels(n, split_seed)
}

# Verify split function name in ipcHD namespace dynamically
ns_fns <- ls(asNamespace("ipcHD"), all.names = TRUE)
cat("ipcHD internal split helper candidates:", grep("split", ns_fns, value = TRUE), "\n")

# Extract exact split directly from a 1-trial dry run vs archived p_value!
get_split_fn <- function() {
  for (cand in grep("split", ns_fns, value = TRUE)) {
    fn <- get(cand, envir = asNamespace("ipcHD"))
    if (is.function(fn)) {
      fml <- names(formals(fn))
      if (length(fml) >= 2L && "n" %in% fml && "seed" %in% fml) return(fn)
    }
  }
  stop("Split helper not found")
}
split_helper <- get_split_fn()

ipc_rcv_fast_with_seed <- function(x, y, s, split_seed, threads) {
  split <- split_helper(nrow(x), seed = split_seed, split = NULL)
  n <- nrow(x); p <- ncol(x); q <- ncol(y)
  one_fold <- function(tr_lab) {
    tr <- which(split == tr_lab); te <- which(split != tr_lab)
    xtr <- x[tr, , drop = FALSE]; ytr <- y[tr, , drop = FALSE]
    sx <- rep(median(rowSums(xtr^2)), p)
    sy <- rep(median(rowSums(ytr^2)), q)
    scr <- ipc_screen_adaptive_cpp(xtr, ytr, sx, sy, as.integer(s), as.integer(threads), 512.0, "auto")
    ux <- sort(unique(scr$pairs$x)); uy <- sort(unique(scr$pairs$y))
    xte <- x[te, ux, drop = FALSE]; yte <- y[te, uy, drop = FALSE]
    est <- ipc_estimate_e2e3_cpp(xte, yte, median(rowSums(xte^2)), median(rowSums(yte^2)), as.integer(threads), FALSE)
    est$ipc2
  }
  T_hat <- 0.5 * (one_fold(1L) + one_fold(2L))
  z <- n * T_hat / 2
  list(statistic = z, p.value = stats::pnorm(z, lower.tail = FALSE))
}

# Pre-generate all 400 datasets outside timed loop? No — in real simulations data generation is tiny
# (~1.5 ms/trial), let's measure BOTH pure-test wall time (excluding data gen) AND total wall time!
cat("Pre-generating 400 (500-dim) datasets matching archived seeds...\n")
t_gen0 <- now_ms()
datasets <- vector("list", 400L)
for (i in seq_len(400L)) {
  datasets[[i]] <- gen_data(trials$model[i], trials$data_seed[i])
}
gen_sec <- (now_ms() - t_gen0) / 1000
cat(sprintf("Data generation (400 datasets, d=500): %.2f s\n", gen_sec))

# Quick sanity check on trial 1 and trial 201 against archived raw_results.csv
for (ti in c(1L, 201L)) {
  r <- ipc_rcv_fast_with_seed(datasets[[ti]]$x, datasets[[ti]]$y, s, trials$split_seed[ti], 4L)
  cat(sprintf("  Sanity check trial %d (%s): archived_p=%.6e fast_p=%.6e diff=%.3e\n",
              ti, trials$model[ti], trials$p_value[ti], r$p.value, abs(r$p.value - trials$p_value[ti])))
  stopifnot(abs(r$p.value - trials$p_value[ti]) < 1e-11)
}

# 1. Run Adaptive (4 threads) over all 400 trials
cat("\nRunning Adaptive (4 threads) over 400 trials (500-dim Model I & III)...\n")
p_a4 <- numeric(400L); z_a4 <- numeric(400L)
t0 <- now_ms()
for (i in seq_len(400L)) {
  r <- ipc_rcv_fast_with_seed(datasets[[i]]$x, datasets[[i]]$y, s, trials$split_seed[i], 4L)
  p_a4[i] <- r$p.value; z_a4[i] <- r$statistic
}
t_a4_sec <- (now_ms() - t0) / 1000
cat(sprintf("Adaptive (4 threads): %.2f s\n", t_a4_sec))

# 2. Run Adaptive (8 threads) over all 400 trials
cat("Running Adaptive (8 threads) over 400 trials (500-dim Model I & III)...\n")
p_a8 <- numeric(400L); z_a8 <- numeric(400L)
t0 <- now_ms()
for (i in seq_len(400L)) {
  r <- ipc_rcv_fast_with_seed(datasets[[i]]$x, datasets[[i]]$y, s, trials$split_seed[i], 8L)
  p_a8[i] <- r$p.value; z_a8[i] <- r$statistic
}
t_a8_sec <- (now_ms() - t0) / 1000
cat(sprintf("Adaptive (8 threads): %.2f s\n", t_a8_sec))

# 3. Run Baseline V0 (ipcHD 0.1.1, 4 threads) over all 400 trials
cat("Running Baseline V0 (ipcHD 0.1.1, 4 threads) over 400 trials...\n")
p_v0 <- numeric(400L); z_v0 <- numeric(400L)
t0 <- now_ms()
for (i in seq_len(400L)) {
  r <- ipc_rcv_test(datasets[[i]]$x, datasets[[i]]$y, s = s, seed = trials$split_seed[i],
                    threads = 4L, screening = "cached", screening_scale = "joint")
  p_v0[i] <- r$p.value; z_v0[i] <- as.numeric(r$statistic)
}
t_v0_sec <- (now_ms() - t0) / 1000
cat(sprintf("Baseline V0 (4 threads): %.2f s\n", t_v0_sec))

# Validate all 400 results against archived raw_results.csv!
val_df <- data.frame(
  model = trials$model, replicate = trials$replicate,
  archived_p = trials$p_value, v0_p = p_v0, a4_p = p_a4, a8_p = p_a8,
  archived_reject = trials$reject,
  a4_reject = (p_a4 < 0.05), a8_reject = (p_a8 < 0.05),
  diff_a4_vs_arch = abs(p_a4 - trials$p_value),
  diff_a8_vs_arch = abs(p_a8 - trials$p_value),
  diff_v0_vs_arch = abs(p_v0 - trials$p_value)
)
write.csv(val_df, file.path(out_dir, "real_sim_validation.csv"), row.names = FALSE)

tim_df <- data.frame(
  engine = c("V0_ipcHD_0.1.1_4t", "Adaptive_V3c_4t", "Adaptive_V3c_8t"),
  trials = 400L, d = 500L,
  test_only_sec = round(c(t_v0_sec, t_a4_sec, t_a8_sec), 2),
  with_datagen_sec = round(c(t_v0_sec, t_a4_sec, t_a8_sec) + gen_sec, 2),
  speedup_test_only = round(t_v0_sec / c(t_v0_sec, t_a4_sec, t_a8_sec), 2),
  speedup_total = round((t_v0_sec + gen_sec) / (c(t_v0_sec, t_a4_sec, t_a8_sec) + gen_sec), 2),
  exact_reject_matches = c(sum((p_v0 < 0.05) == trials$reject),
                           sum(val_df$a4_reject == trials$reject),
                           sum(val_df$a8_reject == trials$reject)),
  max_p_diff_vs_archived = c(max(val_df$diff_v0_vs_arch),
                             max(val_df$diff_a4_vs_arch),
                             max(val_df$diff_a8_vs_arch)),
  model_I_rate = c(mean(p_v0[trials$model=="I"] < 0.05),
                   mean(p_a4[trials$model=="I"] < 0.05),
                   mean(p_a8[trials$model=="I"] < 0.05)),
  model_III_rate = c(mean(p_v0[trials$model=="III"] < 0.05),
                     mean(p_a4[trials$model=="III"] < 0.05),
                     mean(p_a8[trials$model=="III"] < 0.05))
)
write.csv(tim_df, file.path(out_dir, "real_sim_timing.csv"), row.names = FALSE)
cat("\n=== Stage 9 Real 500-Dim 400-Trial Simulation Summary ===\n")
print(tim_df, row.names = FALSE)
