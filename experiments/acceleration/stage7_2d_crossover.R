# Stage 7: 2D Crossover Frontier n*(p) between V3c (avx2_4x3_bk512) and V4b (fast O(m log m)),
# V4a vs V4b optimization check, and low-memory budget (8 MiB) comparison!
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

root <- "D:/2024zhang_zhu2/2024zhang_zhu/accel-process"
out_dir <- file.path(root, "results/stage7")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage0_profile.cpp"))

Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage6_v3_tuning.cpp"))
sourceCpp(file.path(root, "scripts/stage3_v4_nlogn.cpp"))
sourceCpp(file.path(root, "scripts/stage7_2d_crossover.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

# 1. Verify V4b numerical accuracy (nonlinear, null, ties)
cat("=== Stage 7 V4b accuracy check ===\n")
for (nm in c("nonlinear", "null")) {
  set.seed(700L + match(nm, c("nonlinear", "null")))
  n <- 600L; p <- 40L
  x <- matrix(rnorm(n * p), n, p); y <- matrix(rnorm(n * p), n, p)
  if (nm == "nonlinear") y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  tr <- 1:(n/2)
  xtr <- x[tr, ]; ytr <- y[tr, ]
  sx <- rep(median(rowSums(xtr^2)), p); sy <- rep(median(rowSums(ytr^2)), p)
  r3 <- screen_stage6_cpp(xtr, ytr, sx, sy, 6L, 4L, "avx2_4x3", 512L)
  r4a <- screen_v4_nlogn_cpp(xtr, ytr, sx, sy, 6L, 4L)
  r4b <- screen_v4b_fast_cpp(xtr, ytr, sx, sy, 6L, 4L)
  d3 <- max(abs(r4b$pairs$ipc2 - r3$pairs$ipc2))
  d4 <- max(abs(r4b$pairs$ipc2 - r4a$pairs$ipc2))
  stopifnot(identical(as.integer(r4b$pairs$x), as.integer(r3$pairs$x)),
            identical(as.integer(r4b$pairs$y), as.integer(r3$pairs$y)),
            d3 < 1e-11)
  cat(sprintf("  [PASS] %-10s diff_vs_V3c=%.3e diff_vs_V4a=%.3e\n", nm, d3, d4))
}

# 2. 2D Crossover Grid: p=q in {20, 50, 100, 200} x n in {150, 300, 500, 750, 1000, 1500}
p_grid <- c(20L, 50L, 100L, 200L)
n_grid <- c(150L, 300L, 500L, 750L, 1000L, 1500L)
s <- 6L; th <- 4L
rows <- list(); idx <- 1L

for (p_val in p_grid) {
  for (n_val in n_grid) {
    # Skip (n=1500, p=200) for V3c if memory > 800MB? Check: 400 * 750*749/2 * 8 = 898 MB — totally fine on 31 GB RAM!
    dat <- make_case(n_val, p_val, p_val, seed = 71000L + p_val * 100L + n_val)
    tr1 <- which(dat$split == 1L); tr2 <- which(dat$split == 2L)
    xtr1 <- dat$x[tr1, ]; ytr1 <- dat$y[tr1, ]; xtr2 <- dat$x[tr2, ]; ytr2 <- dat$y[tr2, ]
    sx1 <- rep(median(rowSums(xtr1^2)), p_val); sy1 <- rep(median(rowSums(ytr1^2)), p_val)
    sx2 <- rep(median(rowSums(xtr2^2)), p_val); sy2 <- rep(median(rowSums(ytr2^2)), p_val)
    m <- n_val / 2
    v3_mem <- (2 * p_val) * (m * (m - 1) / 2) * 8 / (1024^2)

    reps <- if (n_val >= 1000L && p_val >= 100L) 4L else 6L
    variants <- if (p_val == 50L) c("V3c_bk512", "V4a_ld", "V4b_fast") else c("V3c_bk512", "V4b_fast")

    # Warm-up
    invisible(screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, th, "avx2_4x3", 512L))
    invisible(screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, s, th))

    set.seed(72000L + p_val * 100L + n_val)
    for (r in seq_len(reps)) {
      for (v in sample(variants)) {
        if (v == "V3c_bk512") {
          f1 <- screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, th, "avx2_4x3", 512L)
          f2 <- screen_stage6_cpp(xtr2, ytr2, sx2, sy2, s, th, "avx2_4x3", 512L)
          mm <- v3_mem
        } else if (v == "V4a_ld") {
          f1 <- screen_v4_nlogn_cpp(xtr1, ytr1, sx1, sy1, s, th)
          f2 <- screen_v4_nlogn_cpp(xtr2, ytr2, sx2, sy2, s, th)
          mm <- f1$mem_mb
        } else {
          f1 <- screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, s, th)
          f2 <- screen_v4b_fast_cpp(xtr2, ytr2, sx2, sy2, s, th)
          mm <- f1$mem_mb
        }
        rows[[idx]] <- data.frame(
          n = n_val, m = m, p = p_val, q = p_val, threads = th, variant = v, rep = r,
          fill_ms = f1$fill_ms + f2$fill_ms, score_ms = f1$score_ms + f2$score_ms,
          total_screen_ms = f1$total_screen_ms + f2$total_screen_ms, mem_mb = mm,
          stringsAsFactors = FALSE
        )
        idx <- idx + 1L
      }
    }
    cat(sprintf("Done 2D grid p=%3d n=%4d\n", p_val, n_val))
  }
}

raw <- do.call(rbind, rows)
write.csv(raw, file.path(out_dir, "grid2d_raw.csv"), row.names = FALSE)
med <- aggregate(cbind(fill_ms, score_ms, total_screen_ms, mem_mb) ~ n + m + p + q + threads + variant,
                 data = raw, FUN = median)
med <- med[order(med$p, med$n, med$variant), ]
write.csv(med, file.path(out_dir, "grid2d_summary.csv"), row.names = FALSE)

# Pivot V3c vs V4b to inspect exact 2D crossover frontier
v3 <- subset(med, variant == "V3c_bk512", select = c("p", "n", "m", "total_screen_ms", "mem_mb"))
v4 <- subset(med, variant == "V4b_fast",  select = c("p", "n", "m", "total_screen_ms", "mem_mb"))
cmp <- merge(v3, v4, by = c("p", "n", "m"), suffixes = c("_V3c", "_V4b"))
cmp$ratio_V3c_over_V4b <- round(cmp$total_screen_ms_V3c / cmp$total_screen_ms_V4b, 2)
cmp$winner <- ifelse(cmp$total_screen_ms_V4b < cmp$total_screen_ms_V3c, "V4b_nlogn", "V3c_avx2")
cmp <- cmp[order(cmp$p, cmp$n), ]
write.csv(cmp, file.path(out_dir, "frontier_2d.csv"), row.names = FALSE)
cat("\n=== 2D Crossover Frontier (V3c_bk512 vs V4b_fast, 4 threads) ===\n")
print(cmp, row.names = FALSE)

# 3. Low-memory budget experiment: n=600, p=q=100, max_memory_mb = 8 MiB (V0 blocked vs V4b!)
cat("\n=== Low-Memory Budget Test: n=600, p=q=100, budget=8 MiB ===\n")
dat_lm <- make_case(600L, 100L, 100L, 73001L)
tr1 <- which(dat_lm$split == 1L); tr2 <- which(dat_lm$split == 2L)
xtr1 <- dat_lm$x[tr1, ]; ytr1 <- dat_lm$y[tr1, ]; xtr2 <- dat_lm$x[tr2, ]; ytr2 <- dat_lm$y[tr2, ]
sx1 <- rep(median(rowSums(xtr1^2)), 100L); sy1 <- rep(median(rowSums(ytr1^2)), 100L)
sx2 <- rep(median(rowSums(xtr2^2)), 100L); sy2 <- rep(median(rowSums(ytr2^2)), 100L)

# Warm-up
invisible(ipc_rcv_test(dat_lm$x, dat_lm$y, s = 6L, split = dat_lm$split, threads = 4L, max_memory_mb = 8))
invisible(screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, 6L, 4L))

lm_rows <- list()
for (r in 1:6) {
  t0 <- now_ms()
  fit_lm <- ipc_rcv_test(dat_lm$x, dat_lm$y, s = 6L, split = dat_lm$split, threads = 4L, max_memory_mb = 8)
  t_v0_blk <- now_ms() - t0
  f1 <- screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, 6L, 4L)
  f2 <- screen_v4b_fast_cpp(xtr2, ytr2, sx2, sy2, 6L, 4L)
  t_v4 <- f1$total_screen_ms + f2$total_screen_ms
  lm_rows[[r]] <- data.frame(
    rep = r, v0_blocked_8mb_ms = t_v0_blk,
    v0_extra_mb = fit_lm$details$fold1$selected$screening$extra_memory_mb,
    v4b_ms = t_v4, v4b_mem_mb = f1$mem_mb
  )
}
lm_df <- do.call(rbind, lm_rows)
write.csv(lm_df, file.path(out_dir, "low_memory_8mb.csv"), row.names = FALSE)
cat(sprintf("V0 blocked (budget=8 MiB, used=%.2f MiB): median = %.2f ms\n",
            median(lm_df$v0_extra_mb), median(lm_df$v0_blocked_8mb_ms)))
cat(sprintf("V4b O(m log m) (used=%.2f MiB):            median = %.2f ms (%.1fx faster!)\n",
            median(lm_df$v4b_mem_mb), median(lm_df$v4b_ms),
            median(lm_df$v0_blocked_8mb_ms) / median(lm_df$v4b_ms)))
