# Stage 3: V4 (Exact O(m log m) Huo-Szekely 1D IPC) numerical accuracy audit
# and crossover benchmark against V3b (AVX2 4x3 O(m^2)) and V0 (ipcHD 0.1.1).
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage3")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"))

Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage2_v3_gemm.cpp"))
sourceCpp(file.path(acceleration_source_dir, "stage3_v4_nlogn.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed, mode = "nonlinear") {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  if (mode == "nonlinear") {
    k <- min(3L, p, q)
    y[, seq_len(k)] <- 5 * x[, seq_len(k)]^2 + y[, seq_len(k)]
  } else if (mode == "ties") {
    x <- round(x, 1); y <- round(y, 1)
    y[, 1] <- x[, 1]^2 + y[, 1]
    x[, 4] <- 2.5 # constant col
  }
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

# 1. Numerical accuracy & cancellation audit across regimes
cat("=== Stage 3 numerical accuracy & cancellation audit ===\n")
audit_rows <- list()
aidx <- 1L
for (nm in c("nonlinear", "null", "ties")) {
  for (n_chk in c(150L, 600L)) {
    dat <- make_case(n_chk, 30L, 30L, seed = 300L + aidx, mode = nm)
    tr1 <- which(dat$split == 1L)
    xtr <- dat$x[tr1, , drop = FALSE]; ytr <- dat$y[tr1, , drop = FALSE]
    sx <- rep(median(rowSums(xtr^2)), ncol(xtr)); sy <- rep(median(rowSums(ytr^2)), ncol(ytr))
    sx[apply(xtr, 2, function(v) length(unique(v)) <= 1L)] <- NA_real_
    sy[apply(ytr, 2, function(v) length(unique(v)) <= 1L)] <- NA_real_

    r_v0 <- profile_v0_screen(xtr, ytr, sx, sy, 6L, 4L)
    r_v3 <- screen_stage2_cpp(xtr, ytr, sx, sy, 6L, 4L, "V3b_avx2_4x3")
    r_v4 <- screen_v4_nlogn_cpp(xtr, ytr, sx, sy, 6L, 4L)

    same_pairs_v0 <- identical(as.integer(r_v4$pairs$x), as.integer(r_v0$pairs$x)) &&
                     identical(as.integer(r_v4$pairs$y), as.integer(r_v0$pairs$y))
    diff_v0 <- max(abs(r_v4$pairs$ipc2 - r_v0$pairs$ipc2))
    diff_v3 <- max(abs(r_v4$pairs$ipc2 - r_v3$pairs$ipc2))
    audit_rows[[aidx]] <- data.frame(
      regime = nm, n = n_chk, same_pairs_vs_v0 = same_pairs_v0,
      max_diff_vs_v0 = diff_v0, max_diff_vs_v3_atan = diff_v3,
      stringsAsFactors = FALSE
    )
    cat(sprintf("  [%s] regime=%-10s n=%4d same_pairs=%-5s diff_v0=%.3e diff_v3=%.3e\n",
                if (same_pairs_v0 && diff_v3 < 1e-9) "PASS" else "WARN",
                nm, n_chk, same_pairs_v0, diff_v0, diff_v3))
    aidx <- aidx + 1L
  }
}
audit_df <- do.call(rbind, audit_rows)
write.csv(audit_df, file.path(out_dir, "accuracy_audit.csv"), row.names = FALSE)
stopifnot(all(audit_df$same_pairs_vs_v0), all(audit_df$max_diff_vs_v3_atan < 1e-9))

# 2. Crossover benchmark: fixed p=q=50, threads=4, sweep n = 100..2400 (and 4000 for V4)
p <- 50L; q <- 50L; s <- 6L; th <- 4L
n_grid <- c(100L, 150L, 300L, 600L, 1200L, 2400L)
raw_rows <- list()
idx <- 1L

for (n_val in n_grid) {
  dat <- make_case(n_val, p, q, seed = 31000L + n_val, mode = "nonlinear")
  tr1 <- which(dat$split == 1L); tr2 <- which(dat$split == 2L)
  xtr1 <- dat$x[tr1, , drop = FALSE]; ytr1 <- dat$y[tr1, , drop = FALSE]
  xtr2 <- dat$x[tr2, , drop = FALSE]; ytr2 <- dat$y[tr2, , drop = FALSE]
  sx1 <- rep(median(rowSums(xtr1^2)), p); sy1 <- rep(median(rowSums(ytr1^2)), q)
  sx2 <- rep(median(rowSums(xtr2^2)), p); sy2 <- rep(median(rowSums(ytr2^2)), q)

  # Skip V0 at n=2400 if too slow/heavy? No, let's check: m=1200 -> V0 takes ~3-5s per rep,
  # so use reps=5 for n>=1200, reps=10 for n<=600.
  reps <- if (n_val >= 1200L) 5L else 10L
  variants <- if (n_val <= 1200L) c("V0_cached", "V3b_avx2_4x3", "V4_nlogn") else c("V3b_avx2_4x3", "V4_nlogn")

  # Memory estimate for V3b (per fold): (p+q) * m*(m-1)/2 * 8 bytes
  m <- n_val / 2
  v3_mem_mb <- (p + q) * (m * (m - 1) / 2) * 8 / (1024^2)

  # Warm-up
  for (v in variants) {
    if (v == "V0_cached") invisible(profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th))
    else if (v == "V3b_avx2_4x3") invisible(screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, "V3b_avx2_4x3"))
    else invisible(screen_v4_nlogn_cpp(xtr1, ytr1, sx1, sy1, s, th))
  }

  set.seed(8100L + n_val)
  for (r in seq_len(reps)) {
    for (v in sample(variants)) {
      if (v == "V0_cached") {
        f1 <- profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th)
        f2 <- profile_v0_screen(xtr2, ytr2, sx2, sy2, s, th)
        mem_mb <- v3_mem_mb
      } else if (v == "V3b_avx2_4x3") {
        f1 <- screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, "V3b_avx2_4x3")
        f2 <- screen_stage2_cpp(xtr2, ytr2, sx2, sy2, s, th, "V3b_avx2_4x3")
        mem_mb <- v3_mem_mb
      } else {
        f1 <- screen_v4_nlogn_cpp(xtr1, ytr1, sx1, sy1, s, th)
        f2 <- screen_v4_nlogn_cpp(xtr2, ytr2, sx2, sy2, s, th)
        mem_mb <- f1$mem_mb
      }
      raw_rows[[idx]] <- data.frame(
        n = n_val, m = m, p = p, q = q, threads = th, variant = v, rep = r,
        fill_ms = f1$fill_ms + f2$fill_ms,
        score_ms = f1$score_ms + f2$score_ms,
        total_screen_ms = f1$total_screen_ms + f2$total_screen_ms,
        mem_mb = mem_mb,
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
  cat(sprintf("Done crossover n=%d (m=%d)\n", n_val, m))
}

raw <- do.call(rbind, raw_rows)
write.csv(raw, file.path(out_dir, "raw.csv"), row.names = FALSE)
med <- aggregate(cbind(fill_ms, score_ms, total_screen_ms, mem_mb) ~ n + m + p + q + threads + variant,
                 data = raw, FUN = median)
med <- med[order(med$n, med$variant), ]
write.csv(med, file.path(out_dir, "summary.csv"), row.names = FALSE)
print(med, row.names = FALSE)
