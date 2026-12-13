# Stage 4: (A) Fine crossover points n in {350, 400, 450, 500} for Stage 3,
# and (B) Multivariate ipc_estimate() acceleration (E0 vs E1 vs E2).
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out3 <- file.path(results_dir, "stage3")
out4 <- file.path(results_dir, "stage4")
dir.create(out3, recursive = TRUE, showWarnings = FALSE)
dir.create(out4, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"))

Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage2_v3_gemm.cpp"))
sourceCpp(file.path(acceleration_source_dir, "stage3_v4_nlogn.cpp"))
sourceCpp(file.path(acceleration_source_dir, "stage4_estimate.cpp"), rebuild = TRUE)

# --- Part A: Fine crossover sweep n in {350, 400, 450, 500} (p=q=50, threads=4) ---
cat("=== Part A: Fine crossover sweep n = 350, 400, 450, 500 ===\n")
p <- 50L; q <- 50L; s <- 6L; th <- 4L; reps <- 10L
fine_rows <- list(); fidx <- 1L
for (n_val in c(350L, 400L, 450L, 500L)) {
  set.seed(32000L + n_val)
  x <- matrix(rnorm(n_val * p), n_val, p); y <- matrix(rnorm(n_val * q), n_val, q)
  y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  split <- sample(rep(1:2, each = n_val / 2L))
  tr1 <- which(split == 1L); tr2 <- which(split == 2L)
  xtr1 <- x[tr1, ]; ytr1 <- y[tr1, ]; xtr2 <- x[tr2, ]; ytr2 <- y[tr2, ]
  sx1 <- rep(median(rowSums(xtr1^2)), p); sy1 <- rep(median(rowSums(ytr1^2)), q)
  sx2 <- rep(median(rowSums(xtr2^2)), p); sy2 <- rep(median(rowSums(ytr2^2)), q)
  m <- n_val / 2
  v3_mem <- (p + q) * (m * (m - 1) / 2) * 8 / (1024^2)
  invisible(screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, "V3b_avx2_4x3"))
  invisible(screen_v4_nlogn_cpp(xtr1, ytr1, sx1, sy1, s, th))
  set.seed(8200L + n_val)
  for (r in seq_len(reps)) {
    for (v in sample(c("V3b_avx2_4x3", "V4_nlogn"))) {
      if (v == "V3b_avx2_4x3") {
        f1 <- screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, "V3b_avx2_4x3")
        f2 <- screen_stage2_cpp(xtr2, ytr2, sx2, sy2, s, th, "V3b_avx2_4x3")
        mm <- v3_mem
      } else {
        f1 <- screen_v4_nlogn_cpp(xtr1, ytr1, sx1, sy1, s, th)
        f2 <- screen_v4_nlogn_cpp(xtr2, ytr2, sx2, sy2, s, th)
        mm <- f1$mem_mb
      }
      fine_rows[[fidx]] <- data.frame(
        n = n_val, m = m, p = p, q = q, threads = th, variant = v, rep = r,
        fill_ms = f1$fill_ms + f2$fill_ms, score_ms = f1$score_ms + f2$score_ms,
        total_screen_ms = f1$total_screen_ms + f2$total_screen_ms, mem_mb = mm,
        stringsAsFactors = FALSE
      )
      fidx <- fidx + 1L
    }
  }
}
fine_raw <- do.call(rbind, fine_rows)
write.csv(fine_raw, file.path(out3, "fine_raw.csv"), row.names = FALSE)
fine_med <- aggregate(cbind(fill_ms, score_ms, total_screen_ms, mem_mb) ~ n + m + p + q + threads + variant,
                      data = fine_raw, FUN = median)
fine_med <- fine_med[order(fine_med$n, fine_med$variant), ]
write.csv(fine_med, file.path(out3, "fine_summary.csv"), row.names = FALSE)
print(fine_med, row.names = FALSE)

# --- Part B: Multivariate ipc_estimate() benchmark (E0 vs E1 vs E2) ---
cat("\n=== Part B: Multivariate ipc_estimate() correctness & benchmark ===\n")
est_grid <- data.frame(
  n = c(150L, 150L, 500L, 500L, 1000L),
  p = c(100L, 500L, 100L, 500L, 200L),
  q = c(100L, 500L, 100L, 500L, 200L)
)
est_rows <- list(); eidx <- 1L
for (gi in seq_len(nrow(est_grid))) {
  g <- est_grid[gi, ]
  set.seed(40000L + gi)
  x <- matrix(rnorm(g$n * g$p), g$n, g$p)
  y <- matrix(rnorm(g$n * g$q), g$n, g$q)
  y[, 1:3] <- 3 * cos(x[, 1:3]) + y[, 1:3]
  sx <- median(rowSums(x^2)); sy <- median(rowSums(y^2))

  ref <- ipc_estimate(x, y, sigma2_x = sx, sigma2_y = sy)
  c1 <- ipc_estimate_opt_cpp(x, y, sx, sy, 4L, FALSE)
  c2 <- ipc_estimate_opt_cpp(x, y, sx, sy, 4L, TRUE)
  e1_diff <- abs(c1$ipc2 - ref$ipc2)
  e2_diff <- abs(c2$ipc2 - ref$ipc2)
  stopifnot(e1_diff < 1e-13, e2_diff < 1e-13)
  cat(sprintf("  [PASS] n=%4d p=%3d diff_E1=%.2e diff_E2=%.2e\n", g$n, g$p, e1_diff, e2_diff))

  for (th in c(1L, 4L)) {
    reps_e <- if (g$n >= 1000L) 6L else 10L
    # Warm-up
    invisible(ipc_estimate(x, y, sigma2_x = sx, sigma2_y = sy))
    invisible(ipc_estimate_opt_cpp(x, y, sx, sy, th, FALSE))
    invisible(ipc_estimate_opt_cpp(x, y, sx, sy, th, TRUE))

    set.seed(41000L + gi * 10L + th)
    for (r in seq_len(reps_e)) {
      for (v in sample(c("E0_baseline", "E1_par_acos", "E2_avx2_gram"))) {
        if (v == "E0_baseline") {
          t0 <- now_ms()
          invisible(ipc_estimate(x, y, sigma2_x = sx, sigma2_y = sy))
          tot <- now_ms() - t0
          gm <- am <- cm <- rm <- NA_real_
        } else {
          res <- ipc_estimate_opt_cpp(x, y, sx, sy, th, v == "E2_avx2_gram")
          tot <- res$total_ms; gm <- res$gram_ms; am <- res$acos_ms
          cm <- res$center_ms; rm <- res$corr_ms
        }
        est_rows[[eidx]] <- data.frame(
          n = g$n, p = g$p, q = g$q, threads = th, variant = v, rep = r,
          gram_ms = gm, acos_ms = am, center_ms = cm, corr_ms = rm, total_ms = tot,
          stringsAsFactors = FALSE
        )
        eidx <- eidx + 1L
      }
    }
  }
}

est_raw <- do.call(rbind, est_rows)
write.csv(est_raw, file.path(out4, "raw.csv"), row.names = FALSE)
est_med <- aggregate(total_ms ~ n + p + q + threads + variant, data = est_raw, FUN = median)
est_parts <- aggregate(cbind(gram_ms, acos_ms, center_ms, corr_ms) ~ n + p + q + threads + variant,
                       data = subset(est_raw, variant != "E0_baseline"), FUN = median)
est_med <- merge(est_med, est_parts, by = c("n", "p", "q", "threads", "variant"), all.x = TRUE)
e0_ref <- subset(est_med, variant == "E0_baseline", select = c("n", "p", "q", "threads", "total_ms"))
names(e0_ref)[5] <- "e0_ms"
est_med <- merge(est_med, e0_ref, by = c("n", "p", "q", "threads"))
est_med$speedup_vs_e0 <- round(est_med$e0_ms / est_med$total_ms, 2)
est_med <- est_med[order(est_med$n, est_med$p, est_med$threads, est_med$variant), ]
write.csv(est_med, file.path(out4, "summary.csv"), row.names = FALSE)
print(est_med[, c("n","p","threads","variant","gram_ms","acos_ms","center_ms","total_ms","speedup_vs_e0")],
      row.names = FALSE)
