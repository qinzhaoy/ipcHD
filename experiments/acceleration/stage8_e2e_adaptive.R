# Stage 8: (A) E2 vs E3 (fused acos) for ipc_estimate(), and
# (B) Complete End-to-End Unified Adaptive ipc_rcv_test_fast() benchmark
#     vs ipcHD 0.1.1 (reference & cached) on all 5 report cases + (150,500,500) + (1200,50,50)!
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage8")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"))

Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage8_unified_engine.cpp"), rebuild = TRUE)

# Complete end-to-end R wrapper matching ipcHD::ipc_rcv_test semantics
ipc_rcv_test_fast <- function(x, y, s = NULL, split = NULL, threads = 4L,
                              max_memory_mb = 512, force_engine = "auto",
                              fuse_acos = TRUE) {
  n <- nrow(x); p <- ncol(x); q <- ncol(y)
  if (is.null(s)) s <- min(as.integer(ceiling(log(n))), p * q)
  one_fold <- function(tr_lab) {
    tr <- which(split == tr_lab); te <- which(split != tr_lab)
    xtr <- x[tr, , drop = FALSE]; ytr <- y[tr, , drop = FALSE]
    sx <- rep(median(rowSums(xtr^2)), p)
    sy <- rep(median(rowSums(ytr^2)), q)
    # Handle constant columns cleanly
    scr <- ipc_screen_adaptive_cpp(xtr, ytr, sx, sy, as.integer(s),
                                   as.integer(threads), max_memory_mb, force_engine)
    ux <- sort(unique(scr$pairs$x)); uy <- sort(unique(scr$pairs$y))
    xte <- x[te, ux, drop = FALSE]; yte <- y[te, uy, drop = FALSE]
    sx_te <- median(rowSums(xte^2)); sy_te <- median(rowSums(yte^2))
    est <- ipc_estimate_e2e3_cpp(xte, yte, sx_te, sy_te, as.integer(threads), fuse_acos)
    list(pairs = scr$pairs, engine = scr$engine, ipc2 = est$ipc2)
  }
  f1 <- one_fold(1L); f2 <- one_fold(2L)
  T_hat <- 0.5 * (f1$ipc2 + f2$ipc2)
  z <- n * T_hat / 2
  pval <- stats::pnorm(z, lower.tail = FALSE)
  list(statistic = z, p.value = pval, estimate = T_hat,
       engine = f1$engine, fold1 = f1, fold2 = f2)
}

# --- Part A: E2 vs E3 (fused acos) ---
cat("=== Stage 8 Part A: E2 vs E3 (fused acos) for ipc_estimate() ===\n")
e_grid <- data.frame(n = c(150L, 150L, 500L, 1000L), p = c(100L, 500L, 500L, 200L))
e_rows <- list(); eidx <- 1L
for (i in seq_len(nrow(e_grid))) {
  g <- e_grid[i, ]
  set.seed(80000L + i)
  x <- matrix(rnorm(g$n * g$p), g$n, g$p); y <- matrix(rnorm(g$n * g$p), g$n, g$p)
  y[, 1:3] <- 3 * cos(x[, 1:3]) + y[, 1:3]
  sx <- median(rowSums(x^2)); sy <- median(rowSums(y^2))
  ref <- ipc_estimate(x, y, sigma2_x = sx, sigma2_y = sy)
  c2 <- ipc_estimate_e2e3_cpp(x, y, sx, sy, 4L, FALSE)
  c3 <- ipc_estimate_e2e3_cpp(x, y, sx, sy, 4L, TRUE)
  stopifnot(abs(c2$ipc2 - ref$ipc2) < 1e-13, abs(c3$ipc2 - ref$ipc2) < 1e-13)
  set.seed(80100L + i)
  for (r in 1:8) {
    for (v in sample(c("E0_base", "E2_2pass", "E3_fused"))) {
      if (v == "E0_base") {
        t0 <- now_ms(); invisible(ipc_estimate(x, y, sigma2_x = sx, sigma2_y = sy)); ms <- now_ms() - t0
      } else {
        ms <- ipc_estimate_e2e3_cpp(x, y, sx, sy, 4L, v == "E3_fused")$total_ms
      }
      e_rows[[eidx]] <- data.frame(n = g$n, p = g$p, variant = v, rep = r, total_ms = ms, stringsAsFactors = FALSE)
      eidx <- eidx + 1L
    }
  }
}
e_raw <- do.call(rbind, e_rows)
e_med <- aggregate(total_ms ~ n + p + variant, data = e_raw, FUN = median)
e_med <- e_med[order(e_med$n, e_med$p, e_med$variant), ]
write.csv(e_raw, file.path(out_dir, "e2_vs_e3_raw.csv"), row.names = FALSE)
write.csv(e_med, file.path(out_dir, "e2_vs_e3_summary.csv"), row.names = FALSE)
print(e_med, row.names = FALSE)

# Determine whether E3_fused beats E2_2pass on average
e2_sum <- sum(e_med$total_ms[e_med$variant == "E2_2pass"])
e3_sum <- sum(e_med$total_ms[e_med$variant == "E3_fused"])
best_fuse <- (e3_sum <= e2_sum)
cat(sprintf("Selected held-out estimate mode: fuse_acos=%s (E2 sum=%.2f ms, E3 sum=%.2f ms)\n\n",
            best_fuse, e2_sum, e3_sum))

# --- Part B: Full End-to-End ipc_rcv_test() Benchmark ---
cat("=== Stage 8 Part B: Full End-to-End ipc_rcv_test() Benchmark (4 threads) ===\n")
b_grid <- data.frame(
  n = c(80L,  150L, 150L, 150L, 240L, 150L, 1200L),
  p = c(20L,  50L,  60L,  100L, 50L,  500L, 50L),
  q = c(20L,  50L,  100L, 100L, 50L,  500L, 50L)
)
s <- 6L; th <- 4L
b_rows <- list(); bidx <- 1L

for (gi in seq_len(nrow(b_grid))) {
  g <- b_grid[gi, ]
  set.seed(82000L + gi)
  x <- matrix(rnorm(g$n * g$p), g$n, g$p)
  y <- matrix(rnorm(g$n * g$q), g$n, g$q)
  y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  split <- sample(rep(1:2, each = g$n / 2L))

  # End-to-end exact correctness verification!
  fit_v0 <- ipc_rcv_test(x, y, s = s, split = split, threads = th,
                         screening = "cached", screening_scale = "joint")
  fit_fast <- ipc_rcv_test_fast(x, y, s = s, split = split, threads = th, fuse_acos = best_fuse)
  p_diff <- abs(fit_fast$p.value - fit_v0$p.value)
  z_diff <- abs(fit_fast$statistic - as.numeric(fit_v0$statistic))
  stopifnot(identical(as.integer(fit_fast$fold1$pairs$x), as.integer(fit_v0$details$fold1$selected$pairs$x)),
            identical(as.integer(fit_fast$fold1$pairs$y), as.integer(fit_v0$details$fold1$selected$pairs$y)),
            identical(as.integer(fit_fast$fold2$pairs$x), as.integer(fit_v0$details$fold2$selected$pairs$x)),
            identical(as.integer(fit_fast$fold2$pairs$y), as.integer(fit_v0$details$fold2$selected$pairs$y)),
            p_diff < 1e-12, z_diff < 1e-11)
  cat(sprintf("  [PASS] (%4d,%3d,%3d) engine=%-14s z_diff=%.2e p_diff=%.2e\n",
              g$n, g$p, g$q, fit_fast$engine, z_diff, p_diff))

  # Include original serial reference on the 5 report cases (skip on 500x500 & n=1200 where serial takes >15s)
  variants <- if (g$p <= 100L && g$n <= 240L) {
    c("V0_reference_1t", "V0_cached_4t", "Adaptive_4t")
  } else {
    c("V0_cached_4t", "Adaptive_4t")
  }
  reps <- if (g$n >= 1200L) 6L else 10L

  # Warm up each timed implementation.
  if ("V0_reference_1t" %in% variants) {
    invisible(ipc_rcv_test(x, y, s = s, split = split, threads = 1L,
                           screening = "reference", screening_scale = "joint"))
  }
  invisible(ipc_rcv_test(x, y, s = s, split = split, threads = th, screening = "cached", screening_scale = "joint"))
  invisible(ipc_rcv_test_fast(x, y, s = s, split = split, threads = th, fuse_acos = best_fuse))

  set.seed(83000L + gi)
  for (r in seq_len(reps)) {
    for (v in sample(variants)) {
      t0 <- now_ms()
      if (v == "V0_reference_1t") {
        invisible(ipc_rcv_test(x, y, s = s, split = split, threads = 1L, screening = "reference", screening_scale = "joint"))
      } else if (v == "V0_cached_4t") {
        invisible(ipc_rcv_test(x, y, s = s, split = split, threads = th, screening = "cached", screening_scale = "joint"))
      } else {
        invisible(ipc_rcv_test_fast(x, y, s = s, split = split, threads = th, fuse_acos = best_fuse))
      }
      ms <- now_ms() - t0
      b_rows[[bidx]] <- data.frame(
        n = g$n, p = g$p, q = g$q, variant = v, engine = fit_fast$engine, rep = r,
        e2e_ms = ms, stringsAsFactors = FALSE
      )
      bidx <- bidx + 1L
    }
  }
}

b_raw <- do.call(rbind, b_rows)
write.csv(b_raw, file.path(out_dir, "e2e_raw.csv"), row.names = FALSE)
b_med <- aggregate(e2e_ms ~ n + p + q + variant + engine, data = b_raw, FUN = median)
v0c <- subset(b_med, variant == "V0_cached_4t", select = c("n","p","q","e2e_ms"))
names(v0c)[4] <- "v0_cached_ms"
b_med <- merge(b_med, v0c, by = c("n","p","q"))
b_med$speedup_vs_v0_cached <- round(b_med$v0_cached_ms / b_med$e2e_ms, 2)
b_med <- b_med[order(b_med$n, b_med$p, b_med$q, b_med$variant), ]
write.csv(b_med, file.path(out_dir, "e2e_summary.csv"), row.names = FALSE)
cat("\n=== End-to-End Summary (including all R overhead + 2-fold held-out estimates) ===\n")
print(b_med, row.names = FALSE)
