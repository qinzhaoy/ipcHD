# Stage 2: Benchmark V3a (default Rblas DGEMM) & V3b (4x3 AVX2/FMA register-blocked GEMM)
# against V2 (dot4) and V0 (ipcHD 0.1.1 baseline).
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage2")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# V0 profiler at -O2 (exact ipcHD 0.1.1 flags)
Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"))

# Stage 2 kernels at -O3 -march=native (enables AVX2 + FMA!)
Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage2_v3_gemm.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  k <- min(3L, p, q)
  y[, seq_len(k)] <- 5 * x[, seq_len(k)]^2 + y[, seq_len(k)]
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

# Correctness check (including non-multiple-of-4/3 dimensions like 53 x 47!)
cat("=== Running Stage 2 correctness checks ===\n")
for (cfg in list(list(n = 150L, p = 53L, q = 47L, seed = 201L),
                 list(n = 150L, p = 100L, q = 100L, seed = 202L))) {
  dat <- make_case(cfg$n, cfg$p, cfg$q, cfg$seed)
  ref <- ipc_rcv_test(dat$x, dat$y, s = 6L, split = dat$split, threads = 4L,
                      screening = "cached", screening_scale = "joint")
  tr1 <- which(dat$split == 1L)
  xtr <- dat$x[tr1, , drop = FALSE]; ytr <- dat$y[tr1, , drop = FALSE]
  sx <- rep(median(rowSums(xtr^2)), cfg$p); sy <- rep(median(rowSums(ytr^2)), cfg$q)
  pref <- ref$details$fold1$selected$pairs
  for (md in c("V2_dot4", "V3a_blas_gemm", "V3b_avx2_4x3")) {
    res <- screen_stage2_cpp(xtr, ytr, sx, sy, 6L, 4L, md)
    err <- max(abs(res$pairs$ipc2 - pref$ipc2))
    stopifnot(identical(as.integer(res$pairs$x), as.integer(pref$x)),
              identical(as.integer(res$pairs$y), as.integer(pref$y)),
              err < 1e-12)
    cat(sprintf("  [PASS] %dx%d %-14s avx2=%s max_diff=%.3e\n",
                cfg$p, cfg$q, md, res$avx2_enabled, err))
  }
}

grid <- data.frame(
  n = c(150L, 150L, 150L, 150L, 240L, 600L),
  p = c(50L,  100L, 300L, 500L, 50L,  50L),
  q = c(50L,  100L, 300L, 500L, 50L,  50L)
)
s <- 6L
reps <- 10L
raw_rows <- list()
idx <- 1L

for (gi in seq_len(nrow(grid))) {
  g <- grid[gi, ]
  dat <- make_case(g$n, g$p, g$q, seed = 20261000L + gi)
  x <- dat$x; y <- dat$y; split <- dat$split
  tr1 <- which(split == 1L); tr2 <- which(split == 2L)
  xtr1 <- x[tr1, , drop = FALSE]; ytr1 <- y[tr1, , drop = FALSE]
  xtr2 <- x[tr2, , drop = FALSE]; ytr2 <- y[tr2, , drop = FALSE]
  sx1 <- rep(median(rowSums(xtr1^2)), g$p); sy1 <- rep(median(rowSums(ytr1^2)), g$q)
  sx2 <- rep(median(rowSums(xtr2^2)), g$p); sy2 <- rep(median(rowSums(ytr2^2)), g$q)

  th_set <- if (g$n == 150L && g$p %in% c(100L, 500L)) c(1L, 4L, 8L) else c(1L, 4L)

  for (th in th_set) {
    variants <- c("V0_cached", "V2_dot4", "V3b_avx2_4x3")
    if (th == 1L) variants <- c(variants, "V3a_blas_gemm") # Rblas is single-threaded

    # Warm-up
    for (v in variants) {
      if (v == "V0_cached") invisible(profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th))
      else invisible(screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, v))
    }

    set.seed(7000L + gi * 100L + th)
    for (r in seq_len(reps)) {
      for (v in sample(variants)) {
        if (v == "V0_cached") {
          f1 <- profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th)
          f2 <- profile_v0_screen(xtr2, ytr2, sx2, sy2, s, th)
        } else {
          f1 <- screen_stage2_cpp(xtr1, ytr1, sx1, sy1, s, th, v)
          f2 <- screen_stage2_cpp(xtr2, ytr2, sx2, sy2, s, th, v)
        }
        raw_rows[[idx]] <- data.frame(
          n = g$n, p = g$p, q = g$q, threads = th, variant = v, rep = r,
          alloc_ms = f1$alloc_ms + f2$alloc_ms,
          fill_ms = f1$fill_ms + f2$fill_ms,
          score_ms = f1$score_ms + f2$score_ms,
          total_screen_ms = f1$total_screen_ms + f2$total_screen_ms,
          stringsAsFactors = FALSE
        )
        idx <- idx + 1L
      }
    }
    cat(sprintf("Done n=%d p=%d threads=%d\n", g$n, g$p, th))
  }
}

raw <- do.call(rbind, raw_rows)
write.csv(raw, file.path(out_dir, "raw.csv"), row.names = FALSE)

med <- aggregate(cbind(alloc_ms, fill_ms, score_ms, total_screen_ms) ~
                 n + p + q + threads + variant, data = raw, FUN = median)
v0_ref <- subset(med, variant == "V0_cached", select = c("n", "p", "q", "threads", "total_screen_ms", "score_ms"))
names(v0_ref)[5:6] <- c("v0_total_ms", "v0_score_ms")
med <- merge(med, v0_ref, by = c("n", "p", "q", "threads"))
med$total_speedup_vs_v0 <- round(med$v0_total_ms / med$total_screen_ms, 2)
med$score_speedup_vs_v0 <- round(med$v0_score_ms / med$score_ms, 2)
med <- med[order(med$n, med$p, med$threads, med$variant), ]
write.csv(med, file.path(out_dir, "summary.csv"), row.names = FALSE)
print(med[, c("n","p","threads","variant","fill_ms","score_ms","total_screen_ms","score_speedup_vs_v0","total_speedup_vs_v0")],
      row.names = FALSE)
