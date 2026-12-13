# Stage 0: Fine-grained profiling of Baseline V0 (ipcHD 0.1.1)
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage0")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Compile instrumented V0 replica with identical -O2 flags as ipcHD 0.1.1
Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed = 20261212L) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  k <- min(3L, p, q)
  y[, seq_len(k)] <- 5 * x[, seq_len(k)]^2 + y[, seq_len(k)]
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

grid <- rbind(
  data.frame(group = "dim_sweep", n = 150L, p = c(50L, 100L, 300L, 500L), q = c(50L, 100L, 300L, 500L)),
  data.frame(group = "n_sweep",   n = c(80L, 240L, 600L), p = 50L, q = 50L)
)
threads_list <- c(1L, 4L)
s <- 6L
reps <- 10L

raw_rows <- list()
idx <- 1L

for (gi in seq_len(nrow(grid))) {
  g <- grid[gi, ]
  dat <- make_case(g$n, g$p, g$q, seed = 20260000L + gi)
  x <- dat$x; y <- dat$y; split <- dat$split
  tr1 <- which(split == 1L); te1 <- which(split == 2L)
  tr2 <- which(split == 2L); te2 <- which(split == 1L)

  # Pre-check numerical identity once against actual ipcHD::ipc_rcv_test
  ref <- ipc_rcv_test(x, y, s = s, split = split, threads = 4L,
                      screening = "cached", screening_scale = "joint")
  sx1 <- rep(median(rowSums(x[tr1, , drop = FALSE]^2)), g$p)
  sy1 <- rep(median(rowSums(y[tr1, , drop = FALSE]^2)), g$q)
  sx2 <- rep(median(rowSums(x[tr2, , drop = FALSE]^2)), g$p)
  sy2 <- rep(median(rowSums(y[tr2, , drop = FALSE]^2)), g$q)

  chk1 <- profile_v0_screen(x[tr1, , drop = FALSE], y[tr1, , drop = FALSE], sx1, sy1, s, 4L)
  p_ref <- ref$details$fold1$selected$pairs
  stopifnot(identical(as.integer(chk1$pairs$x), as.integer(p_ref$x)),
            identical(as.integer(chk1$pairs$y), as.integer(p_ref$y)),
            max(abs(chk1$pairs$ipc2 - p_ref$ipc2)) < 1e-14)

  for (th in threads_list) {
    # Warm-up
    invisible(ipc_rcv_test(x, y, s = s, split = split, threads = th,
                           screening = "cached", screening_scale = "joint"))
    invisible(profile_v0_screen(x[tr1, , drop = FALSE], y[tr1, , drop = FALSE], sx1, sy1, s, th))

    for (r in seq_len(reps)) {
      # 1. End-to-end actual ipcHD::ipc_rcv_test()
      t0 <- now_ms()
      fit <- ipc_rcv_test(x, y, s = s, split = split, threads = th,
                          screening = "cached", screening_scale = "joint")
      total_v0_ms <- now_ms() - t0

      # 2. Decomposed two-fold timing
      t_prep0 <- now_ms()
      xtr1 <- x[tr1, , drop = FALSE]; ytr1 <- y[tr1, , drop = FALSE]
      xte1 <- x[te1, , drop = FALSE]; yte1 <- y[te1, , drop = FALSE]
      xtr2 <- x[tr2, , drop = FALSE]; ytr2 <- y[tr2, , drop = FALSE]
      xte2 <- x[te2, , drop = FALSE]; yte2 <- y[te2, , drop = FALSE]
      sx1_r <- rep(median(rowSums(xtr1^2)), ncol(xtr1))
      sy1_r <- rep(median(rowSums(ytr1^2)), ncol(ytr1))
      sx2_r <- rep(median(rowSums(xtr2^2)), ncol(xtr2))
      sy2_r <- rep(median(rowSums(ytr2^2)), ncol(ytr2))
      r_prep_ms <- now_ms() - t_prep0

      f1 <- profile_v0_screen(xtr1, ytr1, sx1_r, sy1_r, s, th)
      f2 <- profile_v0_screen(xtr2, ytr2, sx2_r, sy2_r, s, th)

      t_ho0 <- now_ms()
      ux1 <- unique(f1$pairs$x); uy1 <- unique(f1$pairs$y)
      ux2 <- unique(f2$pairs$x); uy2 <- unique(f2$pairs$y)
      invisible(ipc_estimate(xte1[, ux1, drop = FALSE], yte1[, uy1, drop = FALSE]))
      invisible(ipc_estimate(xte2[, ux2, drop = FALSE], yte2[, uy2, drop = FALSE]))
      heldout_ms <- now_ms() - t_ho0

      raw_rows[[idx]] <- data.frame(
        group = g$group, n = g$n, p = g$p, q = g$q, threads = th,
        threads_used = f1$threads_used, rep = r,
        total_v0_ms = total_v0_ms,
        r_prep_ms = r_prep_ms,
        alloc_ms = f1$alloc_ms + f2$alloc_ms,
        fill_ms = f1$fill_ms + f2$fill_ms,
        score_ms = f1$score_ms + f2$score_ms,
        merge_ms = f1$merge_ms + f2$merge_ms,
        heldout_ms = heldout_ms,
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
    cat(sprintf("Done group=%s n=%d p=%d threads=%d\n", g$group, g$n, g$p, th))
  }
}

raw <- do.call(rbind, raw_rows)
write.csv(raw, file.path(out_dir, "raw.csv"), row.names = FALSE)

agg <- aggregate(
  cbind(total_v0_ms, r_prep_ms, alloc_ms, fill_ms, score_ms, merge_ms, heldout_ms) ~
    group + n + p + q + threads,
  data = raw, FUN = median
)
agg$sum_parts_ms <- agg$r_prep_ms + agg$alloc_ms + agg$fill_ms + agg$score_ms + agg$merge_ms + agg$heldout_ms
agg$fill_pct  <- round(100 * agg$fill_ms  / agg$sum_parts_ms, 1)
agg$score_pct <- round(100 * agg$score_ms / agg$sum_parts_ms, 1)
agg$other_pct <- round(100 * (agg$r_prep_ms + agg$alloc_ms + agg$merge_ms + agg$heldout_ms) / agg$sum_parts_ms, 1)
agg <- agg[order(agg$group, agg$n, agg$p, agg$threads), ]
write.csv(agg, file.path(out_dir, "summary.csv"), row.names = FALSE)
print(agg, row.names = FALSE)
