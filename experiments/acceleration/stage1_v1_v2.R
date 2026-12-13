# Stage 1: Benchmark V1 (1D atan + uninitialized buffer) & V2 (+ parallel fill)
# against Baseline V0 (ipcHD 0.1.1), testing both -O2 and -O3 -march=native.
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

args <- commandArgs(trailingOnly = TRUE)
build_tag <- if (length(args) >= 1L) args[1L] else "O2"
cxx_flags <- if (build_tag == "O3native") "-O3 -march=native -fopenmp" else "-O2 -fopenmp"

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage1")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Load V0 clock + profiler (-O2, matching ipcHD 0.1.1) and Stage 1 prototype
Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage0_profile.cpp"))

Sys.setenv(PKG_CXXFLAGS = cxx_flags, PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage1_v1_v2.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  k <- min(3L, p, q)
  y[, seq_len(k)] <- 5 * x[, seq_len(k)]^2 + y[, seq_len(k)]
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

# Correctness suite: nonlinear, null, repeated ties, constant column
run_correctness <- function() {
  cat("=== Running Stage 1 numerical & edge-case checks (", build_tag, ") ===\n", sep = "")
  cases <- list(
    nonlinear = make_case(150L, 60L, 60L, 101L),
    null_indep = {
      set.seed(102L)
      list(x = matrix(rnorm(150 * 40), 150, 40),
           y = matrix(rnorm(150 * 40), 150, 40),
           split = sample(rep(1:2, each = 75L)))
    },
    with_ties_and_const = {
      set.seed(103L)
      x <- matrix(round(rnorm(120 * 30), 1), 120, 30)
      y <- matrix(round(rnorm(120 * 30), 1), 120, 30)
      y[, 1] <- x[, 1]^2
      x[, 5] <- 3.14 # constant column
      y[, 7] <- -1.0 # constant column
      list(x = x, y = y, split = sample(rep(1:2, each = 60L)))
    }
  )
  max_err_all <- 0
  for (nm in names(cases)) {
    dat <- cases[[nm]]
    ref <- ipc_rcv_test(dat$x, dat$y, s = 6L, split = dat$split, threads = 4L,
                        screening = "cached", screening_scale = "joint")
    tr1 <- which(dat$split == 1L)
    xtr <- dat$x[tr1, , drop = FALSE]; ytr <- dat$y[tr1, , drop = FALSE]
    sx <- rep(median(rowSums(xtr^2)), ncol(xtr))
    sy <- rep(median(rowSums(ytr^2)), ncol(ytr))
    # Mark constant columns NA (same convention as ipcHD)
    sx[apply(xtr, 2, function(v) length(unique(v)) <= 1L)] <- NA_real_
    sy[apply(ytr, 2, function(v) length(unique(v)) <= 1L)] <- NA_real_

    for (pf in c(FALSE, TRUE)) {
      res <- screen_atan_cpp(xtr, ytr, sx, sy, 6L, 4L, pf)
      pref <- ref$details$fold1$selected$pairs
      err <- max(abs(res$pairs$ipc2 - pref$ipc2))
      max_err_all <- max(max_err_all, err)
      if (!identical(as.integer(res$pairs$x), as.integer(pref$x)) ||
          !identical(as.integer(res$pairs$y), as.integer(pref$y)) ||
          err >= 1e-11) {
        print(pref); print(res$pairs)
        stop(sprintf("Check failed on %s (pf=%s): err=%.3e", nm, pf, err))
      }
    }
    cat(sprintf("  [PASS] %-20s max_score_diff=%.3e\n", nm, err))
  }
  max_err_all
}
max_err_check <- run_correctness()

grid <- rbind(
  data.frame(group = "dim_sweep", n = 150L, p = c(50L, 100L, 300L, 500L), q = c(50L, 100L, 300L, 500L)),
  data.frame(group = "n_sweep",   n = c(80L, 240L, 600L), p = 50L, q = 50L)
)
s <- 6L
reps <- 10L
variants <- c("V0_cached", "V1_atan", "V2_atan_parfill")

raw_rows <- list()
idx <- 1L

for (gi in seq_len(nrow(grid))) {
  g <- grid[gi, ]
  dat <- make_case(g$n, g$p, g$q, seed = 20260000L + gi)
  x <- dat$x; y <- dat$y; split <- dat$split
  tr1 <- which(split == 1L); tr2 <- which(split == 2L)
  xtr1 <- x[tr1, , drop = FALSE]; ytr1 <- y[tr1, , drop = FALSE]
  xtr2 <- x[tr2, , drop = FALSE]; ytr2 <- y[tr2, , drop = FALSE]
  sx1 <- rep(median(rowSums(xtr1^2)), g$p); sy1 <- rep(median(rowSums(ytr1^2)), g$q)
  sx2 <- rep(median(rowSums(xtr2^2)), g$p); sy2 <- rep(median(rowSums(ytr2^2)), g$q)

  # Thread sweep for key sizes, 1 & 4 for others
  th_set <- if (g$n == 150L && g$p %in% c(100L, 500L)) c(1L, 2L, 4L, 8L) else c(1L, 4L)

  for (th in th_set) {
    # Warm-up all 3 variants
    invisible(profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th))
    invisible(screen_atan_cpp(xtr1, ytr1, sx1, sy1, s, th, FALSE))
    invisible(screen_atan_cpp(xtr1, ytr1, sx1, sy1, s, th, TRUE))

    set.seed(9000L + gi * 100L + th)
    for (r in seq_len(reps)) {
      ord <- sample(variants)
      for (v in ord) {
        if (v == "V0_cached") {
          f1 <- profile_v0_screen(xtr1, ytr1, sx1, sy1, s, th)
          f2 <- profile_v0_screen(xtr2, ytr2, sx2, sy2, s, th)
        } else if (v == "V1_atan") {
          f1 <- screen_atan_cpp(xtr1, ytr1, sx1, sy1, s, th, FALSE)
          f2 <- screen_atan_cpp(xtr2, ytr2, sx2, sy2, s, th, FALSE)
        } else {
          f1 <- screen_atan_cpp(xtr1, ytr1, sx1, sy1, s, th, TRUE)
          f2 <- screen_atan_cpp(xtr2, ytr2, sx2, sy2, s, th, TRUE)
        }
        raw_rows[[idx]] <- data.frame(
          build = build_tag, group = g$group, n = g$n, p = g$p, q = g$q,
          threads = th, variant = v, rep = r,
          alloc_ms = f1$alloc_ms + f2$alloc_ms,
          fill_ms = f1$fill_ms + f2$fill_ms,
          score_ms = f1$score_ms + f2$score_ms,
          merge_ms = f1$merge_ms + f2$merge_ms,
          total_screen_ms = f1$total_screen_ms + f2$total_screen_ms,
          stringsAsFactors = FALSE
        )
        idx <- idx + 1L
      }
    }
    cat(sprintf("[%s] Done n=%d p=%d threads=%d\n", build_tag, g$n, g$p, th))
  }
}

raw <- do.call(rbind, raw_rows)
write.csv(raw, file.path(out_dir, paste0("raw_", build_tag, ".csv")), row.names = FALSE)

med <- aggregate(cbind(alloc_ms, fill_ms, score_ms, total_screen_ms) ~
                 build + group + n + p + q + threads + variant, data = raw, FUN = median)
v0_ref <- subset(med, variant == "V0_cached", select = c("n", "p", "q", "threads", "total_screen_ms"))
names(v0_ref)[5] <- "v0_total_ms"
med <- merge(med, v0_ref, by = c("n", "p", "q", "threads"))
med$speedup_vs_v0 <- round(med$v0_total_ms / med$total_screen_ms, 2)
med <- med[order(med$group, med$n, med$p, med$threads, med$variant), ]
write.csv(med, file.path(out_dir, paste0("summary_", build_tag, ".csv")), row.names = FALSE)
print(med[, c("n","p","threads","variant","alloc_ms","fill_ms","score_ms","total_screen_ms","speedup_vs_v0")],
      row.names = FALSE)
