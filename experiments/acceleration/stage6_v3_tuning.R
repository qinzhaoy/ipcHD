# Stage 6: V3 micro-architecture tuning, K-blocking, portability (-O2 vs -O3-native),
# and full thread scaling (1, 2, 4, 8, 12, 16) on Core Ultra 9 285H.
suppressPackageStartupMessages({
  library(ipcHD)
  library(Rcpp)
})

args <- commandArgs(trailingOnly = TRUE)
build_tag <- if (length(args) >= 1L) args[1L] else "O3native"
cxx_flags <- if (build_tag == "O2portable") "-O2 -fopenmp" else "-O3 -march=native -fopenmp"

source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir("results/acceleration-rerun")
out_dir <- file.path(results_dir, "stage6")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(PKG_CXXFLAGS = cxx_flags, PKG_LIBS = "-fopenmp")
sourceCpp(file.path(acceleration_source_dir, "stage6_v3_tuning.cpp"), rebuild = TRUE)

make_case <- function(n, p, q, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(rnorm(n * q), n, q)
  y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
  split <- sample(rep(1:2, each = n / 2L))
  list(x = x, y = y, split = split)
}

s <- 6L

# Part A: Micro-kernel & K-blocking ablation on (150, 500, 500) [L=2775] and (600, 100, 100) [L=44850]
cases_a <- list(
  list(name = "n150_p500", n = 150L, p = 500L, q = 500L, seed = 601L),
  list(name = "n600_p100", n = 600L, p = 100L, q = 100L, seed = 602L)
)
configs_a <- if (build_tag == "O2portable") {
  list(
    list(label = "scalar_4x3_full",  km = "scalar_4x3", bk = 0L),
    list(label = "scalar_4x3_bk512", km = "scalar_4x3", bk = 512L)
  )
} else {
  list(
    list(label = "scalar_4x3_full",  km = "scalar_4x3", bk = 0L),
    list(label = "avx2_4x3_full",    km = "avx2_4x3",   bk = 0L),
    list(label = "avx2_4x3_bk256",   km = "avx2_4x3",   bk = 256L),
    list(label = "avx2_4x3_bk512",   km = "avx2_4x3",   bk = 512L),
    list(label = "avx2_6x2_full",    km = "avx2_6x2",   bk = 0L),
    list(label = "avx2_6x2_bk512",   km = "avx2_6x2",   bk = 512L)
  )
}

rows_a <- list(); idx <- 1L
for (cs in cases_a) {
  dat <- make_case(cs$n, cs$p, cs$q, cs$seed)
  tr1 <- which(dat$split == 1L); tr2 <- which(dat$split == 2L)
  xtr1 <- dat$x[tr1, ]; ytr1 <- dat$y[tr1, ]; xtr2 <- dat$x[tr2, ]; ytr2 <- dat$y[tr2, ]
  sx1 <- rep(median(rowSums(xtr1^2)), cs$p); sy1 <- rep(median(rowSums(ytr1^2)), cs$q)
  sx2 <- rep(median(rowSums(xtr2^2)), cs$p); sy2 <- rep(median(rowSums(ytr2^2)), cs$q)

  # Verify exact match with first config
  base_res <- screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, 4L, configs_a[[1]]$km, configs_a[[1]]$bk)
  for (cfg in configs_a) {
    chk <- screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, 4L, cfg$km, cfg$bk)
    stopifnot(identical(as.integer(chk$pairs$x), as.integer(base_res$pairs$x)),
              identical(as.integer(chk$pairs$y), as.integer(base_res$pairs$y)),
              max(abs(chk$pairs$ipc2 - base_res$pairs$ipc2)) < 1e-13)
  }

  for (th in c(1L, 4L)) {
    reps <- 8L
    set.seed(6100L + cs$n + th)
    for (r in seq_len(reps)) {
      for (ci in sample(seq_along(configs_a))) {
        cfg <- configs_a[[ci]]
        f1 <- screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, th, cfg$km, cfg$bk)
        f2 <- screen_stage6_cpp(xtr2, ytr2, sx2, sy2, s, th, cfg$km, cfg$bk)
        rows_a[[idx]] <- data.frame(
          build = build_tag, case = cs$name, n = cs$n, p = cs$p, threads = th,
          config = cfg$label, rep = r,
          fill_ms = f1$fill_ms + f2$fill_ms,
          score_ms = f1$score_ms + f2$score_ms,
          total_screen_ms = f1$total_screen_ms + f2$total_screen_ms,
          stringsAsFactors = FALSE
        )
        idx <- idx + 1L
      }
    }
  }
}
raw_a <- do.call(rbind, rows_a)
write.csv(raw_a, file.path(out_dir, paste0("microkernel_raw_", build_tag, ".csv")), row.names = FALSE)
med_a <- aggregate(cbind(fill_ms, score_ms, total_screen_ms) ~ build + case + n + p + threads + config,
                   data = raw_a, FUN = median)
med_a <- med_a[order(med_a$case, med_a$threads, med_a$score_ms), ]
write.csv(med_a, file.path(out_dir, paste0("microkernel_summary_", build_tag, ".csv")), row.names = FALSE)
cat("=== Stage 6 Part A (", build_tag, ") ===\n", sep = "")
print(med_a, row.names = FALSE)

# Part B: Full thread scaling 1, 2, 4, 8, 12, 16 on O3native (best config)
if (build_tag == "O3native") {
  best_500 <- subset(med_a, case == "n150_p500" & threads == 4)[1, ]$config
  best_cfg <- Filter(function(c) c$label == best_500, configs_a)[[1]]
  cat("\n=== Stage 6 Part B: Thread scaling (1..16) using", best_cfg$label, "===\n")
  dat <- make_case(150L, 500L, 500L, 601L)
  tr1 <- which(dat$split == 1L); tr2 <- which(dat$split == 2L)
  xtr1 <- dat$x[tr1, ]; ytr1 <- dat$y[tr1, ]; xtr2 <- dat$x[tr2, ]; ytr2 <- dat$y[tr2, ]
  sx1 <- rep(median(rowSums(xtr1^2)), 500L); sy1 <- rep(median(rowSums(ytr1^2)), 500L)
  sx2 <- rep(median(rowSums(xtr2^2)), 500L); sy2 <- rep(median(rowSums(ytr2^2)), 500L)

  th_rows <- list(); tidx <- 1L
  for (th in c(1L, 2L, 4L, 8L, 12L, 16L)) {
    invisible(screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, th, best_cfg$km, best_cfg$bk))
    for (r in 1:8) {
      f1 <- screen_stage6_cpp(xtr1, ytr1, sx1, sy1, s, th, best_cfg$km, best_cfg$bk)
      f2 <- screen_stage6_cpp(xtr2, ytr2, sx2, sy2, s, th, best_cfg$km, best_cfg$bk)
      th_rows[[tidx]] <- data.frame(
        config = best_cfg$label, threads = th, threads_used = f1$threads_used, rep = r,
        fill_ms = f1$fill_ms + f2$fill_ms, score_ms = f1$score_ms + f2$score_ms,
        total_screen_ms = f1$total_screen_ms + f2$total_screen_ms,
        stringsAsFactors = FALSE
      )
      tidx <- tidx + 1L
    }
  }
  th_raw <- do.call(rbind, th_rows)
  write.csv(th_raw, file.path(out_dir, "thread_scaling_raw.csv"), row.names = FALSE)
  th_med <- aggregate(cbind(fill_ms, score_ms, total_screen_ms) ~ config + threads + threads_used,
                      data = th_raw, FUN = median)
  th_med$speedup_vs_1t <- round(th_med$total_screen_ms[th_med$threads == 1] / th_med$total_screen_ms, 2)
  write.csv(th_med, file.path(out_dir, "thread_scaling_summary.csv"), row.names = FALSE)
  print(th_med, row.names = FALSE)
}
