suppressPackageStartupMessages({ library(ipcHD); library(Rcpp) })
root <- "D:/2024zhang_zhu2/2024zhang_zhu/accel-process"
med <- read.csv(file.path(root, "results/stage7/grid2d_summary.csv"))
cat("=== V4a_ld vs V4b_fast at p=50 ===\n")
print(subset(med, p == 50 & variant %in% c("V4a_ld", "V4b_fast"))[, c("n","variant","fill_ms","score_ms","total_screen_ms")], row.names = FALSE)

Sys.setenv(PKG_CXXFLAGS = "-O2 -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage0_profile.cpp"))
Sys.setenv(PKG_CXXFLAGS = "-O3 -march=native -fopenmp", PKG_LIBS = "-fopenmp")
sourceCpp(file.path(root, "scripts/stage7_2d_crossover.cpp"))

set.seed(73001L); n <- 600L; p <- 100L
x <- matrix(rnorm(n * p), n, p); y <- matrix(rnorm(n * p), n, p)
y[, 1:3] <- 5 * x[, 1:3]^2 + y[, 1:3]
split <- sample(rep(1:2, each = n / 2L))
tr1 <- which(split == 1L); tr2 <- which(split == 2L)
xtr1 <- x[tr1, ]; ytr1 <- y[tr1, ]; xtr2 <- x[tr2, ]; ytr2 <- y[tr2, ]
sx1 <- rep(median(rowSums(xtr1^2)), p); sy1 <- rep(median(rowSums(ytr1^2)), p)
sx2 <- rep(median(rowSums(xtr2^2)), p); sy2 <- rep(median(rowSums(ytr2^2)), p)

# Test budget = 40 MiB (forces V0 into blocked screening, since full cache needs ~68.4 MiB)
invisible(ipc_rcv_test(x, y, s = 6L, split = split, threads = 4L, max_memory_mb = 40))
invisible(screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, 6L, 4L))
lm_rows <- list()
for (r in 1:6) {
  t0 <- now_ms()
  fit <- ipc_rcv_test(x, y, s = 6L, split = split, threads = 4L, max_memory_mb = 40)
  t_v0 <- now_ms() - t0
  f1 <- screen_v4b_fast_cpp(xtr1, ytr1, sx1, sy1, 6L, 4L)
  f2 <- screen_v4b_fast_cpp(xtr2, ytr2, sx2, sy2, 6L, 4L)
  lm_rows[[r]] <- data.frame(
    rep = r, v0_blocked_40mb_ms = t_v0,
    v0_extra_mb = fit$details$fold1$selected$screening$extra_memory_mb,
    v4b_ms = f1$total_screen_ms + f2$total_screen_ms, v4b_mem_mb = f1$mem_mb
  )
}
lm_df <- do.call(rbind, lm_rows)
write.csv(lm_df, file.path(root, "results/stage7/low_memory_40mb.csv"), row.names = FALSE)
cat("\n=== Low-Memory Budget Test: n=600, p=q=100, budget=40 MiB ===\n")
cat(sprintf("V0 blocked (budget=40 MiB, extra=%.2f MiB): median = %.2f ms\n",
            median(lm_df$v0_extra_mb), median(lm_df$v0_blocked_40mb_ms)))
cat(sprintf("V4b O(m log m) (used=%.2f MiB):            median = %.2f ms (%.1fx faster!)\n",
            median(lm_df$v4b_mem_mb), median(lm_df$v4b_ms),
            median(lm_df$v0_blocked_40mb_ms) / median(lm_df$v4b_ms)))
