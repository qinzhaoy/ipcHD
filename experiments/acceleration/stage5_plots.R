# Stage 5: Generate clean summary figures from Stage 1-4 CSV results
source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir()
fig_dir <- file.path(results_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

pdf_dev <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf

# --- Figure 1: Ablation breakdown at n=150, threads=4, p=q in {100, 300, 500} ---
s1 <- read.csv(file.path(results_dir, "stage1/summary_O3native.csv"))
s2 <- read.csv(file.path(results_dir, "stage2/summary.csv"))

dims <- c(100L, 300L, 500L)
pdf_dev(file.path(fig_dir, "fig1_ablation_stacked.pdf"), width = 10.5, height = 4.2)
par(mfrow = c(1, 3), mar = c(4.5, 4.2, 2.8, 1.0), mgp = c(2.5, 0.7, 0), las = 1)
cols <- c(alloc = "#7A8B99", fill = "#2B6CB0", score = "#D95F02")

for (d in dims) {
  r0 <- subset(s2, n == 150 & p == d & threads == 4 & variant == "V0_cached")
  r1 <- subset(s1, n == 150 & p == d & threads == 4 & variant == "V1_atan")
  r2 <- subset(s2, n == 150 & p == d & threads == 4 & variant == "V2_dot4")
  r3 <- subset(s2, n == 150 & p == d & threads == 4 & variant == "V3b_avx2_4x3")

  # Normalize V1 slightly against Stage 2 V0 if needed? No, show exact measured values from each stage
  # Note: V0, V2, V3b are paired in Stage 2; V1 is from Stage 1 (same O3native build).
  mat <- cbind(
    V0  = c(r0$alloc_ms, r0$fill_ms, r0$score_ms),
    V1  = c(r1$alloc_ms, r1$fill_ms, r1$score_ms),
    V2  = c(r2$alloc_ms, r2$fill_ms, r2$score_ms),
    V3b = c(r3$alloc_ms, r3$fill_ms, r3$score_ms)
  )
  tots <- colSums(mat)
  ymax <- max(tots) * 1.22
  bp <- barplot(mat, col = cols, border = NA, ylim = c(0, ymax),
                ylab = "Median screening time (ms)",
                main = sprintf("n = 150, p = q = %d (4 threads)", d),
                names.arg = c("V0\n(ipcHD)", "V1\n(atan)", "V2\n(+par fill)", "V3b\n(+AVX2 4x3)"))
  text(bp, tots, labels = sprintf("%.1f ms\n(%.1fx)", tots, tots[1] / tots),
       pos = 3, cex = 0.8, font = 2)
  if (d == 100L) {
    legend("topright", legend = c("alloc", "fill (kernel)", "score (dot/GEMM)"),
           fill = cols, border = NA, bty = "n", cex = 0.85)
  }
}
dev.off()

# --- Figure 2: Crossover curve V3b (O(m^2)) vs V4 (O(m log m)) + Memory ---
s3_coarse <- read.csv(file.path(results_dir, "stage3/summary.csv"))
s3_fine   <- read.csv(file.path(results_dir, "stage3/fine_summary.csv"))
s3 <- rbind(s3_coarse, s3_fine)
s3 <- s3[order(s3$n, s3$variant), ]

v0_c <- subset(s3, variant == "V0_cached")
v3_c <- subset(s3, variant == "V3b_avx2_4x3")
v4_c <- subset(s3, variant == "V4_nlogn")

pdf_dev(file.path(fig_dir, "fig2_crossover_n.pdf"), width = 9.8, height = 4.4)
par(mfrow = c(1, 2), mar = c(4.2, 4.4, 2.6, 1.0), mgp = c(2.6, 0.7, 0), las = 1)

# Panel A: Runtime (log-log)
plot(range(v3_c$n), range(c(v0_c$total_screen_ms, v3_c$total_screen_ms, v4_c$total_screen_ms)),
     log = "xy", type = "n", xlab = "Total sample size n (per-fold m = n/2)",
     ylab = "Median screening time (ms, log scale)",
     main = "Runtime Crossover (p = q = 50, 4 threads)")
grid(col = "gray88")
abline(v = 410, lty = 2, col = "gray40", lwd = 1.2)
lines(v0_c$n, v0_c$total_screen_ms, type = "b", pch = 15, col = "#6B7280", lwd = 1.8)
lines(v3_c$n, v3_c$total_screen_ms, type = "b", pch = 16, col = "#2B6CB0", lwd = 2.0)
lines(v4_c$n, v4_c$total_screen_ms, type = "b", pch = 17, col = "#C53030", lwd = 2.0)
text(435, 3.0, "Crossover\nn* ~ 410", adj = c(0, 0), cex = 0.85, col = "gray25", font = 2)
legend("topleft",
       legend = c("V0: ipcHD 0.1.1 (cached)", "V3b: AVX2 4x3 O(m^2)", "V4: Huo-Szekely O(m log m)"),
       col = c("#6B7280", "#2B6CB0", "#C53030"), pch = c(15, 16, 17), lwd = 2, bty = "n", cex = 0.82)

# Panel B: Working Memory (log-log)
plot(range(v3_c$n), range(c(v3_c$mem_mb, v4_c$mem_mb)),
     log = "xy", type = "n", xlab = "Total sample size n (per-fold m = n/2)",
     ylab = "Estimated working memory (MiB, log scale)",
     main = "Memory Footprint: O(m^2) vs O(m)")
grid(col = "gray88")
lines(v3_c$n, v3_c$mem_mb, type = "b", pch = 16, col = "#2B6CB0", lwd = 2.0)
lines(v4_c$n, v4_c$mem_mb, type = "b", pch = 17, col = "#C53030", lwd = 2.0)
text(2400, 320, "548.9 MiB", adj = c(1, 0), cex = 0.82, col = "#2B6CB0", font = 2)
text(2400, 3.3, "2.44 MiB\n(225x less)", adj = c(1, 0), cex = 0.82, col = "#C53030", font = 2)
legend("topleft",
       legend = c("V0 / V3b: O((p+q) m^2)", "V4: O((p+q) m)"),
       col = c("#2B6CB0", "#C53030"), pch = c(16, 17), lwd = 2, bty = "n", cex = 0.85)
dev.off()

# --- Figure 3: Multivariate ipc_estimate() speedup (4 threads) ---
s4 <- subset(read.csv(file.path(results_dir, "stage4/summary.csv")), threads == 4)
cases <- unique(s4[c("n", "p")])
cases <- cases[order(cases$n, cases$p), ]
labels <- sprintf("n=%d\np=%d", cases$n, cases$p)
m4 <- sapply(seq_len(nrow(cases)), function(i) {
  sub <- subset(s4, n == cases$n[i] & p == cases$p[i])
  c(E0 = sub$total_ms[sub$variant == "E0_baseline"],
    E1 = sub$total_ms[sub$variant == "E1_par_acos"],
    E2 = sub$total_ms[sub$variant == "E2_avx2_gram"])
})

pdf_dev(file.path(fig_dir, "fig3_estimate_speedup.pdf"), width = 8.4, height = 4.4)
par(mar = c(4.6, 4.4, 2.8, 1.0), mgp = c(2.6, 0.7, 0), las = 1)
bp <- barplot(m4, beside = TRUE, col = c("#6B7280", "#3182CE", "#DD6B20"), border = NA,
              ylim = c(0, max(m4) * 1.18), names.arg = labels,
              ylab = "Median runtime (ms)",
              main = "Multivariate ipc_estimate(): E0 vs E1 vs E2 (4 threads)")
sp <- m4["E0", ] / m4["E2", ]
text(bp[3, ], m4["E2", ], labels = sprintf("%.1fx", sp), pos = 3, cex = 0.82, font = 2, col = "#C05621")
legend("topleft",
       legend = c("E0: Baseline (ipcHD 0.1.1, Netlib Rblas)",
                  "E1: Netlib Rblas + parallel acos/lower-tri",
                  "E2: Parallel symmetric AVX2 4x3 WW^T + acos"),
       fill = c("#6B7280", "#3182CE", "#DD6B20"), border = NA, bty = "n", cex = 0.85)
dev.off()

cat("All 3 summary figures generated in:", fig_dir, "\n")
