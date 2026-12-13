# Stage 9: Generate Phase 2 summary figures (fig4, fig5, fig6)
source("experiments/acceleration/paths.R")
results_dir <- acceleration_results_dir()
fig_dir <- file.path(results_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
pdf_dev <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf

# --- Figure 4: Stage 6 V3 Micro-kernel / K-blocking & 16-Core Thread Scaling ---
s6_o2 <- read.csv(file.path(results_dir, "stage6/microkernel_summary_O2portable.csv"))
s6_o3 <- read.csv(file.path(results_dir, "stage6/microkernel_summary_O3native.csv"))
s6_th <- read.csv(file.path(results_dir, "stage6/thread_scaling_summary.csv"))

pdf_dev(file.path(fig_dir, "fig4_v3_tuning_and_threads.pdf"), width = 10.6, height = 4.5)
par(mfrow = c(1, 2), mar = c(5.2, 4.4, 2.8, 1.0), mgp = c(2.6, 0.7, 0), las = 1)

# Panel A: Micro-kernel comparison at 4 threads (n150_p500 & n600_p100)
get_sc <- function(df, cs, cfg) subset(df, case == cs & threads == 4 & config == cfg)$score_ms
mat6 <- rbind(
  `n=150, p=500` = c(
    get_sc(s6_o2, "n150_p500", "scalar_4x3_full"),
    get_sc(s6_o3, "n150_p500", "avx2_6x2_full"),
    get_sc(s6_o3, "n150_p500", "avx2_4x3_full"),
    get_sc(s6_o3, "n150_p500", "avx2_4x3_bk512")
  ),
  `n=600, p=100` = c(
    get_sc(s6_o2, "n600_p100", "scalar_4x3_bk512"),
    get_sc(s6_o3, "n600_p100", "avx2_6x2_full"),
    get_sc(s6_o3, "n600_p100", "avx2_4x3_full"),
    get_sc(s6_o3, "n600_p100", "avx2_4x3_bk512")
  )
)
colnames(mat6) <- c("O2 scalar\n4x3", "AVX2 6x2\n(no K-blk)", "AVX2 4x3\n(no K-blk)", "AVX2 4x3\n(K-blk 512)")
bp <- barplot(mat6, beside = TRUE, col = c("#2B6CB0", "#DD6B20"), border = NA,
              ylim = c(0, max(mat6) * 1.22), ylab = "Median scoring time (ms, 4 threads)",
              main = "V3 Micro-Kernel & K-Blocking Ablation")
text(bp, mat6, labels = sprintf("%.1f", mat6), pos = 3, cex = 0.78, font = 2)
legend("topright", legend = rownames(mat6), fill = c("#2B6CB0", "#DD6B20"), border = NA, bty = "n", cex = 0.85)

# Panel B: 1..16 thread scaling on (150, 500, 500)
plot(s6_th$threads, s6_th$total_screen_ms, type = "b", pch = 16, lwd = 2.2, col = "#2B6CB0",
     xaxt = "n", ylim = c(0, max(s6_th$total_screen_ms) * 1.12),
     xlab = "OpenMP threads (Core Ultra 9 285H: 16 cores)",
     ylab = "Median screening time (ms)",
     main = "Thread Scaling (n=150, p=q=500, V3c)")
axis(1, at = s6_th$threads)
grid(col = "gray88")
lines(s6_th$threads, s6_th$score_ms, type = "b", pch = 17, lwd = 1.6, lty = 2, col = "#DD6B20")
lines(s6_th$threads, s6_th$fill_ms, type = "b", pch = 15, lwd = 1.6, lty = 3, col = "#2F855A")
text(s6_th$threads, s6_th$total_screen_ms,
     labels = sprintf("%.1f\n(%.1fx)", s6_th$total_screen_ms, s6_th$speedup_vs_1t),
     pos = c(4, 3, 3, 3, 3, 3), cex = 0.72, col = "#1A365D", font = 2)
legend("topright", legend = c("Total screening", "Scoring (4x3 bk512)", "Fill (1D atan)"),
       col = c("#2B6CB0", "#DD6B20", "#2F855A"), pch = c(16, 17, 15), lty = c(1, 2, 3),
       lwd = c(2.2, 1.6, 1.6), bty = "n", cex = 0.82)
dev.off()

# --- Figure 5: 2D Crossover Frontier Phase Diagram (p x n) ---
f2d <- read.csv(file.path(results_dir, "stage7/frontier_2d.csv"))
ps <- sort(unique(f2d$p)); ns <- sort(unique(f2d$n))
zmat <- matrix(NA_real_, nrow = length(ps), ncol = length(ns))
for (i in seq_along(ps)) {
  for (j in seq_along(ns)) {
    sub <- subset(f2d, p == ps[i] & n == ns[j])
    zmat[i, j] <- log2(sub$total_screen_ms_V3c / sub$total_screen_ms_V4b)
  }
}

pdf_dev(file.path(fig_dir, "fig5_2d_crossover_frontier.pdf"), width = 8.8, height = 4.8)
par(mar = c(4.6, 4.8, 3.0, 1.4), mgp = c(2.8, 0.7, 0), las = 1)
pal <- colorRampPalette(c("#2B6CB0", "#90CDF4", "#F7FAFC", "#FEB2B2", "#C53030"))(101)
image(seq_along(ns), seq_along(ps), t(zmat), col = pal, zlim = c(-2.8, 2.8),
      xaxt = "n", yaxt = "n",
      xlab = "Total sample size n (per-fold m = n/2)",
      ylab = "Dimension p = q",
      main = "2D Engine Phase Map: V3c (Blue) vs V4b O(m log m) (Red), 4 threads")
axis(1, at = seq_along(ns), labels = ns)
axis(2, at = seq_along(ps), labels = ps)
for (i in seq_along(ps)) {
  for (j in seq_along(ns)) {
    sub <- subset(f2d, p == ps[i] & n == ns[j])
    ratio <- sub$total_screen_ms_V3c / sub$total_screen_ms_V4b
    txt <- if (ratio >= 1) sprintf("V4b\n%.2fx", ratio) else sprintf("V3c\n%.2fx", 1 / ratio)
    tcol <- if (abs(zmat[i, j]) > 1.3) "white" else "black"
    text(j, i, txt, cex = 0.80, font = 2, col = tcol)
  }
}
box()
dev.off()

# --- Figure 6: End-to-End Speedup & Synthetic 400-Trial 500-Dim Simulation Wall Time ---
e2e <- read.csv(file.path(results_dir, "stage8/e2e_summary.csv"))
sim9 <- read.csv(file.path(results_dir, "stage9/real_sim_timing.csv"))

pdf_dev(file.path(fig_dir, "fig6_e2e_and_realsim.pdf"), width = 10.6, height = 4.5)
par(mfrow = c(1, 2), mar = c(5.2, 4.4, 2.8, 1.0), mgp = c(2.6, 0.7, 0), las = 1)

# Panel A: End-to-end speedup vs V0_cached_4t
ad <- subset(e2e, variant == "Adaptive_4t")
ad <- ad[order(ad$n, ad$p, ad$q), ]
lbls <- sprintf("n=%d\n%dx%d", ad$n, ad$p, ad$q)
bar_cols <- ifelse(ad$engine == "V4b_nlogn", "#C53030", "#2B6CB0")
bp1 <- barplot(ad$speedup_vs_v0_cached, names.arg = rep("", nrow(ad)), col = bar_cols, border = NA,
               ylim = c(0, max(ad$speedup_vs_v0_cached) * 1.18),
               ylab = "End-to-end speedup vs ipcHD 0.1.1 (4t)",
               main = "Full End-to-End ipc_rcv_test() Speedup")
mtext(lbls, side = 1, at = bp1, line = 1.3, cex = 0.72)
abline(h = 1, lty = 2, col = "gray45")
text(bp1, ad$speedup_vs_v0_cached, labels = sprintf("%.1fx", ad$speedup_vs_v0_cached),
     pos = 3, cex = 0.82, font = 2)
legend("topleft", legend = c("Auto-selected V3c (AVX2 4x3 bk512)", "Auto-selected V4b (O(m log m))"),
       fill = c("#2B6CB0", "#C53030"), border = NA, bty = "n", cex = 0.82)

# Panel B: Synthetic 400-trial 500-dim simulation wall time (stacked: datagen + test)
datagen_s <- sim9$with_datagen_sec - sim9$test_only_sec
smat <- rbind(datagen = datagen_s, test = sim9$test_only_sec)
colnames(smat) <- c("V0 ipcHD 0.1.1\n(4 threads)", "Adaptive V3c\n(4 threads)", "Adaptive V3c\n(8 threads)")
bp2 <- barplot(smat, col = c("#A0AEC0", "#DD6B20"), border = NA,
               ylim = c(0, max(sim9$with_datagen_sec) * 1.2),
               ylab = "Total wall-clock time (seconds, 400 trials)",
               main = "500-Dim Synthetic Simulation (Model I & III, 400 Calls)")
text(bp2, sim9$with_datagen_sec,
     labels = sprintf("%.1f s total\n(test %.1f s, %.1fx)",
                      sim9$with_datagen_sec, sim9$test_only_sec, sim9$speedup_test_only),
     pos = 3, cex = 0.80, font = 2)
legend("topright", legend = c("AR(1) data generation (R)", "400 IPC-RCV tests"),
       fill = c("#A0AEC0", "#DD6B20"), border = NA, bty = "n", cex = 0.84)
dev.off()

cat("Phase 2 figures generated successfully!\n")
