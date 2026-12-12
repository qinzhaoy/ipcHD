# Generate compact 2-panel figure for report.pdf Section 8 (accel_summary.pdf)
# Panel A: 2D Engine Phase Map (V3c vs V4b, 4 threads)
# Panel B: Real 400-trial 500-dim simulation wall-clock comparison
root <- "D:/2024zhang_zhu2/2024zhang_zhu/ipcHD"
f2d <- read.csv(file.path(root, "results/acceleration/stage7/frontier_2d.csv"))
sim9 <- read.csv(file.path(root, "results/acceleration/stage9/real_sim_timing.csv"))

pdf_dev <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf
pdf_dev(file.path(root, "report/accel_summary.pdf"), width = 10.2, height = 3.65)
par(mfrow = c(1, 2), mar = c(4.1, 4.2, 2.4, 1.0), mgp = c(2.4, 0.7, 0), las = 1)

# Panel A: 2D Engine Phase Map
ps <- sort(unique(f2d$p)); ns <- sort(unique(f2d$n))
zmat <- matrix(NA_real_, nrow = length(ps), ncol = length(ns))
for (i in seq_along(ps)) {
  for (j in seq_along(ns)) {
    sub <- subset(f2d, p == ps[i] & n == ns[j])
    zmat[i, j] <- log2(sub$total_screen_ms_V3c / sub$total_screen_ms_V4b)
  }
}
pal <- colorRampPalette(c("#2B6CB0", "#90CDF4", "#F7FAFC", "#FEB2B2", "#C53030"))(101)
image(seq_along(ns), seq_along(ps), t(zmat), col = pal, zlim = c(-2.8, 2.8),
      xaxt = "n", yaxt = "n",
      xlab = "Total sample size n (per-fold m = n/2)",
      ylab = "Dimension p = q",
      main = "(a) 2D Phase Map: V3c (Blue) vs V4b (Red)")
axis(1, at = seq_along(ns), labels = ns, cex.axis = 0.88)
axis(2, at = seq_along(ps), labels = ps, cex.axis = 0.88)
for (i in seq_along(ps)) {
  for (j in seq_along(ns)) {
    sub <- subset(f2d, p == ps[i] & n == ns[j])
    ratio <- sub$total_screen_ms_V3c / sub$total_screen_ms_V4b
    txt <- if (ratio >= 1) sprintf("V4b\n%.2fx", ratio) else sprintf("V3c\n%.2fx", 1 / ratio)
    tcol <- if (abs(zmat[i, j]) > 1.3) "white" else "black"
    text(j, i, txt, cex = 0.72, font = 2, col = tcol)
  }
}
box()

# Panel B: Real 400-trial 500-dim simulation wall time
datagen_s <- sim9$with_datagen_sec - sim9$test_only_sec
smat <- rbind(datagen = datagen_s, test = sim9$test_only_sec)
colnames(smat) <- c("V0 ipcHD 0.1.1\n(4 threads)", "Adaptive V3c\n(4 threads)", "Adaptive V3c\n(8 threads)")
bp <- barplot(smat, col = c("#A0AEC0", "#DD6B20"), border = NA,
              ylim = c(0, max(sim9$with_datagen_sec) * 1.24), cex.names = 0.84,
              ylab = "Wall-clock time (s, 400 trials)",
              main = "(b) 500-Dim Real Simulation (Model I & III)")
text(bp, sim9$with_datagen_sec,
     labels = sprintf("%.1f s total\n(test %.1f s, %.1fx)",
                      sim9$with_datagen_sec, sim9$test_only_sec, sim9$speedup_test_only),
     pos = 3, cex = 0.76, font = 2)
legend("topright", legend = c("AR(1) data generation (R)", "400x ipc_rcv_test()"),
       fill = c("#A0AEC0", "#DD6B20"), border = NA, bty = "n", cex = 0.82)
dev.off()
cat("Generated report/accel_summary.pdf\n")
