# Run from the repository root after completing the benchmark and full simulation.
bench <- read.csv("results/benchmark/summary.csv")
sim_dir <- "results/simulation-full"
sim <- read.csv(file.path(sim_dir, "summary.csv"))
raw <- read.csv(file.path(sim_dir, "raw_results.csv"))
diagnosis <- read.csv("results/screening-diagnosis/summary.csv")
stopifnot(nrow(bench) == 25L, nrow(sim) == 40L, all(sim$complete),
          all(sim$n_done == 200L), nrow(raw) == 8000L, nrow(diagnosis) == 1L)

macro <- function(name, value) paste0("\\newcommand{\\",name,"}{",value,"}")
rows <- function(name, lines) c(paste0("\\newcommand{\\",name,"}{%"), lines, "}")
row_end <- " \\\\"
cases <- unique(bench[c("n","p","q")])
bench_rows <- vapply(seq_len(nrow(cases)), function(i) {
  setting <- cases[i, ]
  b <- subset(bench, n==setting$n & p==setting$p & q==setting$q)
  times <- b$median_ms[match(c("reference","cached-1","cached-2","cached-4","blocked-4"),b$name)]
  paste0(paste(c(setting$n,setting$p,setting$q,sprintf("%.2f",times)),collapse=" & "),row_end)
}, character(1))
null <- subset(sim, model=="I")
null_rows <- vapply(sort(unique(null$d)), function(dim) {
  a <- subset(null, d==dim)
  a <- a[match(c("IPC","IPC-RCV"),a$method), ]
  cells <- sprintf("%.1f\\%% [%.1f, %.1f]",100*a$rate,100*a$ci95_low,100*a$ci95_high)
  paste0(paste(c(dim,cells),collapse=" & "),row_end)
}, character(1))
cell <- function(method, model, d) {
  value <- sim$rate[sim$method==method & sim$model==model & sim$d==d]
  sprintf("%.1f\\%%",100*value)
}
b <- subset(bench,n==150 & p==100 & q==100)
ref <- subset(b,name=="reference")
one <- subset(b,name=="cached-1")
four <- subset(b,name=="cached-4")
blocked <- subset(b,name=="blocked-4")

# Wall time for the original run, with the last recorded completion.
run_log <- readLines(file.path(sim_dir,"run_log.txt"), warn=FALSE)
stamp <- function(lines) as.POSIXct(substr(lines, 1, 19), tz="Asia/Shanghai")
start <- head(grep(" \\| START mode=",run_log,value=TRUE),1)
finish <- tail(grep(" \\| COMPLETE\\.",run_log,value=TRUE),1)
stopifnot(length(start)==1L, length(finish)==1L)
minutes <- as.numeric(difftime(stamp(finish),stamp(start),units="mins"))

writeLines(c("% Generated with experiments/render_tables.R.", rows("BenchmarkRows",bench_rows),
  rows("NullRows",null_rows),
  macro("RefTime",sprintf("%.1f",ref$median_ms)),
  macro("CacheTime",sprintf("%.1f",one$median_ms)),
  macro("ParallelTime",sprintf("%.1f",four$median_ms)),
  macro("BlockedTime",sprintf("%.1f",blocked$median_ms)),
  macro("CacheSpeedup",sprintf("%.1f",one$speedup)),
  macro("ParallelSpeedup",sprintf("%.2f",one$median_ms/four$median_ms)),
  macro("TotalSpeedup",sprintf("%.1f",four$speedup)),
  macro("FullCache",sprintf("%.2f",four$extra_mb)),
  macro("SmallCache",sprintf("%.2f",blocked$extra_mb)),
  macro("MaxScoreError",sprintf("%.1e",max(bench$max_score_diff))),
  macro("FullMinutes",sprintf("%.1f",minutes)),
  macro("LinearIPC",cell("IPC","II",500)), macro("LinearRCV",cell("IPC-RCV","II",500)),
  macro("NonlinearIPC",cell("IPC","III",500)), macro("NonlinearRCV",cell("IPC-RCV","III",500)),
  macro("DenseIPC",cell("IPC","IV",500)), macro("DenseRCV",cell("IPC-RCV","IV",500)),
  macro("DiagnosisFolds",diagnosis$folds), macro("SignalFolds",diagnosis$folds_with_matched),
  macro("MedianSignalScore",sprintf("%.3f",diagnosis$median_best_matched_score)),
  macro("MedianCutoff",sprintf("%.3f",diagnosis$median_top_s_cutoff)),
  macro("OracleRejection",sprintf("%.0f\\%%",100*diagnosis$oracle_reject_rate))
), "report/tables.tex", useBytes=TRUE)

# Use a shared legend and expand the scale for empirical size in the first panel.
plot_results <- function() {
  pdf_device <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf
  pdf_device("report/power.pdf", width=8.5, height=6.4)
  on.exit(dev.off(), add=TRUE)
  layout(matrix(c(1,2,3,4,5,5), ncol=2, byrow=TRUE), heights=c(1,1,0.16))
  par(mar=c(3.5,4,2,0.8), mgp=c(2.3,0.7,0), las=1)
  palette <- c(IPC="#2457A7", "IPC-RCV"="#B4491A")
  labels <- c("I: Independence", "II: Sparse linear", "III: Sparse nonlinear",
              "IV: Dense nonlinear")
  dimensions <- sort(unique(sim$d))
  for (i in seq_along(labels)) {
    model_id <- c("I","II","III","IV")[i]
    plot(range(dimensions)+c(-12,12), if (i==1L) c(0,0.13) else c(0,1),
         type="n", xlab="Dimension d", ylab=if (i==1L) "Empirical size" else "Power",
         main=labels[i], xaxt="n")
    axis(1, at=dimensions[c(1,3,4,5)])
    if (i==1L) abline(h=0.05, lty=3, col="gray45")
    for (j in seq_along(palette)) {
      series <- subset(sim, model==model_id & method==names(palette)[j])
      x <- series$d+c(-3,3)[j]
      segments(x,series$ci95_low,x,series$ci95_high,col=adjustcolor(palette[j],0.52))
      lines(x,series$rate,type="b",pch=c(16,17)[j],col=palette[j],lwd=1.35,cex=0.85)
    }
  }
  par(mar=rep(0,4))
  plot.new()
  legend("center",legend=c(names(palette),"Nominal size"),col=c(palette,"gray45"),
         lty=c(1,1,3),pch=c(16,17,NA),horiz=TRUE,bty="n")
}
plot_results()
