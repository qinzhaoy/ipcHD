# Run from the repository root, using archived or freshly generated results.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 2L) stop("Usage: Rscript experiments/render_tables.R [benchmark-dir] [simulation-dir]")
bench_dir <- if (length(args) >= 1L) args[[1L]] else "results/benchmark-joint"
sim_dir <- if (length(args) >= 2L) args[[2L]] else "results/simulation-full-joint"
bench <- read.csv(file.path(bench_dir, "summary.csv"))
sim <- read.csv(file.path(sim_dir, "summary.csv"))
raw <- read.csv(file.path(sim_dir, "raw_results.csv"))
old <- read.csv("results/simulation-full/summary.csv")
stopifnot(nrow(bench) == 25L, nrow(sim) == 40L, all(sim$complete),
          all(sim$n_done == 200L), nrow(raw) == 8000L)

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
  cells <- sprintf("%d/%d (%.1f\\%%) [%.1f, %.1f]",
                   a$rejections,a$n_done,100*a$rate,100*a$ci95_low,100*a$ci95_high)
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

detail_labels <- c("reference"="\\BenchSerial", "cached-1"="\\BenchCacheOne",
                   "cached-2"="\\BenchCacheTwo", "cached-4"="\\BenchCacheFour",
                   "blocked-4"="\\BenchBlockedFour")
detail <- b[match(names(detail_labels), b$name), ]
detail_rows <- paste0(sprintf("%s & %d & %.2f [%.2f, %.2f] & %.2f",
                              unname(detail_labels), detail$used, detail$median_ms,
                              detail$q1_ms, detail$q3_ms, detail$extra_mb), row_end)


# Wall time for the original run, with the last recorded completion.
run_log <- readLines(file.path(sim_dir,"run_log.txt"), warn=FALSE)
stamp <- function(lines) as.POSIXct(substr(lines, 1, 19), tz="Asia/Shanghai")
start <- head(grep(" \\| START mode=",run_log,value=TRUE),1)
finish <- tail(grep(" \\| COMPLETE\\.",run_log,value=TRUE),1)
stopifnot(length(start)==1L, length(finish)==1L)
minutes <- as.numeric(difftime(stamp(finish),stamp(start),units="mins"))

writeLines(c("% Generated with experiments/render_tables.R.", rows("BenchmarkRows",bench_rows),
  rows("BenchmarkDetailRows",detail_rows), rows("NullRows",null_rows),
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
  macro("NullAtHundred",cell("IPC-RCV","I",100)),
  macro("LinearIPC",cell("IPC","II",500)), macro("LinearRCV",cell("IPC-RCV","II",500)),
  macro("NonlinearIPC",cell("IPC","III",500)), macro("NonlinearRCV",cell("IPC-RCV","III",500)),
  macro("DenseIPC",cell("IPC","IV",500)), macro("DenseRCV",cell("IPC-RCV","IV",500)),
  macro("OldNonlinearRCV",sprintf("%.1f\\%%",subset(old,method=="IPC-RCV"&model=="III"&d==500)$rate*100)),
  macro("OldDenseRCV",sprintf("%.1f\\%%",subset(old,method=="IPC-RCV"&model=="IV"&d==500)$rate*100))
), "report/tables.tex", useBytes=TRUE)

# Draw the full report figure and its two presentation panels from the same data.
plot_results <- function(path, models, width, height) {
  pdf_device <- if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf
  pdf_device(path, width=width, height=height)
  on.exit(dev.off(), add=TRUE)
  plots <- matrix(seq_along(models), ncol=2, byrow=TRUE)
  layout(rbind(plots, rep(length(models)+1L, 2L)),
         heights=c(rep(1, nrow(plots)), 0.17))
  par(mar=c(3.5,4,2,0.8), mgp=c(2.3,0.7,0), las=1)
  palette <- c(IPC="#2457A7", "IPC-RCV"="#B4491A")
  labels <- c(I="I: Independence", II="II: Sparse linear",
              III="III: Sparse nonlinear", IV="IV: Dense nonlinear")
  dimensions <- sort(unique(sim$d))
  for (model_id in models) {
    plot(range(dimensions)+c(-12,12),
         if (model_id=="I") c(0,max(0.13,max(null$ci95_high)*1.04)) else c(0,1),
         type="n", xlab="Dimension d", ylab=if (model_id=="I") "Empirical size" else "Power",
         main=labels[[model_id]], xaxt="n")
    axis(1, at=dimensions[c(1,3,4,5)])
    if (model_id=="I") abline(h=0.05, lty=3, col="gray45")
    for (j in seq_along(palette)) {
      series <- subset(sim, model==model_id & method==names(palette)[j])
      x <- series$d+c(-3,3)[j]
      segments(x,series$ci95_low,x,series$ci95_high,col=adjustcolor(palette[j],0.52))
      lines(x,series$rate,type="b",pch=c(16,17)[j],col=palette[j],lwd=1.35,cex=0.85)
    }
  }
  par(mar=rep(0,4))
  plot.new()
  if ("I" %in% models) {
    legend("center", legend=c(names(palette),"Nominal size"), col=c(palette,"gray45"),
           lty=c(1,1,3), pch=c(16,17,NA), horiz=TRUE, bty="n")
  } else {
    legend("center", legend=names(palette), col=palette, lty=1, pch=c(16,17),
           horiz=TRUE, bty="n")
  }
}

plot_results("report/power.pdf", c("I","II","III","IV"), 8.5, 6.4)
plot_results("report/slides-assets/nonlinear-power-top.pdf", c("I","II"), 8.5, 3.45)
plot_results("report/slides-assets/nonlinear-power-bottom.pdf", c("III","IV"), 8.5, 3.45)
