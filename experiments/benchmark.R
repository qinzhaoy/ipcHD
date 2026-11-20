# Rscript experiments/benchmark.R [output-directory]
library(ipcHD)
args <- commandArgs(trailingOnly=TRUE)
if (length(args) > 1L) stop("Expected at most one output directory.")
out <- if (length(args)) args[[1L]] else file.path("results", "benchmark-joint")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
if (file.exists(file.path(out, "raw.csv"))) stop("Choose a fresh output directory.")

set.seed(20261120)
repetitions <- 10L
cases <- data.frame(n=c(80L,150L,150L,240L,150L),
                    p=c(20L,50L,100L,50L,60L),
                    q=c(20L,50L,100L,50L,100L))
variants <- data.frame(name=c("reference","cached-1","cached-2","cached-4","blocked-4"),
                       engine=c("reference", rep("cached", 4L)),
                       threads=c(1L,1L,2L,4L,4L))
write.csv(cases, file.path(out, "cases.csv"), row.names=FALSE)
write.csv(variants, file.path(out, "variants.csv"), row.names=FALSE)
capture.output(sessionInfo(), Sys.info()[c("sysname","release","version","machine")],
  Sys.getenv(c("OMP_THREAD_LIMIT","OMP_DYNAMIC","OMP_NUM_THREADS",
               "OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS")),
  file=file.path(out, "session.txt"))

one_case <- function(parameters) {
  n <- parameters$n
  p <- parameters$p
  q <- parameters$q
  x <- matrix(rnorm(n*p), n)
  y <- matrix(rnorm(n*q), n)
  y[, 1L] <- y[, 1L] + x[, 1L]^2
  split <- sample(rep(1:2, each=n/2))
  s <- 6L
  baseline_mb <- (96*n^2 + 24*n*(p+q+2)) / 1024^2
  budgets <- c(rep(512, 4L), baseline_mb + 12*choose(n/2,2)*8/1024^2)
  run <- function(k) ipc_rcv_test(x, y, s=s, split=split,
      max_memory_mb=budgets[k], screening=variants$engine[k], threads=variants$threads[k],
      screening_scale="joint")
  fits <- lapply(seq_len(nrow(variants)), run)
  diagnostics <- do.call(rbind, lapply(seq_along(fits), function(k) {
    expected <- fits[[1L]]
    actual <- fits[[k]]
    score_diff <- max(vapply(c("fold1", "fold2"), function(fold) {
      a <- actual$details[[fold]]$selected$pairs
      b <- expected$details[[fold]]$selected$pairs
      if (!identical(a[c("x","y")], b[c("x","y")])) stop("Selected pair mismatch.")
      max(abs(a$ipc2-b$ipc2))
    }, numeric(1)))
    stat_diff <- abs(unname(actual$statistic-expected$statistic))
    p_diff <- abs(actual$p.value-expected$p.value)
    if (max(score_diff, stat_diff, p_diff) > 1e-10) stop("Tolerance exceeded.")
    fold1 <- actual$details$fold1$selected$screening
    fold2 <- actual$details$fold2$selected$screening
    if (fold1$engine != variants$engine[k] || fold2$engine != variants$engine[k])
      stop("Unexpected screening fallback.")
    data.frame(n=n,p=p,q=q,name=variants$name[k],requested=variants$threads[k],
               used=min(fold1$threads_used,fold2$threads_used),budget_mb=budgets[k],
               extra_mb=max(fold1$extra_memory_mb,fold2$extra_memory_mb),
               score_diff=score_diff,stat_diff=stat_diff,p_diff=p_diff)
  }))
  measure <- function(k, calls) {
    unname(system.time(for (i in seq_len(calls)) run(k), gcFirst=FALSE)[["elapsed"]])
  }
  # Calibrate batch sizes after warm-up. Average over the batch to limit timer quantization.
  batch <- vapply(seq_len(nrow(variants)), function(k) {
    elapsed <- measure(k, 1L)
    min(128, max(1, ceiling(0.12 / max(elapsed, 0.001))))
  }, numeric(1))
  rows <- vector("list", repetitions)
  for (rep in seq_len(repetitions)) {
    rows[[rep]] <- do.call(rbind, lapply(sample.int(nrow(variants)), function(k) {
      gc()
      elapsed <- measure(k, batch[k])
      data.frame(diagnostics[k, ], repetition=rep, calls=batch[k],
                 batch_seconds=elapsed, elapsed_ms=1000*elapsed/batch[k])
    }))
  }
  do.call(rbind, rows)
}

raw_path <- file.path(out, "raw.csv")
for (i in seq_len(nrow(cases))) {
  print(cases[i, ])
  rows <- one_case(cases[i, ])
  write.table(rows, raw_path, sep=",", row.names=FALSE, append=i>1L,
              col.names=i==1L)
}
raw <- read.csv(raw_path)
groups <- split(raw, list(raw$n,raw$p,raw$q,raw$name), drop=TRUE)
summary <- do.call(rbind, lapply(groups, function(group) {
  data.frame(group[1L, c("n","p","q","name","requested","used","budget_mb","extra_mb")],
    median_ms=median(group$elapsed_ms), q1_ms=unname(quantile(group$elapsed_ms,0.25)),
    q3_ms=unname(quantile(group$elapsed_ms,0.75)), max_score_diff=max(group$score_diff),
    max_stat_diff=max(group$stat_diff), max_p_diff=max(group$p_diff))
}))
summary <- merge(summary, subset(summary,name=="reference",c(n,p,q,median_ms)),
                 by=c("n","p","q"), suffixes=c("", "_reference"))
summary$speedup <- summary$median_ms_reference / summary$median_ms
summary <- summary[order(summary$n,summary$p,summary$q,match(summary$name,variants$name)), ]
write.csv(summary, file.path(out, "summary.csv"), row.names=FALSE)
print(summary[c("n","p","q","name","used","extra_mb","median_ms","speedup")],
      row.names=FALSE, digits=4)
