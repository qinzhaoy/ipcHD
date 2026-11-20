# Diagnosis for Model III at d=500, using seeds from the full simulation.
# Rscript experiments/diagnose_screening.R [output-directory]
library(ipcHD)
args <- commandArgs(trailingOnly=TRUE)
if (length(args) > 1L) stop("Expected at most one output directory.")
out <- if (length(args)) args[[1L]] else file.path("results", "screening-diagnosis")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
raw <- read.csv("results/simulation-full/raw_results.csv")
target <- subset(raw, model=="III" & d==500 & method=="IPC-RCV")
stopifnot(nrow(target)==200L, identical(target$replicate,1:200))
target <- head(target, 40L)
n <- 150L
d <- 500L
signal <- 1:3
upper <- chol(0.5^abs(outer(seq_len(d),seq_len(d),"-")))

diagnose <- function(i) {
  trial <- target[i, ]
  set.seed(trial$data_seed)
  x <- matrix(rnorm(n*d),n,d) %*% upper
  y <- matrix(rnorm(n*d),n,d)
  y[,signal] <- 5*x[,signal]^2+y[,signal]
  fit <- ipc_rcv_test(x,y,s=6,seed=trial$split_seed,threads=4,screening_scale="marginal")
  stopifnot(abs(unname(fit$statistic)-trial$statistic) < 1e-10)
  if (i==1L) {
    reference <- ipc_rcv_test(x,y,s=6,split=fit$details$split,screening="reference",
                               screening_scale="marginal")
    for (fold in c("fold1","fold2")) {
      a <- fit$details[[fold]]$selected$pairs
      b <- reference$details[[fold]]$selected$pairs
      stopifnot(identical(a[c("x","y")],b[c("x","y")]),max(abs(a$ipc2-b$ipc2))<1e-10)
    }
    stopifnot(identical(fit$p.value,reference$p.value))
  }
  folds <- lapply(fit$details[c("fold1","fold2")], function(fold) {
    pairs <- fold$selected$pairs
    train <- fold$train
    test <- fold$test
    matched_scores <- vapply(signal, function(j) {
      ipc_estimate(x[train,j],y[train,j])$ipc2
    }, numeric(1))
    list(selected_matched=sum(pairs$x==pairs$y & pairs$x %in% signal),
         selected_both=length(intersect(intersect(pairs$x,pairs$y),signal)),
         best_matched_score=max(matched_scores), cutoff=min(pairs$ipc2),
         oracle=ipc_estimate(x[test,signal],y[test,signal])$ipc2)
  })
  oracle_stat <- n*(folds[[1L]]$oracle+folds[[2L]]$oracle)/4
  data.frame(replicate=trial$replicate,data_seed=trial$data_seed,split_seed=trial$split_seed,
             fold=1:2,
             selected_matched=vapply(folds, function(z) z$selected_matched, integer(1)),
             selected_both=vapply(folds, function(z) z$selected_both, integer(1)),
             best_matched_score=vapply(folds, function(z) z$best_matched_score, numeric(1)),
             cutoff=vapply(folds, function(z) z$cutoff, numeric(1)),
             p_value=fit$p.value, oracle_p=pnorm(oracle_stat,lower.tail=FALSE))
}
diagnostics <- do.call(rbind,lapply(seq_len(nrow(target)),diagnose))
trials <- subset(diagnostics,fold==1L)
summary <- data.frame(
  trials=nrow(trials), folds=nrow(diagnostics),
  folds_with_matched=sum(diagnostics$selected_matched>0L),
  folds_with_joint_columns=sum(diagnostics$selected_both>0L),
  median_best_matched_score=median(diagnostics$best_matched_score),
  median_top_s_cutoff=median(diagnostics$cutoff),
  full_reference_checks=1L,
  reject_rate=mean(trials$p_value<0.05),
  oracle_reject_rate=mean(trials$oracle_p<0.05))
write.csv(diagnostics,file.path(out,"raw.csv"),row.names=FALSE)
write.csv(summary,file.path(out,"summary.csv"),row.names=FALSE)
print(summary, row.names=FALSE)
