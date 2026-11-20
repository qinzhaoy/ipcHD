# From the project root: Rscript experiments/audit_screening.R [output-directory]
# The oracle uses base R and raw, uncentered kernel sums from the paper.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) <= 1L)
out <- if (length(args)) args[1L] else file.path("results", "screening-audit")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
stopifnot(requireNamespace("ipcHD", quietly = TRUE))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
tolerance <- 1e-10

# Given symmetric zero-diagonal kernels, S is the two-index sum, R the
# row-sum inner product, and G the product of the total sums. The distinct
# three- and four-index sums are R-S and G-4R+2S, by inclusion-exclusion.
covariance_from_sums <- function(S, R, G, m) {
  S / (m * (m-1)) -
    2 * (R-S) / (m * (m-1) * (m-2)) +
    (G-4*R+2*S) / (m * (m-1) * (m-2) * (m-3))
}

angular <- function(z, squared_scale) {
  dot <- tcrossprod(z)
  norm <- sqrt(squared_scale + diag(dot))
  ratio <- (squared_scale + dot) / outer(norm, norm)
  angle <- acos(pmin(pmax(ratio, -1), 1))
  diag(angle) <- 0
  angle
}

literal_covariance <- function(a, b) {
  m <- nrow(a)
  stopifnot(m <= 8L)
  rows <- seq_len(m)
  pairs <- expand.grid(i=rows, j=rows)
  pairs <- subset(pairs, i != j)
  triples <- merge(pairs, data.frame(k=rows), by=NULL)
  triples <- subset(triples, k != i & k != j)
  quadruples <- merge(triples, data.frame(l=rows), by=NULL)
  quadruples <- subset(quadruples, l != i & l != j & l != k)
  mean(a[cbind(pairs$i,pairs$j)] * b[cbind(pairs$i,pairs$j)]) -
    2 * mean(a[cbind(triples$i,triples$j)] * b[cbind(triples$i,triples$k)]) +
    mean(a[cbind(quadruples$i,quadruples$j)] * b[cbind(quadruples$k,quadruples$l)])
}

marginal_kernels <- function(z) {
  m <- nrow(z)
  scale <- apply(z^2, 2L, median)
  # A 1D observation gives the direction (sqrt(scale), z).
  # Its angle to another direction is the absolute difference of the arctangents.
  direction <- atan(sweep(z, 2L, sqrt(scale), "/"))
  lower <- lower.tri(matrix(FALSE, m, m))
  pair_sums <- matrix(0, sum(lower), ncol(z))
  row_sums <- matrix(0, m, ncol(z))
  for (j in seq_len(ncol(z))) {
    raw_kernel <- abs(outer(direction[,j], direction[,j], "-"))
    pair_sums[,j] <- raw_kernel[lower]
    row_sums[,j] <- rowSums(raw_kernel)
  }
  self <- covariance_from_sums(2 * colSums(pair_sums^2), colSums(row_sums^2),
                               colSums(row_sums)^2, m)
  list(scale=scale, pair_sums=pair_sums, row_sums=row_sums, self=self)
}

all_pair_scores <- function(x, y) {
  a <- marginal_kernels(x)
  b <- marginal_kernels(y)
  stopifnot(all(a$self > 0), all(b$self > 0))
  covariance <- covariance_from_sums(
    2 * crossprod(a$pair_sums, b$pair_sums), crossprod(a$row_sums, b$row_sums),
    outer(colSums(a$row_sums), colSums(b$row_sums)), nrow(x))
  list(scores=covariance / sqrt(outer(a$self,b$self)), scale_x=a$scale, scale_y=b$scale)
}

score_between <- function(x, y) {
  scales <- c(x=median(rowSums(x^2)), y=median(rowSums(y^2)))
  a <- angular(x, scales[["x"]])
  b <- angular(y, scales[["y"]])
  calc <- function(u, v) covariance_from_sums(sum(u*v), sum(rowSums(u)*rowSums(v)),
                                               sum(u)*sum(v), nrow(u))
  covariance <- calc(a,b)
  list(ipc2=covariance / sqrt(calc(a,a)*calc(b,b)), covariance=covariance, scales=scales)
}

# Anchor the all-pairs calculation independently to literal enumeration.
set.seed(142L)
micro_x <- matrix(rnorm(7L*3L), 7L)
micro_y <- matrix(rnorm(7L*4L), 7L)
micro <- all_pair_scores(micro_x, micro_y)
micro_error <- 0
for (i in seq_len(ncol(micro_x))) {
  for (j in seq_len(ncol(micro_y))) {
    a <- angular(micro_x[,i,drop=FALSE], micro$scale_x[i])
    b <- angular(micro_y[,j,drop=FALSE], micro$scale_y[j])
    literal <- literal_covariance(a,b) /
      sqrt(literal_covariance(a,a)*literal_covariance(b,b))
    micro_error <- max(micro_error, abs(literal - micro$scores[i,j]))
  }
}
stopifnot(micro_error <= tolerance)

raw <- read.csv("results/simulation-full/raw_results.csv")
trials <- subset(raw, method=="IPC-RCV" &
                   ((d==500L & replicate %in% 1:3) |
                      (d %in% c(20L, 200L) & model %in% c("III","IV") & replicate==1L)))
stopifnot(nrow(trials)==16L)
n <- 150L
s <- 6L

audit_trial <- function(trial) {
  d <- trial$d
  set.seed(trial$data_seed)
  chol_covariance <- chol(0.5^abs(outer(seq_len(d), seq_len(d), "-")))
  x <- matrix(rnorm(n*d), n, d) %*% chol_covariance
  y <- matrix(rnorm(n*d), n, d)
  if (trial$model=="II") y[,1:3] <- y[,1:3] + x[,1:3]
  if (trial$model=="III") y[,1:3] <- y[,1:3] + 5*x[,1:3]^2
  if (trial$model=="IV") y <- y + 3*cos(x)
  set.seed(trial$split_seed)
  split <- replace(rep(2L,n), sample.int(n,n/2L), 1L)
  actual <- ipcHD::ipc_rcv_test(x,y,s=s,seed=trial$split_seed,threads=4L,
                               screening_scale="marginal")
  stopifnot(identical(split, actual$details$split))
  # The package's reference engine retains the teammate's original serial
  # pair loop. Its cost limits this check to the first high-dimensional
  # replicate of each model with a large power discrepancy.
  serial <- if (d==500L && trial$model %in% c("III","IV") && trial$replicate==1L) {
    ipcHD::ipc_rcv_test(x,y,s=s,split=split,screening="reference",screening_scale="marginal")
  }
  keys <- trial[c("model","d","replicate","data_seed","split_seed")]
  by_fold <- lapply(1:2, function(fold) {
    train <- which(split==fold)
    test <- which(split!=fold)
    x_train <- x[train,,drop=FALSE]
    y_train <- y[train,,drop=FALSE]
    expected <- all_pair_scores(x_train,y_train)
    pairs <- expand.grid(x=seq_len(d), y=seq_len(d))
    pairs$score <- as.vector(expected$scores)
    pairs <- pairs[order(-pairs$score,pairs$x,pairs$y), ]
    top <- head(pairs,s)
    ix <- sort(unique(top$x))
    iy <- sort(unique(top$y))
    expected_test <- score_between(x[test,ix,drop=FALSE],y[test,iy,drop=FALSE])

    got <- actual$details[[paste0("fold",fold)]]
    selected <- got$selected$pairs
    stopifnot(identical(train,got$train), identical(test,got$test),
              identical(top$x,selected$x), identical(top$y,selected$y),
              identical(ix,got$selected$x), identical(iy,got$selected$y))
    # Ask the compiled scorer for every candidate to check the full score
    # matrix. The oracle itself never calls any package helper.
    complete <- ipcHD:::ipc_cpp_screen_cached(
      x_train,y_train,got$selected$sigma2_x,got$selected$sigma2_y,
      as.integer(d*d),512*1024^2,4L)$pairs
    indices <- cbind(complete$x,complete$y)
    stopifnot(nrow(complete)==d*d, !anyDuplicated(indices, MARGIN=1L))
    all_error <- max(abs(expected$scores[indices] - complete$ipc2))
    selected_error <- max(abs(top$score - selected$ipc2))
    screen_scale_error <- max(abs(expected$scale_x-got$selected$sigma2_x),
                              abs(expected$scale_y-got$selected$sigma2_y))
    holdout_scale_error <- max(abs(expected_test$scales -
      c(got$estimate$details$sigma2_x, got$estimate$details$sigma2_y)))
    covariance_error <- abs(expected_test$covariance - got$estimate$ipcov2)
    heldout_error <- abs(expected_test$ipc2 - got$estimate$ipc2)
    stopifnot(max(all_error,selected_error,screen_scale_error,holdout_scale_error,
                  covariance_error,heldout_error) <= tolerance)
    serial_score_error <- NA_real_
    if (!is.null(serial)) {
      serial_fold <- serial$details[[paste0("fold",fold)]]
      serial_pairs <- serial_fold$selected$pairs
      stopifnot(identical(top$x,serial_pairs$x), identical(top$y,serial_pairs$y),
                abs(expected_test$ipc2-serial_fold$estimate$ipc2) <= tolerance)
      serial_score_error <- max(abs(top$score-serial_pairs$ipc2))
      stopifnot(serial_score_error <= tolerance)
    }
    matched <- which(pairs$x==pairs$y & pairs$x %in% 1:3)
    list(fold=data.frame(keys, fold, candidates=d*d, all_error, selected_error,
                         screen_scale_error, holdout_scale_error, covariance_error,
                         heldout_error, serial_score_error, expected_heldout=expected_test$ipc2,
                         actual_heldout=got$estimate$ipc2, cutoff=tail(top$score,1L),
                         best_signal_rank=if (trial$model=="III") min(matched) else NA,
                         best_signal_score=if (trial$model=="III") max(pairs$score[matched]) else NA),
         pairs=data.frame(keys, fold, rank=seq_len(s), top,
                          package_score=selected$ipc2, row.names=NULL))
  })
  folds <- do.call(rbind,lapply(by_fold, `[[`, "fold"))
  statistic <- n * sum(folds$expected_heldout) / 4
  p <- pnorm(statistic, lower.tail=FALSE)
  stat_error <- abs(statistic - unname(actual$statistic))
  p_error <- abs(p - actual$p.value)
  stopifnot(max(stat_error,p_error,abs(statistic-trial$statistic),abs(p-trial$p_value)) <= tolerance,
            (p < 0.05) == trial$reject)
  if (!is.null(serial)) {
    stopifnot(max(abs(statistic-unname(serial$statistic)),abs(p-serial$p.value)) <= tolerance)
  }
  list(folds=folds, pairs=do.call(rbind,lapply(by_fold, `[[`, "pairs")),
       test=data.frame(keys, oracle_statistic=statistic, package_statistic=unname(actual$statistic),
                       saved_statistic=trial$statistic, oracle_p=p, package_p=actual$p.value,
                       saved_p=trial$p_value,
                       serial_p=if (is.null(serial)) NA_real_ else serial$p.value,
                       stat_error, p_error, reject=p<0.05))
}

audits <- lapply(seq_len(nrow(trials)), function(i) {
  trial <- trials[i, ]
  cat("Audit", trial$model, "d =", trial$d, "replicate", trial$replicate, "\n")
  flush.console()
  audit_trial(trial)
})
combine <- function(column) do.call(rbind,lapply(audits,`[[`,column))
folds <- combine("folds")
pairs <- combine("pairs")
tests <- combine("test")
summary <- data.frame(tests=nrow(tests), folds=nrow(folds), candidates=sum(folds$candidates),
                      original_serial_tests=sum(!is.na(tests$serial_p)),
                      max_serial_score_error=max(folds$serial_score_error,na.rm=TRUE),
                      tolerance, micro_error, max_all_error=max(folds$all_error),
                      max_selected_error=max(folds$selected_error),
                      max_screen_scale_error=max(folds$screen_scale_error),
                      max_holdout_scale_error=max(folds$holdout_scale_error),
                      max_heldout_error=max(folds$heldout_error),
                      max_stat_error=max(tests$stat_error), max_p_error=max(tests$p_error))
write.csv(folds,file.path(out,"folds.csv"),row.names=FALSE)
write.csv(pairs,file.path(out,"pairs.csv"),row.names=FALSE)
write.csv(tests,file.path(out,"tests.csv"),row.names=FALSE)
write.csv(summary,file.path(out,"summary.csv"),row.names=FALSE)
print(summary, row.names=FALSE)
