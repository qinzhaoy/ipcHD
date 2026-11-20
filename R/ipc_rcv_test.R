# IPC test with refitted cross-validation and pair screening
#
# Parameters x, y, sigma2_x, sigma2_y, max_memory_mb: see ipc_estimate.R.
# param: s Number of retained coordinate pairs, not the number of columns.
#   NULL uses min(ceiling(log(n)),p*q), with natural logarithm and total n.
# param: seed Optional nonnegative integer seed for the split; local seeding
#   restores the caller's RNG state. NULL advances the ordinary R RNG.
# param: split Optional length-n vector of labels 1 and 2 with equal counts;
#   cannot be supplied together with seed.
# return: An htest object. estimate is the average held-out squared IPC,
#   statistic is n*estimate/2; details contains split, selected pairs and
#   separate estimates and scales for both folds. This average is not a
#   full-sample IPC estimate. raw_estimate contains two fold covariances.
# details: Implements Algorithm 1 with even n>=8. Screen on one half, evaluate
#   on the other, and reverse roles. Under Theorem 6 conditions, n*T/2 tends
#   to standard normal. Conditions include restrictions on selection
#   probabilities, coordinate dependence and moments, not only dimension.
#   Constant marginal columns are ineligible; fewer than s valid pairs errors.
#   Score ties use ascending x then y indices. Selected columns are deduplicated.
#   Default scales are computed independently on each current dataset:
#   jointly on all screening columns, jointly on selected held-out columns.
#   screening_scale="marginal" reproduces the former per-column screening scales.
#   Explicit scales apply to both marginal screening and joint evaluation.
#   Pure interaction dependence with independent margins may evade screening.
#   Small selected dimensions do not guarantee accurate normal calibration.
# references: Zhang and Zhu (2024), doi:10.1093/biomet/asad070,
#   Algorithm 1 and Theorem 6.
# examples: # set.seed(9)
# x <- matrix(rnorm(600),60,10)
# y <- x^2 + matrix(rnorm(600),60,10)
# ipc_rcv_test(x,y,s=4,seed=42)
ipc_rcv_test <- function(x, y, s = NULL, seed = NULL, split = NULL,
                         sigma2_x = NULL, sigma2_y = NULL, max_memory_mb = 512,
                         threads = 1L, screening = c("cached", "reference"),
                         screening_scale = c("joint", "marginal")) {
  data.name <- paste(paste(deparse(substitute(x)), collapse=" "), "and",
                     paste(deparse(substitute(y)), collapse=" "))
  data <- .ipc_data(x,y,max_memory_mb); x <- data$x; y <- data$y
  n <- nrow(x)
  if (n<8L || n%%2L!=0L)
    stop("IPC-RCV requires even n >= 8 (at least four observations per half).",call.=FALSE)
  maximum <- as.double(ncol(x))*ncol(y)
  if (is.null(s)) s <- min(ceiling(log(n)),maximum)
  s <- .ipc_count(s,maximum)
  screening <- match.arg(screening)
  screening_scale <- match.arg(screening_scale)
  .ipc_positive(threads, "threads")
  if (threads != floor(threads) || threads > .Machine$integer.max)
    stop("threads must be a positive integer.", call. = FALSE)
  threads <- as.integer(threads)
  # Reserve memory for the dense workspace and the selected-pair output.
  budget_bytes <- (max_memory_mb - data$memory_mb) * 1024^2 - 80 * s
  if (budget_bytes < 0)
    stop("Estimated screening output exceeds max_memory_mb.", call. = FALSE)
  if (!is.null(sigma2_x)) .ipc_positive(sigma2_x,"sigma2_x")
  if (!is.null(sigma2_y)) .ipc_positive(sigma2_y,"sigma2_y")
  labels <- .ipc_split(n,seed,split)
  one_fold <- function(train_label) {
    train <- which(labels==train_label); test <- which(labels!=train_label)
    selected <- .ipc_screen(x[train,,drop=FALSE],y[train,,drop=FALSE],s,
                            sigma2_x, sigma2_y, screening, threads, budget_bytes,
                            screening_scale)
    result <- .ipc_compute(x[test,selected$x,drop=FALSE],
                           y[test,selected$y,drop=FALSE],sigma2_x,sigma2_y)
    list(train=train,test=test,selected=selected,estimate=result)
  }
  first <- one_fold(1L); second <- one_fold(2L)
  t <- (first$estimate$ipc2+second$estimate$ipc2)/2
  z <- n*t/2
  structure(list(statistic=c(Z=z),p.value=stats::pnorm(z,lower.tail=FALSE),
    estimate=c(mean_heldout_ipc2=t),
    raw_estimate=c(fold1=first$estimate$ipcov2,fold2=second$estimate$ipcov2),
    null.value=c(mean_heldout_ipc2=0),alternative="greater",
    method="IPC-RCV independence test (high-dimensional normal approximation)",
    data.name=data.name,parameter=c(n=n,s=s),
    details=list(n=n,p=ncol(x),q=ncol(y),s=s,seed=seed,split=labels,
      screening_scale=screening_scale,
      calibration="asymptotic",fold1=first,fold2=second)),class="htest")
}
