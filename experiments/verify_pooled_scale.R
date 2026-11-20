# Verify the diagnostic backend's saved outcomes through the package kernel.
# Rscript experiments/verify_pooled_scale.R
library(ipcHD)
RNGkind("Mersenne-Twister","Inversion","Rejection")
root <- "results/pooled-scale-audit"
raw <- read.csv(file.path(root,"raw.csv"))
stopifnot(nrow(raw)==600L,!anyDuplicated(raw[c("model","replicate")]))
trials <- subset(raw,replicate %in% c(1L,200L))
n <- 150L
d <- 500L
upper <- chol(0.5^abs(outer(seq_len(d),seq_len(d),"-")))
rows <- lapply(seq_len(nrow(trials)),function(i) {
  trial <- trials[i,]
  set.seed(trial$data_seed)
  x <- matrix(rnorm(n*d),n,d)%*%upper
  y <- matrix(rnorm(n*d),n,d)
  if (trial$model=="III") y[,1:3] <- y[,1:3]+5*x[,1:3]^2
  if (trial$model=="IV") y <- y+3*cos(x)
  set.seed(trial$split_seed)
  labels <- replace(rep(2L,n),sample.int(n,n/2),1L)
  folds <- lapply(1:2,function(fold) {
    train <- which(labels==fold); test <- which(labels!=fold)
    xt <- x[train,,drop=FALSE]; yt <- y[train,,drop=FALSE]
    sx <- median(rowSums(xt^2)); sy <- median(rowSums(yt^2))
    pairs <- ipcHD:::ipc_cpp_screen_cached(xt,yt,rep(sx,d),rep(sy,d),
                                           6L,512*1024^2,4L)$pairs
    fit <- ipc_estimate(x[test,sort(unique(pairs$x)),drop=FALSE],
                         y[test,sort(unique(pairs$y)),drop=FALSE])
    list(ipc2=fit$ipc2,
         matched=any(pairs$x==pairs$y & (trial$model=="IV" | pairs$x %in% 1:3)),
         sx=sx,sy=sy)
  })
  z <- n*(folds[[1L]]$ipc2+folds[[2L]]$ipc2)/4
  p <- pnorm(z,lower.tail=FALSE)
  matched <- sum(vapply(folds,function(z) z$matched,logical(1)))
  error <- abs(p-trial$p_value)
  stopifnot(error<1e-10,matched==trial$matched_folds)
  data.frame(model=trial$model,replicate=trial$replicate,package_p=p,saved_p=trial$p_value,
             absolute_error=error,matched_folds=matched,
             scale_x_fold1=folds[[1L]]$sx,scale_y_fold1=folds[[1L]]$sy)
})
checks <- do.call(rbind,rows)
write.csv(checks,file.path(root,"verification.csv"),row.names=FALSE)
print(checks,row.names=FALSE)
