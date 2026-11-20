# Numerical checks for the installed package.
library(ipcHD)
source("reference.R")
internal <- environment(ipc_estimate)
kernel <- get("ipc_cpp_kernel",envir=internal)
screen <- get(".ipc_screen",envir=internal)
close <- function(a,b,tol=1e-8) {
  if (!isTRUE(all.equal(a,b,tolerance=tol,check.attributes=FALSE)))
    stop("Numerical comparison failed: ",paste(all.equal(a,b,tolerance=tol),collapse=" "))
}
errors <- function(expr,pattern) {
  err <- tryCatch({ force(expr); NULL },error=identity)
  if (!inherits(err,"error") || !grepl(pattern,conditionMessage(err)))
    stop("Expected an error matching: ",pattern)
}
set.seed(211)
for (n in 4:8) for (p in c(1L,3L)) {
  x <- matrix(rnorm(n*p),n,p);y <- matrix(rnorm(2*n),n,2)
  sx <- median(rowSums(x*x));sy <- median(rowSums(y*y))
  close(kernel(x,sx),reference_kernel(x,sx))
  close(kernel(x,sx,TRUE),reference_center(reference_kernel(x,sx)))
  ref <- reference_estimate(x,y,sx,sy)
  close(unlist(ipc_estimate(x,y)[names(ref)]),ref)
}
x <- matrix(rnorm(120),24,5);y <- matrix(rnorm(96),24,4)
est <- ipc_estimate(x,y)
close(est$ipc2,ipc_estimate(y,x)$ipc2)
index <- sample.int(24)
close(est$ipc2,ipc_estimate(x[index,],y[index,])$ipc2)
rotation <- qr.Q(qr(matrix(rnorm(25),5,5)))
close(est$ipc2,ipc_estimate(x %*% rotation,y)$ipc2)
close(ipc_estimate(x,x)$ipc2,1)
base <- ipc_test(x,y)
close(base$statistic,24*est$ipc2/sqrt(2))
close(base$p.value,pnorm(unname(base$statistic),lower.tail=FALSE))

# Compare streaming top-s selection with all marginal scores.
xx <- x[1:8,,drop=FALSE];yy <- y[1:8,,drop=FALSE]
pairs <- expand.grid(x=seq_len(ncol(xx)),y=seq_len(ncol(yy)))
pairs$ipc2 <- vapply(seq_len(nrow(pairs)),function(i)
  ipc_estimate(xx[,pairs$x[i]],yy[,pairs$y[i]])$ipc2,numeric(1))
pairs <- pairs[order(-pairs$ipc2,pairs$x,pairs$y),]
close(as.matrix(screen(xx,yy,4,screening="reference",screening_scale="marginal")$pairs),
      as.matrix(head(pairs,4)))

# Seed preservation, cross-split calculation, and exchanging fold labels.
old_rng <- .Random.seed
fit <- ipc_rcv_test(x,y,s=3,seed=17)
stopifnot(identical(old_rng,.Random.seed))
again <- ipc_rcv_test(x,y,s=3,seed=17)
stopifnot(identical(fit$p.value,again$p.value),
          identical(fit$details$split,again$details$split))
a <- fit$details$fold1;b <- fit$details$fold2
stopifnot(length(intersect(a$train,a$test))==0L,identical(a$train,b$test))
t1 <- ipc_estimate(x[a$test,a$selected$x,drop=FALSE],
                   y[a$test,a$selected$y,drop=FALSE])$ipc2
t2 <- ipc_estimate(x[b$test,b$selected$x,drop=FALSE],
                   y[b$test,b$selected$y,drop=FALSE])$ipc2
close(fit$estimate,(t1+t2)/2)
close(fit$statistic,24*(t1+t2)/4)
close(fit$p.value,pnorm(unname(fit$statistic),lower.tail=FALSE))
close(fit$p.value,ipc_rcv_test(x,y,s=3,split=3L-fit$details$split)$p.value)

# Retain signed estimates; do not hide undefined cases.
set.seed(120)
negative_found <- FALSE
for (i in seq_len(100)) {
  a <- matrix(rnorm(18),6,3);b <- matrix(rnorm(12),6,2)
  e <- ipc_estimate(a,b)
  if (e$ipc2 < -1e-3) { negative_found <- TRUE;stopifnot(e$ipcov2<0);break }
}
stopifnot(negative_found)
errors(ipc_estimate(rep(1,24),y),"constant")
errors(ipc_estimate(x,y[-1,]),"row counts")
errors(ipc_estimate(x,y,sigma2_x=0),"positive")
errors(ipc_estimate(x,y,sigma2_x=1+1i),"positive")
errors(ipc_estimate(replace(x,1,NA),y),"finite")
errors(ipc_rcv_test(x[-1,],y[-1,]),"even")
errors(ipc_rcv_test(x,y,s=21),"p\\*q")
errors(ipc_rcv_test(x,y,s=3,seed=1,split=rep(1:2,12)),"either")
errors(ipc_rcv_test(x,y,s=3,threads=1.5),"positive integer")
errors(ipc_rcv_test(x,y,s=3,screening_scale="other"),"'arg'")

# Anchor both automatic scale conventions to a full marginal enumeration.
for (policy in c("joint","marginal")) {
  checked <- ipc_rcv_test(x[1:16,],y[1:16,],s=3,seed=17,screening_scale=policy)
  stopifnot(checked$details$screening_scale==policy)
  for (fold in checked$details[c("fold1","fold2")]) {
    tx <- x[fold$train,,drop=FALSE]; ty <- y[fold$train,,drop=FALSE]
    expected <- expand.grid(x=seq_len(ncol(tx)),y=seq_len(ncol(ty)))
    scale_x <- if (policy=="joint") rep(median(rowSums(tx^2)),ncol(tx)) else apply(tx^2,2,median)
    scale_y <- if (policy=="joint") rep(median(rowSums(ty^2)),ncol(ty)) else apply(ty^2,2,median)
    close(fold$selected$sigma2_x,scale_x)
    close(fold$selected$sigma2_y,scale_y)
    expected$ipc2 <- vapply(seq_len(nrow(expected)),function(k) {
      i <- expected$x[k]; j <- expected$y[k]
      reference_estimate(tx[,i,drop=FALSE],ty[,j,drop=FALSE],scale_x[i],scale_y[j])[["ipc2"]]
    },numeric(1))
    expected <- expected[order(-expected$ipc2,expected$x,expected$y),]
    close(as.matrix(fold$selected$pairs),as.matrix(head(expected,3L)))
    heldout <- ipc_estimate(x[fold$test,fold$selected$x,drop=FALSE],
                             y[fold$test,fold$selected$y,drop=FALSE])
    close(heldout$ipc2,fold$estimate$ipc2)
  }
}
fixed_joint <- ipc_rcv_test(x,y,s=3,seed=17,sigma2_x=2,sigma2_y=3)
fixed_marginal <- ipc_rcv_test(x,y,s=3,seed=17,sigma2_x=2,sigma2_y=3,
                               screening_scale="marginal")
close(fixed_joint$statistic,fixed_marginal$statistic)
for (fold in fixed_joint$details[c("fold1","fold2")]) {
  stopifnot(all(fold$selected$sigma2_x==2),all(fold$selected$sigma2_y==3),
            fold$estimate$details$sigma2_x==2,fold$estimate$details$sigma2_y==3)
}
one_side <- ipc_rcv_test(x,y,s=3,seed=17,sigma2_x=2)
for (fold in one_side$details[c("fold1","fold2")]) {
  stopifnot(all(fold$selected$sigma2_x==2))
  close(fold$selected$sigma2_y,rep(median(rowSums(y[fold$train,,drop=FALSE]^2)),ncol(y)))
}

# Same scores and selected pairs across cache sizes and thread counts.
# Duplicate columns exercise ties and constant columns exercise exclusion.
sx <- cbind(x[, 1], x, x[, 1], 1)
sy <- cbind(y, y[, 1], 2)
split <- rep(1:2, each=12)
base_mb <- (96 * 24^2 + 24 * 24 * (ncol(sx) + ncol(sy) + 2)) / 1024^2
reference <- ipc_rcv_test(sx,sy,s=6,split=split,screening="reference")
serial <- ipc_rcv_test(sx,sy,s=6,split=split,threads=1L)
parallel <- ipc_rcv_test(sx,sy,s=6,split=split,threads=4L)
blocked <- ipc_rcv_test(sx,sy,s=6,split=split,threads=4L,
                        max_memory_mb=base_mb+3500/1024^2)
fallback <- ipc_rcv_test(sx,sy,s=6,split=split,threads=4L,
                         max_memory_mb=base_mb+800/1024^2)
stopifnot(blocked$details$fold1$selected$screening$engine == "cached",
          blocked$details$fold1$selected$screening$extra_memory_mb <
            serial$details$fold1$selected$screening$extra_memory_mb,
          fallback$details$fold1$selected$screening$engine == "reference")
for (result in list(serial, parallel, blocked, fallback)) {
  close(result$statistic, reference$statistic)
  close(result$p.value, reference$p.value)
  for (fold in c("fold1", "fold2")) {
    actual <- result$details[[fold]]$selected$pairs
    expected <- reference$details[[fold]]$selected$pairs
    stopifnot(identical(actual[c("x","y")], expected[c("x","y")]))
    close(actual$ipc2, expected$ipc2, tol=1e-12)
    if (result$details[[fold]]$selected$screening$engine == "cached")
      stopifnot(identical(actual, serial$details[[fold]]$selected$pairs))
  }
}
errors(ipc_rcv_test(sx,sy,s=ncol(sx)*ncol(sy),split=split),
       "Fewer than s eligible")
cat("All IPC numerical checks passed.\n")
