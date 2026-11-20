# Explicit alternatives to current settings, evaluated on identical trials.
# Rscript experiments/audit_conventions.R [output-directory] [replications] [conventions]
library(ipcHD)
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)<=3L)
out <- if (length(args)) args[1L] else "results/conventions-audit"
repetitions <- if (length(args)>1L) as.integer(args[2L]) else 20L
conventions <- if (length(args)>2L) strsplit(args[3L],",",fixed=TRUE)[[1L]] else
  c("baseline","v_screen","fixed_one","pooled_screen")
stopifnot(length(repetitions)==1L,!is.na(repetitions),repetitions>=1L,repetitions<=200L)
stopifnot(length(conventions)>0L,!anyDuplicated(conventions),
          all(conventions %in% c("baseline","v_screen","fixed_one","pooled_screen")))
dir.create(out,recursive=TRUE,showWarnings=FALSE)
stopifnot(!file.exists(file.path(out,"raw.csv")))
Rcpp::sourceCpp("experiments/screening_conventions.cpp")
RNGkind("Mersenne-Twister","Inversion","Rejection")

# Validate both kernel conventions against direct base-R formulas.
set.seed(826L)
xx <- matrix(rnorm(9*3),9,3)
yy <- matrix(rnorm(9*4),9,4)
sx <- apply(xx^2,2,median)
sy <- apply(yy^2,2,median)
for (biased in c(FALSE,TRUE)) {
  kernel <- function(z,scale) {
    theta <- atan(z/sqrt(scale))
    a <- abs(outer(theta,theta,"-"))
    if (biased) return(sweep(sweep(a,1,rowMeans(a)),2,colMeans(a))+mean(a))
    b <- a-outer(rowSums(a),rep(1,9))/7-outer(rep(1,9),colSums(a))/7+sum(a)/(8*7)
    diag(b) <- 0
    b
  }
  pairs <- expand.grid(x=1:3,y=1:4)
  pairs$ipc2 <- vapply(seq_len(nrow(pairs)),function(i) {
    a <- kernel(xx[,pairs$x[i]],sx[pairs$x[i]])
    b <- kernel(yy[,pairs$y[i]],sy[pairs$y[i]])
    sum(a*b)/sqrt(sum(a^2)*sum(b^2))
  },numeric(1))
  pairs <- pairs[order(-pairs$ipc2,pairs$x,pairs$y),]
  actual <- audit_screen_cpp(xx,yy,sx,sy,s=12L,biased=biased)
  stopifnot(identical(pairs$x,actual$x),identical(pairs$y,actual$y),
            max(abs(pairs$ipc2-actual$ipc2))<1e-12)
}

saved <- read.csv("results/simulation-full/raw_results.csv")
trials <- subset(saved,method=="IPC-RCV" & d==500L & model %in% c("I","III","IV") &
                   replicate<=repetitions)
n <- 150L
d <- 500L
upper <- chol(0.5^abs(outer(seq_len(d),seq_len(d),"-")))
rows <- vector("list",nrow(trials))
for (i in seq_len(nrow(trials))) {
  trial <- trials[i,]
  if (trial$replicate %% 10L==1L) {
    cat(trial$model,trial$replicate,"\n"); flush.console()
  }
  set.seed(trial$data_seed)
  x <- matrix(rnorm(n*d),n,d)%*%upper
  y <- matrix(rnorm(n*d),n,d)
  if (trial$model=="III") y[,1:3] <- y[,1:3]+5*x[,1:3]^2
  if (trial$model=="IV") y <- y+3*cos(x)
  set.seed(trial$split_seed)
  labels <- replace(rep(2L,n),sample.int(n,n/2),1L)
  run <- function(convention) {
    folds <- lapply(1:2,function(fold) {
      train <- which(labels==fold)
      test <- which(labels!=fold)
      xt <- x[train,,drop=FALSE]
      yt <- y[train,,drop=FALSE]
      scales_x <- apply(xt^2,2L,median)
      scales_y <- apply(yt^2,2L,median)
      if (convention=="fixed_one") { scales_x[]<-1; scales_y[]<-1 }
      if (convention=="pooled_screen") {
        scales_x[] <- median(rowSums(xt^2))
        scales_y[] <- median(rowSums(yt^2))
      }
      pairs <- audit_screen_cpp(xt,yt,scales_x,scales_y,
                                 biased=convention=="v_screen")
      estimate <- ipc_estimate(x[test,sort(unique(pairs$x)),drop=FALSE],
                               y[test,sort(unique(pairs$y)),drop=FALSE],
                               sigma2_x=if (convention=="fixed_one") 1 else NULL,
                               sigma2_y=if (convention=="fixed_one") 1 else NULL)
      list(value=estimate$ipc2,
           matched=any(pairs$x==pairs$y & (trial$model=="IV" | pairs$x %in% 1:3)))
    })
    stat <- n*(folds[[1L]]$value+folds[[2L]]$value)/4
    p <- pnorm(stat,lower.tail=FALSE)
    if (convention=="baseline") stopifnot(abs(p-trial$p_value)<1e-10,
                                          abs(stat-trial$statistic)<1e-10)
    data.frame(model=trial$model,replicate=trial$replicate,data_seed=trial$data_seed,
               split_seed=trial$split_seed,convention,p_value=p,reject=p<0.05,
               baseline_p=trial$p_value,baseline_reject=trial$reject,
               matched_folds=sum(vapply(folds,function(z) z$matched,logical(1))))
  }
  rows[[i]] <- do.call(rbind,lapply(conventions,run))
  write.table(rows[[i]],file.path(out,"raw.csv"),sep=",",row.names=FALSE,
              col.names=i==1L,append=i>1L)
}
raw <- do.call(rbind,rows)
summary <- do.call(rbind,lapply(split(raw,list(raw$model,raw$convention),drop=TRUE),
  function(cell) {
    rate <- mean(cell$reject)
    n_trials <- nrow(cell)
    z <- qnorm(0.975); den <- 1+z^2/n_trials
    center <- (rate+z^2/(2*n_trials))/den
    half <- z*sqrt(rate*(1-rate)/n_trials+z^2/(4*n_trials^2))/den
    data.frame(model=cell$model[1L],convention=cell$convention[1L],n_trials,
               rejections=sum(cell$reject),rate,ci_low=max(0,center-half),
               ci_high=min(1,center+half),matched_folds=sum(cell$matched_folds))
  }))
write.csv(summary,file.path(out,"summary.csv"),row.names=FALSE)
print(summary,row.names=FALSE)
writeLines(c(
  "n=150; p=q=500; s=6; the archived data and split seeds are reused.",
  paste("Replications per model:",repetitions),
  paste("Conventions:",paste(conventions,collapse=", ")),
  "baseline: marginal median squared scales; U screening and U held-out estimates.",
  "v_screen: V centering and normalization for screening; U held-out estimates.",
  "fixed_one: squared scale 1 for all marginal and held-out calculations.",
  "pooled_screen: training-half joint squared-norm medians for all marginal scores;",
  "held-out estimation recomputes joint scales on the selected held-out columns.",
  "These conventions are diagnostic alternatives; author settings are unverified."
),file.path(out,"settings.txt"))
