# Exploratory sensitivity analysis, with identical data and splits.
# Transformations here are alternatives to the recorded experiment settings.
# Rscript experiments/audit_preprocessing.R [output-directory]
library(ipcHD)
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)<=1L)
out <- if (length(args)) args[1L] else "results/preprocessing-audit"
dir.create(out,recursive=TRUE,showWarnings=FALSE)
stopifnot(!file.exists(file.path(out,"raw.csv")))
RNGkind("Mersenne-Twister","Inversion","Rejection")
baseline <- read.csv("results/simulation-full/raw_results.csv")
trials <- subset(baseline,method=="IPC-RCV" & d==500L &
                   model %in% c("I","III","IV") & replicate<=50L)
n <- 150L
d <- 500L
upper <- chol(0.5^abs(outer(seq_len(d),seq_len(d),"-")))
results <- vector("list",nrow(trials))
for (i in seq_len(nrow(trials))) {
  trial <- trials[i,]
  if (trial$replicate %% 10L == 1L) {
    cat("Model",trial$model,"replicate",trial$replicate,"\n")
    flush.console()
  }
  set.seed(trial$data_seed)
  x <- matrix(rnorm(n*d),n,d) %*% upper
  y <- matrix(rnorm(n*d),n,d)
  if (trial$model=="III") y[,1:3] <- y[,1:3]+5*x[,1:3]^2
  if (trial$model=="IV") y <- y+3*cos(x)
  mean_y <- rep(0,d)
  if (trial$model=="III") mean_y[1:3] <- 5
  if (trial$model=="IV") mean_y[] <- 3*exp(-0.5)
  versions <- list(raw=list(x=x,y=y),
    population_centered=list(x=x,y=sweep(y,2L,mean_y,"-")),
    sample_centered=list(x=scale(x,scale=FALSE),y=scale(y,scale=FALSE)),
    sample_standardized=list(x=scale(x),y=scale(y)))
  rows <- lapply(names(versions),function(name) {
    data <- versions[[name]]
    fit <- ipc_rcv_test(data$x,data$y,s=6,seed=trial$split_seed,threads=4L,
                         screening_scale="marginal")
    if (name=="raw") stopifnot(abs(fit$p.value-trial$p_value)<1e-10,
                               abs(unname(fit$statistic)-trial$statistic)<1e-10)
    selections <- fit$details[c("fold1","fold2")]
    matched <- vapply(selections,function(fold) {
      pairs <- fold$selected$pairs
      sum(pairs$x==pairs$y & (trial$model=="IV" | pairs$x %in% 1:3))
    },integer(1))
    data.frame(model=trial$model,replicate=trial$replicate,data_seed=trial$data_seed,
               split_seed=trial$split_seed,preprocessing=name,
               p_value=fit$p.value,reject=fit$p.value<0.05,
               fold1_matches=matched[1L],fold2_matches=matched[2L])
  })
  results[[i]] <- do.call(rbind,rows)
  write.table(results[[i]],file.path(out,"raw.csv"),sep=",",row.names=FALSE,
              col.names=i==1L,append=i>1L)
}
raw <- do.call(rbind,results)
summary <- do.call(rbind,lapply(split(raw,list(raw$model,raw$preprocessing),drop=TRUE),
  function(cell) {
    count <- nrow(cell)
    rate <- mean(cell$reject)
    z <- qnorm(0.975)
    denominator <- 1+z^2/count
    center <- (rate+z^2/(2*count))/denominator
    half <- z*sqrt(rate*(1-rate)/count+z^2/(4*count^2))/denominator
    data.frame(model=cell$model[1L],preprocessing=cell$preprocessing[1L],
               n_trials=count,rejections=sum(cell$reject),rate,
               ci_low=max(0,center-half),ci_high=min(1,center+half),
               selected_folds=sum(cell$fold1_matches>0)+sum(cell$fold2_matches>0),
               total_folds=2L*count)
  }))
write.csv(summary,file.path(out,"summary.csv"),row.names=FALSE)
print(summary,row.names=FALSE)
cat("These are sensitivity experiments. Author preprocessing is unverified.\n")
