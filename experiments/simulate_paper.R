# Section 4.3 of Zhang & Zhu (2024), doi:10.1093/biomet/asad070.
# Run from the directory containing load_functions.R:
#   source("simulate_paper.R")
# Optional short execution check (NOT a paper experiment):
#   options(ipc.paper.mode="quick"); source("simulate_paper.R")
# Then restore: options(ipc.paper.mode="full")
# Original IPC functions are loaded unchanged. No packages are installed.

local({
  run <- function() {
  mode <- getOption("ipc.paper.mode", "full")
  if (!mode %in% c("full", "quick")) stop("Mode must be full or quick.")
  if (!file.exists("load_functions.R"))
    stop("Set the R working directory to the ipc-functions folder first.")

  # Paper settings. s=6 follows the stated count, NOT ceiling(log(150))=5.
  n <- 150L
  dimensions <- if (mode == "full") c(20L,50L,100L,200L,500L) else 20L
  repetitions <- if (mode == "full") 200L else 2L
  models <- c("I", "II", "III", "IV")
  methods <- c("IPC", "IPC-RCV")
  alpha <- 0.05
  s <- 6L
  rho <- 0.5
  seed_base <- 20241119L

  out <- file.path(getwd(), "paper_results", mode)
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  raw_path <- file.path(out, "raw_results.csv")
  summary_path <- file.path(out, "summary.csv")
  table_path <- file.path(out, "rejection_table.csv")
  log_path <- file.path(out, "run_log.txt")
  log_message <- function(...) {
    line <- paste0(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), " | ", paste0(...,collapse=""))
    cat(line, "\n")
    cat(line, "\n", file=log_path, append=TRUE)
    flush.console()
  }

  source_files <- c("load_functions.R","ipc_helpers.R","ipc_backend.cpp",
                    "ipc_estimate.R","ipc_test.R","ipc_rcv_test.R")
  config <- list(mode=mode,n=n,dimensions=dimensions,repetitions=repetitions,
    models=models,alpha=alpha,s=s,rho=rho,seed_base=seed_base,
    rng=c("Mersenne-Twister","Inversion","Rejection"),
    model_II_III="Signals in columns 1:3; columns 4:d are noise (interpretation of prose)",
    scales="Existing defaults: median row squared norm on each current dataset",
    source_md5=tools::md5sum(source_files))
  config_path <- file.path(out, "config.rds")
  if (file.exists(config_path)) {
    if (!identical(config, readRDS(config_path)))
      stop("Settings/source differ from the saved run. Use a new result directory; do not mix runs.")
  } else {
    if (file.exists(raw_path)) stop("Raw results exist but config.rds is missing.")
    saveRDS(config, config_path)
    writeLines(capture.output(str(config)),file.path(out,"settings.txt"))
  }

  log_message("START mode=", mode, "; n=",n,"; repeats=",repetitions,"; s=",s)
  log_message("II/III use 1:3 as signals and 4:d as noise; s=6 follows the stated count.")
  source("load_functions.R", local=TRUE)
  load_ipc_functions(path=".", envir=environment())
  cat(paste(capture.output(sessionInfo()),collapse="\n"),"\n",
      file=file.path(out,"session_info.txt"),append=TRUE)
  cat(paste(capture.output(Sys.info()),collapse="\n"),"\n",
      file=file.path(out,"session_info.txt"),append=TRUE)
  cat(paste(capture.output(Sys.getenv(c("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
      "MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"))),collapse="\n"),"\n",
      file=file.path(out,"session_info.txt"),append=TRUE)

  # Preserve the user's RNG state. Trial seeds make restart reproducible.
  old_kind <- RNGkind()
  had_seed <- exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE)
  if (had_seed) old_seed <- get(".Random.seed",envir=.GlobalEnv,inherits=FALSE)
  on.exit({
    do.call(RNGkind,as.list(old_kind))
    if (had_seed) assign(".Random.seed",old_seed,envir=.GlobalEnv)
    else if (exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE))
      rm(".Random.seed",envir=.GlobalEnv)
  },add=TRUE)
  RNGkind("Mersenne-Twister","Inversion","Rejection")

  raw <- data.frame(model=character(),d=integer(),replicate=integer(),
    method=character(),data_seed=integer(),split_seed=integer(),
    ipc2=numeric(),statistic=numeric(),p_value=numeric(),
    reject=logical(),elapsed_sec=numeric(),stringsAsFactors=FALSE)
  if (file.exists(raw_path)) {
    saved <- read.csv(raw_path,stringsAsFactors=FALSE)
    if (!identical(names(saved),names(raw))) stop("Unexpected raw_results.csv columns.")
    raw <- saved
  }
  make_key <- function(a,b,c,d) paste(a,b,c,d,sep="/")
  done <- make_key(raw$model,raw$d,raw$replicate,raw$method)
  if (anyDuplicated(done)) stop("Duplicate trial keys in raw_results.csv.")
  if (nrow(raw) && (anyNA(raw) || any(!is.finite(raw$p_value)) ||
      any(raw$p_value<0 | raw$p_value>1))) stop("Invalid saved trial results.")

  # A Cholesky factor is reused across repetitions. For row samples:
  # cov(Z %*% chol(Sigma)) = t(chol(Sigma)) %*% chol(Sigma) = Sigma.
  generate_data <- function(d, model, upper) {
    x <- matrix(rnorm(n*d),n,d) %*% upper
    epsilon <- matrix(rnorm(n*d),n,d)  # independent of x
    y <- epsilon
    if (model == "II") y[,1:3] <- x[,1:3] + epsilon[,1:3]
    if (model == "III") y[,1:3] <- 5*x[,1:3]^2 + epsilon[,1:3]
    if (model == "IV") y <- 3*cos(x) + epsilon
    list(x=x,y=y)
  }

  export_summary <- function() {
    rows <- list(); index <- 0L
    for (model in models) for (d in dimensions) for (method in methods) {
      a <- raw[raw$model==model & raw$d==d & raw$method==method,,drop=FALSE]
      count <- nrow(a); k <- sum(a$reject)
      rate <- if (count) k/count else NA_real_
      # Wilson interval remains nonzero-width for empirical rates 0 or 1.
      low <- high <- NA_real_
      if (count) {
        z <- qnorm(0.975); den <- 1+z^2/count
        mid <- (rate+z^2/(2*count))/den
        half <- z*sqrt(rate*(1-rate)/count+z^2/(4*count^2))/den
        low <- max(0,mid-half); high <- min(1,mid+half)
      }
      index <- index+1L
      rows[[index]] <- data.frame(model=model,d=d,method=method,
        measure=if (model=="I") "empirical_size" else "power",
        n=n,alpha=alpha,s=s,n_done=count,n_target=repetitions,
        complete=count==repetitions,rejections=k,rate=rate,
        mcse=if (count) sqrt(rate*(1-rate)/count) else NA_real_,
        ci95_low=low,ci95_high=high,
        median_elapsed_sec=if (count) median(a$elapsed_sec) else NA_real_)
    }
    summary <- do.call(rbind,rows)
    write.csv(summary,summary_path,row.names=FALSE)
    tab <- data.frame(model=rep(models,each=2),method=rep(methods,length(models)))
    for (d in dimensions) {
      tab[[paste0("d",d)]] <- vapply(seq_len(nrow(tab)),function(i) {
        z <- summary[summary$model==tab$model[i] & summary$method==tab$method[i] &
                     summary$d==d,,drop=FALSE]
        if (z$complete) z$rate else NA_real_
      },numeric(1))
    }
    # Incomplete cells are deliberately NA in the paper-style table.
    write.csv(tab,table_path,row.names=FALSE,na="NA")
    invisible(summary)
  }

  # Compilation, data generation, and this warm-up are outside recorded timings.
  set.seed(17L)
  warm_x <- matrix(rnorm(20*3),20,3)
  warm_y <- matrix(rnorm(20*3),20,3)
  invisible(ipc_test(warm_x,warm_y))
  invisible(ipc_rcv_test(warm_x,warm_y,s=6,seed=17))
  log_message("Loaded and warmed up. Saved test calls: ",nrow(raw),
              ". Large d may take substantial time in the serial RCV implementation.")
  export_summary()

  for (d in dimensions) {
    sigma <- rho^abs(outer(seq_len(d),seq_len(d),"-"))
    upper <- chol(sigma)
    for (model in models) for (b in seq_len(repetitions)) {
      keys <- make_key(model,d,b,methods)
      if (all(keys %in% done)) next
      data_seed <- as.integer(seed_base+match(model,models)*1000000+d*1000+b)
      split_seed <- as.integer(data_seed+10000000)
      set.seed(data_seed)
      data <- generate_data(d,model,upper)
      for (method in methods) {
        key <- make_key(model,d,b,method)
        if (key %in% done) next
        log_message("RUN model=",model," d=",d," rep=",b,"/",repetitions," ",method)
        error_text <- NULL
        fit <- NULL
        timing <- system.time({
          fit <- tryCatch(
            if (method=="IPC") ipc_test(data$x,data$y)
            else ipc_rcv_test(data$x,data$y,s=s,seed=split_seed),
            error=function(e) {error_text <<- conditionMessage(e);NULL})
        })
        if (!is.null(error_text)) {
          log_message("ERROR: ",error_text,". Trial was NOT counted as a non-rejection.")
          export_summary()
          stop("Simulation stopped; completed trials are saved. ",error_text,call.=FALSE)
        }
        p_value <- as.numeric(fit$p.value)
        statistic <- as.numeric(fit$statistic)
        estimate <- as.numeric(fit$estimate)
        if (length(p_value)!=1L || !is.finite(p_value) || p_value<0 || p_value>1 ||
            length(statistic)!=1L || !is.finite(statistic) ||
            length(estimate)!=1L || !is.finite(estimate))
          stop("Test returned an invalid result; this trial was not saved.")
        row <- data.frame(model=model,d=d,replicate=b,method=method,
          data_seed=data_seed,split_seed=split_seed,ipc2=estimate,
          statistic=statistic,p_value=p_value,reject=p_value<alpha,
          elapsed_sec=unname(timing[["elapsed"]]))
        exists_raw <- file.exists(raw_path)
        write.table(row,raw_path,sep=",",row.names=FALSE,
                    col.names=!exists_raw,append=exists_raw)
        raw <- rbind(raw,row);done <- c(done,key)
        export_summary()
        log_message("DONE p=",format(p_value,digits=5)," elapsed=",
                    round(row$elapsed_sec,3)," s")
      }
    }
  }

  summary <- export_summary()
  plot_path <- file.path(out,"rejection_rates.pdf")
  plot_rates <- function() {
    pdf(plot_path,width=9,height=7)
    on.exit(dev.off(),add=TRUE)
    par(mfrow=c(2,2),mar=c(4,4,3,1))
    for (model in models) {
      plot(range(dimensions)+c(-1,1),c(0,1),type="n",xlab="Dimension d",
        ylab=if (model=="I") "Empirical size" else "Power",
        main=paste("Model",model,if (mode=="quick") "(execution check only)" else ""))
      if (model=="I") abline(h=alpha,lty=3,col="gray50")
      for (j in seq_along(methods)) {
        a <- summary[summary$model==model & summary$method==methods[j] &
                     summary$complete,,drop=FALSE]
        lines(a$d,a$rate,type="b",pch=c(16,17)[j],col=c("#2457A7","#D55E00")[j])
      }
      legend("bottomright",legend=methods,col=c("#2457A7","#D55E00"),
             pch=c(16,17),lty=1,bty="n",cex=0.85)
    }
  }
  plot_rates()
  cat("\nRejection proportions (your simulated results):\n")
  print(read.csv(table_path),row.names=FALSE,digits=3)
  log_message("COMPLETE. Results: ",normalizePath(out,winslash="/"))
  if (mode=="quick")
    cat("Quick mode only checks execution. Set options(ipc.paper.mode='full') for the paper settings.\n")
  }
  run()
})
