# Section 4.3 of Zhang & Zhu (2024), doi:10.1093/biomet/asad070.
# Run after installing ipcHD: Rscript experiments/simulate_paper.R [mode] [threads] [out]

local({
  run <- function() {
  args <- commandArgs(trailingOnly=TRUE)
  if (length(args) > 3L) stop("Supply at most mode, threads and output directory.")
  mode <- if (length(args)) args[[1]] else "course"
  if (!mode %in% c("full", "course", "quick"))
    stop("Mode must be full, course or quick.")
  threads <- if (length(args) >= 2L) suppressWarnings(as.numeric(args[[2]])) else 4L
  if (!is.finite(threads) || threads < 1 || threads != floor(threads) ||
      threads > .Machine$integer.max)
    stop("threads must be a positive integer.")
  threads <- as.integer(threads)
  library(ipcHD)

  # Paper settings. The stated s=6 also equals ceiling(log(150)).
  n <- 150L
  dimensions <- switch(mode, full=c(20L,50L,100L,200L,500L),
                       course=c(20L,50L,100L,200L), quick=20L)
  repetitions <- if (mode == "quick") 2L else 200L
  models <- c("I", "II", "III", "IV")
  methods <- c("IPC", "IPC-RCV")
  alpha <- 0.05
  s <- 6L
  rho <- 0.5
  seed_base <- 20241119L

  out <- if (length(args) >= 3L) args[[3]] else file.path("results", paste0("simulation-",mode,"-joint"))
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  raw_path <- file.path(out, "raw_results.csv")
  summary_path <- file.path(out, "summary.csv")
  table_path <- file.path(out, "rejection_table.csv")
  log_path <- file.path(out, "run_log.txt")
  log_message <- function(..., display=TRUE) {
    line <- paste0(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), " | ", paste0(...,collapse=""))
    cat(line, "\n", file=log_path, append=TRUE)
    if (display) {
      cat(line, "\n")
      flush.console()
    }
  }

  package_dir <- system.file(package="ipcHD")
  installed_files <- c(file.path(package_dir, "DESCRIPTION"),
    list.files(file.path(package_dir,"libs"), pattern="\\.(dll|so)$",
               recursive=TRUE, full.names=TRUE),
    list.files(file.path(package_dir,"R"), pattern="\\.rd[bx]$", full.names=TRUE))
  script <- grep("^--file=", commandArgs(), value=TRUE)
  fingerprint <- unname(tools::md5sum(c(installed_files, sub("^--file=", "", script))))
  config <- list(mode=mode,n=n,dimensions=dimensions,repetitions=repetitions,
    models=models,alpha=alpha,s=s,rho=rho,seed_base=seed_base,threads=threads,
    package_version=as.character(utils::packageVersion("ipcHD")),
    rng=c("Mersenne-Twister","Inversion","Rejection"),
    model_II_III="Signals in columns 1:3; columns 4:d are noise (interpretation of prose)",
    screening_scale="joint",
    scales="Training-half joint squared-norm median for screening; selected held-out joint median for testing",
    installed_and_script_md5=fingerprint)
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
  cat(paste(capture.output(sessionInfo()),collapse="\n"),"\n",
      file=file.path(out,"session_info.txt"),append=TRUE)
  cat(paste(capture.output(Sys.info()[c("sysname","release","version","machine")]),collapse="\n"),"\n",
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
  warmed <- ipc_rcv_test(warm_x,warm_y,s=6,seed=17,threads=threads,screening_scale="joint")
  log_message("Warmed up. Saved test calls: ",nrow(raw),". Requested threads: ",threads,
              "; realized on example: ",warmed$details$fold1$selected$screening$threads_used)
  export_summary()

  for (d in dimensions) {
    sigma <- rho^abs(outer(seq_len(d),seq_len(d),"-"))
    upper <- chol(sigma)
    for (model in models) for (b in seq_len(repetitions)) {
      if (b == 1L) log_message("Model ",model,", dimension ",d)
      keys <- make_key(model,d,b,methods)
      if (all(keys %in% done)) next
      data_seed <- as.integer(seed_base+match(model,models)*1000000+d*1000+b)
      split_seed <- as.integer(data_seed+10000000)
      set.seed(data_seed)
      data <- generate_data(d,model,upper)
      for (method in methods) {
        key <- make_key(model,d,b,method)
        if (key %in% done) next
        error_text <- NULL
        fit <- NULL
        timing <- system.time({
          fit <- tryCatch(
            if (method=="IPC") ipc_test(data$x,data$y)
            else ipc_rcv_test(data$x,data$y,s=s,seed=split_seed,threads=threads,
                               screening_scale="joint"),
            error=function(e) {error_text <<- conditionMessage(e);NULL})
        }, gcFirst=FALSE)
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
        if (nrow(raw) %% 50L == 0L) export_summary()
        log_message("DONE p=",format(p_value,digits=5)," elapsed=",
                    round(row$elapsed_sec,3)," s (",model,", d=",d,
                    ", rep=",b,", ",method,")",display=FALSE)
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
        color <- c("#2457A7","#D55E00")[j]
        segments(a$d,a$ci95_low,a$d,a$ci95_high,col=adjustcolor(color,0.45))
        lines(a$d,a$rate,type="b",pch=c(16,17)[j],col=color)
      }
      legend("bottomright",legend=methods,col=c("#2457A7","#D55E00"),
             pch=c(16,17),lty=1,bty="n",cex=0.85)
    }
  }
  plot_rates()
  cat("\nRejection proportions (your simulated results):\n")
  print(read.csv(table_path),row.names=FALSE,digits=3)
  log_message("COMPLETE. Results: ",out)
  if (mode=="quick")
    cat("Quick mode only checks execution. Use course or full for the experiment.\n")
  }
  run()
})
