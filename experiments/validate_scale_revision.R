# Check the rerun against the archived IPC results and independent scale diagnosis.
# Rscript experiments/validate_scale_revision.R [simulation-dir]
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1L) stop("Usage: Rscript experiments/validate_scale_revision.R [simulation-dir]")
root <- if (length(args)) args[[1L]] else "results/simulation-full-joint"
new <- read.csv(file.path(root,"raw_results.csv"))
old <- read.csv("results/simulation-full/raw_results.csv")
oracle <- read.csv("results/pooled-scale-audit/raw.csv")
config <- readRDS(file.path(root,"config.rds"))
stopifnot(nrow(new)==8000L,!anyDuplicated(new[c("model","d","replicate","method")]),
          identical(config$screening_scale,"joint"),config$package_version=="0.1.1",
          all(new$reject== (new$p_value<0.05)))
keys <- c("model","d","replicate","method")
paired <- merge(new,old,by=keys,suffixes=c("_new","_old"))
stopifnot(nrow(paired)==8000L,
          all(paired$data_seed_new==paired$data_seed_old),
          all(paired$split_seed_new==paired$split_seed_old))
basic <- subset(paired,method=="IPC")
basic_error <- max(abs(basic$p_value_new-basic$p_value_old),
                   abs(basic$statistic_new-basic$statistic_old),
                   abs(basic$ipc2_new-basic$ipc2_old))
stopifnot(basic_error<1e-10)
high <- subset(new,method=="IPC-RCV" & d==500L & model %in% c("I","III","IV"))
checked <- merge(high,oracle,by=c("model","replicate","data_seed","split_seed"),
                  suffixes=c("_package","_oracle"))
stopifnot(nrow(checked)==600L,
          all(checked$reject_package==checked$reject_oracle))
oracle_error <- max(abs(checked$p_value_package-checked$p_value_oracle))
stopifnot(oracle_error<1e-10)
summary <- data.frame(completed_tests=nrow(new),paired_seed_checks=nrow(paired),
                      basic_ipc_checks=nrow(basic),max_basic_error=basic_error,
                      independent_joint_checks=nrow(checked),max_joint_p_error=oracle_error)
write.csv(summary,file.path(root,"validation.csv"),row.names=FALSE)
print(summary,row.names=FALSE)
