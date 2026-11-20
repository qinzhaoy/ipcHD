# Standalone serial implementation; load with load_functions.R.
# High-dimensional IPC independence test
#
# Parameters x, y, sigma2_x, sigma2_y, max_memory_mb: see ipc_estimate.R.
# return: An htest object with statistic Z, upper-tail normal p.value, signed
#   squared IPC estimate, raw_estimate, and details including realized scales.
# details: Theorem 2 gives Z=n*ipc2/sqrt(2) asymptotically standard normal under
#   independence and Conditions 1-2 with at least one diverging dimension.
#   This function explicitly uses that approximation; it has no automatic
#   dimension cutoff or low-dimensional calibration. Independent observations
#   and the paper's regularity conditions are the user's responsibility.
# references: Zhang and Zhu (2024), doi:10.1093/biomet/asad070, Theorem 2.
# examples: # set.seed(8)
# ipc_test(matrix(rnorm(400),40,10), matrix(rnorm(400),40,10))
ipc_test <- function(x,y,sigma2_x=NULL,sigma2_y=NULL,max_memory_mb=512) {
  data.name <- paste(paste(deparse(substitute(x)), collapse=" "), "and",
                     paste(deparse(substitute(y)), collapse=" "))
  result <- ipc_estimate(x,y,sigma2_x,sigma2_y,max_memory_mb)
  z <- result$details$n*result$ipc2/sqrt(2)
  structure(list(statistic=c(Z=z),p.value=stats::pnorm(z,lower.tail=FALSE),
    estimate=c(ipc2=result$ipc2),raw_estimate=c(ipcov2=result$ipcov2),
    null.value=c(ipc2=0),alternative="greater",
    method="IPC independence test (high-dimensional normal approximation)",
    data.name=data.name,parameter=c(n=result$details$n),
    details=c(result$details,list(calibration="asymptotic",self_x=result$self_x,
                                 self_y=result$self_y))),class="htest")
}
