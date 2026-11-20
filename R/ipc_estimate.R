# Standalone serial implementation; load with load_functions.R.
# Estimate squared improved projection covariance and correlation
#
# param: x,y Paired finite numeric matrices or numeric data frames; rows are
#   observations. Numeric vectors are treated as one-column matrices.
# param: sigma2_x,sigma2_y Positive squared scale parameters. NULL selects the
#   median squared row norm separately for each input. Zero defaults error.
# param: max_memory_mb Positive working-memory guard in MiB, default 512.
# return: A list containing ipcov2 (raw squared covariance estimate), ipc2
#   (signed squared correlation estimate), self_x, self_y, and details with
#   sample size, dimensions and realized squared scales.
# details: Uses the U-statistic of Section 2.2. The finite-sample ipc2 estimate
#   may be negative and is never square-rooted or truncated. Constant inputs
#   or zero centered-kernel norms have undefined normalized IPC and error.
#   No centering, standardization, NA omission or permutation calibration is
#   applied. Data-dependent scales do not imply exact finite-sample unbiasedness.
# references: Zhang, Y. and Zhu, L. (2024). Projective independence tests in
#   high dimensions: the curses and the cures. Biometrika 111, 1013-1027.
#   doi:10.1093/biomet/asad070.
# examples: # set.seed(7)
# x <- matrix(rnorm(240), 30, 8)
# y <- x + matrix(rnorm(240), 30, 8)
# ipc_estimate(x,y)
ipc_estimate <- function(x,y,sigma2_x=NULL,sigma2_y=NULL,max_memory_mb=512) {
  data <- .ipc_data(x,y,max_memory_mb)
  .ipc_compute(data$x,data$y,sigma2_x,sigma2_y)
}
