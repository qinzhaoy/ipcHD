# Run scripts from the ipcHD repository or unpacked submission root.
acceleration_source_dir <- file.path("experiments", "acceleration")

acceleration_results_dir <- function(default = file.path("results", "acceleration")) {
  Sys.getenv("IPCHD_ACCEL_RESULTS", unset = default)
}
