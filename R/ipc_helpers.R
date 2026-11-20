# Internal helpers shared by the three public functions.
.ipc_matrix <- function(z, name) {
  if (is.data.frame(z)) {
    if (!all(vapply(z, is.numeric, logical(1))))
      stop(name, " must contain only numeric columns.", call. = FALSE)
    z <- as.matrix(z)
  }
  if (is.numeric(z) && is.null(dim(z))) z <- matrix(z, ncol = 1L)
  if (!is.matrix(z) || !is.numeric(z) || is.complex(z) ||
      nrow(z) < 4L || ncol(z) < 1L || any(!is.finite(z)))
    stop(name, " must be a finite numeric matrix with at least 4 rows.", call. = FALSE)
  storage.mode(z) <- "double"
  z
}
.ipc_data <- function(x, y, max_memory_mb) {
  x <- .ipc_matrix(x, "x"); y <- .ipc_matrix(y, "y")
  if (nrow(x) != nrow(y)) stop("x and y must have equal row counts.", call. = FALSE)
  .ipc_positive(max_memory_mb, "max_memory_mb")
  n <- as.double(nrow(x))
  estimate <- (96*n*n + 24*n*(ncol(x)+ncol(y)+2))/1024^2
  if (estimate > max_memory_mb)
    stop(sprintf("Estimated dense working memory %.1f MiB exceeds max_memory_mb; increase it explicitly if appropriate.", estimate), call. = FALSE)
  list(x=x, y=y, memory_mb=estimate)
}
.ipc_positive <- function(value, name) {
  if (!is.numeric(value) || is.complex(value) || length(value)!=1L || !is.finite(value) || value<=0)
    stop(name, " must be a finite positive scalar.", call. = FALSE)
  invisible(value)
}
.ipc_scale <- function(z, value, name) {
  if (!is.null(value)) { .ipc_positive(value,name); return(as.double(value)) }
  # Overflow in the median squared norm is reported, never silently repaired.
  value <- stats::median(rowSums(z*z))
  if (!is.finite(value) || value<=0)
    stop("Default ", name, " is zero/non-finite; supply an explicit positive scale.", call. = FALSE)
  value
}
.ipc_constant <- function(z) {
  vapply(seq_len(ncol(z)), function(j) all(z[,j]==z[1L,j]), logical(1))
}
.ipc_compute <- function(x,y,sigma2_x,sigma2_y) {
  if (all(.ipc_constant(x)) || all(.ipc_constant(y)))
    stop("Normalized IPC is undefined for a constant input.", call. = FALSE)
  sx <- .ipc_scale(x,sigma2_x,"sigma2_x")
  sy <- .ipc_scale(y,sigma2_y,"sigma2_y")
  result <- ipc_cpp_estimate(x,y,sx,sy)
  result$details <- list(n=nrow(x),p=ncol(x),q=ncol(y),sigma2_x=sx,sigma2_y=sy)
  result
}
.ipc_count <- function(s, maximum) {
  if (!is.numeric(s) || is.complex(s) || length(s)!=1L || !is.finite(s) || s<1 ||
      s!=floor(s) || s>maximum || s>.Machine$integer.max)
    stop("s must be a positive integer no larger than p*q.", call. = FALSE)
  as.integer(s)
}
.ipc_scales <- function(z, supplied, name, screening_scale = "joint") {
  constant <- .ipc_constant(z)
  if (all(constant)) return(rep(NA_real_, ncol(z)))
  if (screening_scale == "joint") {
    result <- rep(.ipc_scale(z, supplied, name), ncol(z))
    result[constant] <- NA_real_
    return(result)
  }
  vapply(seq_len(ncol(z)), function(j) {
    if (constant[j]) return(NA_real_)
    .ipc_scale(z[,j,drop=FALSE],supplied,name)
  }, numeric(1))
}
.ipc_screen <- function(x, y, s, sigma2_x = NULL, sigma2_y = NULL,
                        screening = "cached", threads = 1L, budget_bytes = 0,
                        screening_scale = "joint") {
  sx <- .ipc_scales(x, sigma2_x, "sigma2_x", screening_scale)
  sy <- .ipc_scales(y, sigma2_y, "sigma2_y", screening_scale)
  result <- if (screening == "reference") {
    list(pairs = ipc_cpp_screen_reference(x, y, sx, sy, s), engine = "reference",
         threads_used = 1L, extra_memory_mb = 0)
  } else {
    ipc_cpp_screen_cached(x, y, sx, sy, s, budget_bytes, threads)
  }
  pairs <- result$pairs
  list(pairs=pairs,x=sort(unique(pairs$x)),y=sort(unique(pairs$y)),
       sigma2_x=sx, sigma2_y=sy,
       screening=list(engine=result$engine, scale=screening_scale, threads_used=result$threads_used,
                      extra_memory_mb=result$extra_memory_mb))
}
.ipc_split <- function(n, seed, split) {
  if (!is.null(split)) {
    if (!is.null(seed)) stop("Supply either split or seed, not both.", call. = FALSE)
    if (!is.numeric(split) || is.complex(split) || length(split)!=n || anyNA(split) ||
        !all(split %in% c(1,2)) || sum(split==1)!=n/2)
      stop("split must have n labels (1 or 2), with equal group sizes.", call. = FALSE)
    return(as.integer(split))
  }
  if (!is.null(seed)) {
    if (!is.numeric(seed) || is.complex(seed) || length(seed)!=1 || !is.finite(seed) ||
        seed<0 || seed>.Machine$integer.max || seed!=floor(seed))
      stop("seed must be a nonnegative integer.", call. = FALSE)
    had_seed <- exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
    if (had_seed) old_seed <- get(".Random.seed",envir=.GlobalEnv)
    on.exit({
      if (had_seed) assign(".Random.seed",old_seed,envir=.GlobalEnv)
      else if (exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE))
        rm(".Random.seed",envir=.GlobalEnv)
    }, add=TRUE)
    set.seed(as.integer(seed))
  }
  labels <- rep(2L,n)
  labels[sample.int(n,n/2)] <- 1L
  labels
}
