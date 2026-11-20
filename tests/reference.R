# Small-sample oracle: literal distinct-index sums from Section 2.2.
# Intended for tests only; O(n^4) time. Scales are held fixed per dataset.
reference_kernel <- function(z, sigma2) {
  z <- as.matrix(z)
  w <- cbind(sqrt(sigma2), z)
  w <- w / sqrt(rowSums(w^2))
  cosine <- tcrossprod(w)
  cosine[] <- pmin(1, pmax(-1, cosine))
  a <- acos(cosine)
  diag(a) <- 0
  a
}
reference_u <- function(a, b) {
  n <- nrow(a)
  stopifnot(n >= 4L, n <= 12L)
  two <- three <- four <- 0
  for (i in seq_len(n)) for (j in setdiff(seq_len(n), i)) {
    two <- two + a[i,j] * b[i,j]
    for (k in setdiff(seq_len(n), c(i,j))) {
      three <- three + a[i,j] * b[i,k]
      for (l in setdiff(seq_len(n), c(i,j,k)))
        four <- four + a[i,j] * b[k,l]
    }
  }
  two/(n*(n-1)) - 2*three/(n*(n-1)*(n-2)) +
    four/(n*(n-1)*(n-2)*(n-3))
}
reference_center <- function(a) {
  n <- nrow(a)
  z <- a - outer(rowSums(a), rep(1,n))/(n-2) -
    outer(rep(1,n), colSums(a))/(n-2) + sum(a)/((n-1)*(n-2))
  diag(z) <- 0
  z
}
reference_estimate <- function(x,y,sigma2_x,sigma2_y) {
  a <- reference_kernel(x,sigma2_x)
  b <- reference_kernel(y,sigma2_y)
  xy <- reference_u(a,b)
  xx <- reference_u(a,a)
  yy <- reference_u(b,b)
  c(ipcov2=xy, ipc2=xy/sqrt(xx*yy), self_x=xx, self_y=yy)
}
