\name{ipc_estimate}
\alias{ipc_estimate}
\alias{ipc_test}
\alias{ipc_rcv_test}
\title{Improved projection correlation and tests of independence}
\description{
Estimate squared improved projection correlation (IPC), or test independence
with the full-sample IPC or the refitted cross-validation (IPC-RCV) procedure.
}
\usage{
ipc_estimate(x, y, sigma2_x = NULL, sigma2_y = NULL, max_memory_mb = 512)

ipc_test(x, y, sigma2_x = NULL, sigma2_y = NULL, max_memory_mb = 512)

ipc_rcv_test(x, y, s = NULL, seed = NULL, split = NULL,
  sigma2_x = NULL, sigma2_y = NULL, max_memory_mb = 512,
  threads = 1L, screening = c("cached", "reference"),
  screening_scale = c("joint", "marginal"))
}
\arguments{
\item{x, y}{Paired finite numeric vectors, matrices or numeric data frames.
Rows represent observations. Estimation requires at least four rows.
IPC-RCV requires an even number of rows, with at least eight in total.}
\item{sigma2_x, sigma2_y}{Positive squared scale parameters. A \code{NULL}
value uses the median squared row norm of the data used in that calculation.
In IPC-RCV screening, the default uses all columns of the corresponding
training half. The held-out estimate uses the selected held-out columns.
Explicit scales apply to screening and held-out calculations.
Specify a positive scale when the default is zero or non-finite.}
\item{max_memory_mb}{Positive working-memory budget in MiB. The implementation
estimates workspace and cache allocations. The estimate is independent of
the total memory used by the R session.}
\item{s}{Number of selected variable pairs per fold. The default is
\code{min(ceiling(log(n)), ncol(x) * ncol(y))} for matrix inputs. Constant
columns are excluded, and at least \code{s} eligible pairs are required.}
\item{seed}{Optional nonnegative integer for generating the split.
The caller's random-number state is preserved when a seed is given.}
\item{split}{Optional vector of labels 1 and 2 with equal counts, one
per observation. Supply at most one of \code{seed} and \code{split}.}
\item{threads}{Maximum number of OpenMP threads for scoring variable pairs.
The realized team size may depend on the compiler, runtime, problem size and memory budget.}
\item{screening}{Use \code{"cached"} for memory-bounded kernel reuse, or
\code{"reference"} for the original serial pair loop. With insufficient
cache budget or a build without OpenMP, the appropriate serial path is used.}
\item{screening_scale}{With \code{"joint"} (the default), all marginal
variables on one side share the median squared row norm of that side's
training half. With \code{"marginal"}, each nonconstant column uses its own
median square, reproducing version 0.1.0. The option affects automatic
screening scales. An explicit \code{sigma2_x} or \code{sigma2_y} overrides
automatic scale selection on that side.}
}
\details{
The estimator uses the angular kernel and U-centered inner products of
Zhang and Zhu (2024). The finite-sample estimate of squared IPC can be
negative. Degenerate inputs can make the normalized statistic undefined.

\code{ipc_test()} uses the right tail of a standard normal distribution
for \eqn{n\widehat{\mathrm{IPC}^2}/\sqrt{2}} under Theorem 2.
\code{ipc_rcv_test()} screens variable pairs in each half and tests the
selected columns on the other half. It uses the right tail for
\eqn{n(\hat T_1 + \hat T_2)/4} under Theorem 6. Both calibrations are
asymptotic and require the relevant assumptions of the paper. Marginal
screening can miss dependence present only in interactions.

Version 0.1.1 uses joint screening scales following the project's
scale-sensitivity investigation. The authors' original simulation code
was unavailable to confirm their exact scale convention.

Both screening engines rank descending by score and break exact ties by
ascending x and then y column index. The packed dot product sums in a
different order from the reference, so scores can differ by rounding
and the ordering of nearly tied pairs can change.
}
\value{
\code{ipc_estimate()} returns a list with \code{ipcov2}, \code{ipc2},
\code{self_x}, \code{self_y} and \code{details}.
The test functions return \code{htest} objects with statistics, p-values
and estimates. IPC-RCV also returns the split, selected variable pairs,
held-out estimates and screening diagnostics for each fold in \code{details}.
}
\references{
Zhang, Y. and Zhu, L. (2024). Projective independence tests in high
dimensions: the curses and the cures. \emph{Biometrika}, 111(3), 1013--1027.
\doi{10.1093/biomet/asad070}.
}
\examples{
set.seed(17)
x <- matrix(rnorm(240), nrow = 30)
y <- matrix(rnorm(240), nrow = 30)
y[, 1] <- x[, 1]^2 + y[, 1]
ipc_estimate(x, y)$ipc2
ipc_test(x, y)
fit <- ipc_rcv_test(x, y, s = 3, seed = 42)
fit$details$fold1$selected$pairs
}
