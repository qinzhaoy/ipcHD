// Diagnostic backend for comparing explicitly different screening conventions.
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
arma::mat packed_kernels(const arma::mat& z, const arma::vec& scales, bool biased) {
  const arma::uword m = z.n_rows;
  arma::mat packed(m * (m + 1) / 2, z.n_cols);
  for (arma::uword col = 0; col < z.n_cols; ++col) {
    Rcpp::checkUserInterrupt();
    const arma::vec angle = arma::atan(z.col(col) / std::sqrt(scales[col]));
    arma::mat kernel(m, m);
    for (arma::uword i = 0; i < m; ++i)
      for (arma::uword j = 0; j < m; ++j)
        kernel(i,j) = std::abs(angle[i] - angle[j]);
    const arma::vec sums = arma::sum(kernel, 1);
    const double total = arma::accu(sums);
    for (arma::uword i = 0; i < m; ++i) {
      for (arma::uword j = 0; j < m; ++j) {
        if (biased) kernel(i,j) += -(sums[i]+sums[j])/m + total/(m*m);
        else kernel(i,j) = i == j ? 0.0 :
          kernel(i,j) - (sums[i]+sums[j])/(m-2) + total/((m-1)*(m-2));
      }
    }
    const double norm = arma::norm(kernel, "fro");
    if (!(norm > 0)) Rcpp::stop("Degenerate diagnostic kernel.");
    arma::uword index = 0;
    for (arma::uword j = 0; j < m; ++j)
      for (arma::uword i = j; i < m; ++i)
        packed(index++,col) = (i == j ? 1.0 : std::sqrt(2.0))*kernel(i,j)/norm;
  }
  return packed;
}
}

// [[Rcpp::export]]
Rcpp::DataFrame audit_screen_cpp(const arma::mat& x, const arma::mat& y,
                                 const arma::vec& sx, const arma::vec& sy,
                                 int s=6, bool biased=false, int threads=4) {
  if (x.n_rows != y.n_rows || x.n_rows < 4 || sx.n_elem != x.n_cols ||
      sy.n_elem != y.n_cols || !x.is_finite() || !y.is_finite() ||
      !sx.is_finite() || !sy.is_finite() || arma::any(sx<=0) || arma::any(sy<=0))
    Rcpp::stop("Invalid diagnostic inputs.");
  const arma::mat a = packed_kernels(x,sx,biased);
  const arma::mat b = packed_kernels(y,sy,biased);
  struct Pair { double score; int x; int y; };
  const auto count = static_cast<long long>(x.n_cols)*y.n_cols;
  if (s<1 || s>count || threads<1) Rcpp::stop("Invalid pair or thread count.");
  std::vector<Pair> pairs(count);
#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(static)
#endif
  for (long long k=0; k<count; ++k) {
    const arma::uword i=k/y.n_cols, j=k%y.n_cols;
    const double* u=a.colptr(i);
    const double* v=b.colptr(j);
    double d0=0, d1=0, d2=0, d3=0;
    arma::uword l=0;
    for (; a.n_rows-l >= 4; l+=4) {
      d0+=u[l]*v[l]; d1+=u[l+1]*v[l+1];
      d2+=u[l+2]*v[l+2]; d3+=u[l+3]*v[l+3];
    }
    for (; l<a.n_rows; ++l) d0+=u[l]*v[l];
    pairs[k]={(d0+d1)+(d2+d3),static_cast<int>(i+1),static_cast<int>(j+1)};
  }
  auto better=[](const Pair& a,const Pair& b) {
    if (a.score != b.score) return a.score>b.score;
    if (a.x != b.x) return a.x<b.x;
    return a.y<b.y;
  };
  std::partial_sort(pairs.begin(),pairs.begin()+s,pairs.end(),better);
  Rcpp::IntegerVector ix(s),iy(s);
  Rcpp::NumericVector score(s);
  for (int k=0;k<s;++k) { ix[k]=pairs[k].x; iy[k]=pairs[k].y; score[k]=pairs[k].score; }
  return Rcpp::DataFrame::create(Rcpp::Named("x")=ix,Rcpp::Named("y")=iy,
                                 Rcpp::Named("ipc2")=score);
}
