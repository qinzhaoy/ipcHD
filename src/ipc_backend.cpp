// Serial numerical backend for the three standalone IPC functions.
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp14)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <limits>

//建立命名空间，里面放置内部计算函数
namespace ipc_detail {
//检查输入是否合法
inline void check(const arma::mat& z, double scale) {
  if (z.n_rows < 4 || z.n_cols < 1 || !z.is_finite())
    Rcpp::stop("Expected a finite matrix with at least four rows.");
  if (!std::isfinite(scale) || scale <= 0)
    Rcpp::stop("sigma2 must be finite and strictly positive.");
}
//构造角度矩阵
inline arma::mat angular(const arma::mat& z, double scale) {
  check(z, scale);
  const double sigma=std::sqrt(scale);
  arma::mat w(z.n_rows,z.n_cols+1);
  for (arma::uword i=0;i<z.n_rows;++i) {
    if (i % 256 == 0) Rcpp::checkUserInterrupt();
    double m=sigma;
    for (arma::uword j=0;j<z.n_cols;++j) m=std::max(m,std::abs(z(i,j)));
    w(i,0)=sigma/m;
    for (arma::uword j=0;j<z.n_cols;++j) w(i,j+1)=z(i,j)/m;
    w.row(i)/=arma::norm(w.row(i),2);
  }
  arma::mat a=w*w.t();
  for (arma::uword i=0;i<a.n_rows;++i) {
    if (i % 128 == 0) Rcpp::checkUserInterrupt();
    a(i,i)=0;
    for (arma::uword j=0;j<i;++j) {
      const double cosine=std::max(-1.0,std::min(1.0,a(i,j)));
      // Near endpoints acos magnifies roundoff. Unit-vector half-angle form
      // preserves exact repeated observations and resolves very small angles.
      const double value=std::abs(cosine)>1.0-1e-12
        ? 2.0*std::atan2(arma::norm(w.row(i)-w.row(j),2),
                         arma::norm(w.row(i)+w.row(j),2))
        : std::acos(cosine);
      a(i,j)=value;a(j,i)=value;
    }
  }
  return a;
}
inline void center(arma::mat& a) {
  const double n=static_cast<double>(a.n_rows);
  const arma::vec sums=arma::sum(a,1);
  const double total=arma::accu(sums)/((n-1)*(n-2));
  for (arma::uword i=0;i<a.n_rows;++i) {
    a(i,i)=0;
    for (arma::uword j=0;j<i;++j) {
      double value=a(i,j)-(sums(i)+sums(j))/(n-2)+total;
      a(i,j)=value;a(j,i)=value;
    }
  }
}
inline arma::mat centered(const arma::mat& z,double scale) {
  arma::mat a=angular(z,scale);center(a);return a;
}
inline double norm(const arma::mat& a) {
  const double result=arma::norm(a,"fro");
  if (!std::isfinite(result) || result <= 0)
    Rcpp::stop("Normalized IPC is undefined: a centered kernel has zero norm.");
  return result;
}
inline double correlation(const arma::mat& a,const arma::mat& b,double na,double nb) {
  // Divide by norms before multiplication to avoid denominator underflow.
  long double result=0;
  for (arma::uword k=0;k<a.n_elem;++k)
    result+=static_cast<long double>(a[k]/na)*(b[k]/nb);
  return static_cast<double>(result);
}
}

// [[Rcpp::export]]
//构造角度矩阵，可选中心化
arma::mat ipc_cpp_kernel(const arma::mat& z,double sigma2,bool centered=false) {
  arma::mat a=ipc_detail::angular(z,sigma2);
  if (centered) ipc_detail::center(a);
  return a;
}

// [[Rcpp::export]]
//计算两个随机向量样本的IPC
Rcpp::List ipc_cpp_estimate(const arma::mat& x,const arma::mat& y,
                           double sigma2_x,double sigma2_y) {
  if (x.n_rows!=y.n_rows) Rcpp::stop("x and y must have the same number of rows.");
  arma::mat a=ipc_detail::centered(x,sigma2_x);
  arma::mat b=ipc_detail::centered(y,sigma2_y);
  double na=ipc_detail::norm(a),nb=ipc_detail::norm(b);
  const double n=static_cast<double>(x.n_rows),den=n*(n-3);
  return Rcpp::List::create(
    Rcpp::Named("ipcov2")=arma::accu(a % b)/den,
    Rcpp::Named("ipc2")=ipc_detail::correlation(a,b,na,nb),
    Rcpp::Named("self_x")=na*na/den,
    Rcpp::Named("self_y")=nb*nb/den);
}

#include <queue>
#include <vector>
struct PairScore { double score; int x,y; };
struct Better {
  bool operator()(const PairScore& a,const PairScore& b) const {
    if (a.score!=b.score) return a.score>b.score;
    if (a.x!=b.x) return a.x<b.x;
    return a.y<b.y;
  }
};

// [[Rcpp::export]]
//在量子变量将筛选IPC最大的前s对
Rcpp::DataFrame ipc_cpp_screen(const arma::mat& x,const arma::mat& y,
                              const arma::vec& sx,const arma::vec& sy,int s) {
  if (x.n_rows!=y.n_rows || sx.n_elem!=x.n_cols || sy.n_elem!=y.n_cols || s<1)
    Rcpp::stop("Invalid screening dimensions or selection count.");
  if (!x.is_finite() || !y.is_finite() || x.n_rows<4)
    Rcpp::stop("Screening requires finite data and at least four rows.");
  std::priority_queue<PairScore,std::vector<PairScore>,Better> heap;
  Better better;
  for (arma::uword i=0;i<x.n_cols;++i) {
    Rcpp::checkUserInterrupt();
    if (!std::isfinite(sx[i])) continue; // R marks constant columns ineligible.
    arma::mat a=ipc_detail::centered(x.col(i),sx[i]);
    double na=arma::norm(a,"fro");
    if (!(na>0)) continue;
    for (arma::uword j=0;j<y.n_cols;++j) {
      Rcpp::checkUserInterrupt();
      if (!std::isfinite(sy[j])) continue;
      arma::mat b=ipc_detail::centered(y.col(j),sy[j]);
      double nb=arma::norm(b,"fro");
      if (!(nb>0)) continue;
      PairScore candidate{ipc_detail::correlation(a,b,na,nb),
                          static_cast<int>(i+1),static_cast<int>(j+1)};
      if (static_cast<int>(heap.size())<s) heap.push(candidate);
      else if (better(candidate,heap.top())) { heap.pop();heap.push(candidate); }
    }
  }
  if (static_cast<int>(heap.size())<s)
    Rcpp::stop("Fewer than s eligible variable pairs; reduce s or inspect constant columns.");
  std::vector<PairScore> selected;
  while (!heap.empty()) {selected.push_back(heap.top());heap.pop();}
  std::sort(selected.begin(),selected.end(),better);
  Rcpp::IntegerVector ix(s),iy(s);Rcpp::NumericVector scores(s);
  for (int k=0;k<s;++k) {
    ix[k]=selected[k].x;iy[k]=selected[k].y;scores[k]=selected[k].score;
  }
  return Rcpp::DataFrame::create(Rcpp::Named("x")=ix,Rcpp::Named("y")=iy,
                                Rcpp::Named("ipc2")=scores);
}
