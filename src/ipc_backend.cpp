// Angular kernels, IPC estimation, and reference and cached screening.
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp14)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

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

//构造角度矩阵，可选中心化
// [[Rcpp::export]]
arma::mat ipc_cpp_kernel(const arma::mat& z,double sigma2,bool centered=false) {
  arma::mat a=ipc_detail::angular(z,sigma2);
  if (centered) ipc_detail::center(a);
  return a;
}

//计算两个随机向量样本的IPC
// [[Rcpp::export]]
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

struct PairScore { double score; int x,y; };
struct Better {
  bool operator()(const PairScore& a,const PairScore& b) const {
    if (a.score!=b.score) return a.score>b.score;
    if (a.x!=b.x) return a.x<b.x;
    return a.y<b.y;
  }
};

// Original serial screening kept for numerical and timing comparisons.
// [[Rcpp::export]]
Rcpp::DataFrame ipc_cpp_screen_reference(const arma::mat& x,const arma::mat& y,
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

namespace {
using Heap = std::vector<PairScore>;

void keep_best(Heap& heap, const PairScore& pair, std::size_t limit) {
  const Better better;
  if (heap.size() < limit) {
    heap.push_back(pair);
    std::push_heap(heap.begin(), heap.end(), better);
  } else if (better(pair, heap.front())) {
    std::pop_heap(heap.begin(), heap.end(), better);
    heap.back() = pair;
    std::push_heap(heap.begin(), heap.end(), better);
  }
}

// A symmetric zero-diagonal kernel needs only its strict lower triangle.
// Multiplying by sqrt(2) accounts for the reflected elements in the dot product.
struct PackedColumns {
  const std::size_t stride;
  std::vector<double> kernels;
  std::vector<int> columns;

  PackedColumns(std::size_t stride, std::size_t capacity)
    : stride(stride), kernels(stride * capacity) {
    columns.reserve(capacity);
  }

  void fill(const arma::mat& z, const arma::vec& scales,
            arma::uword begin, arma::uword end) {
    columns.clear();
    for (arma::uword j = begin; j < end; ++j) {
      if (!std::isfinite(scales[j])) continue;
      const arma::mat kernel = ipc_detail::centered(z.col(j), scales[j]);
      const double norm = arma::norm(kernel, "fro");
      if (!(norm > 0)) continue;
      double* dest = kernels.data() + columns.size() * stride;
      for (arma::uword col = 0; col < kernel.n_cols; ++col)
        for (arma::uword row = col + 1; row < kernel.n_rows; ++row)
          *dest++ = (kernel(row, col) / norm) * std::sqrt(2.0);
      columns.push_back(static_cast<int>(j + 1));
    }
  }
};

double dot(const double* a, const double* b, std::size_t size) {
  // Independent accumulators keep the loop fast and fix summation order across threads.
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  std::size_t i = 0;
  for (; size - i >= 4; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < size; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

Rcpp::DataFrame as_pairs(Heap& heap, int s) {
  if (heap.size() < static_cast<std::size_t>(s))
    Rcpp::stop("Fewer than s eligible variable pairs; reduce s or inspect constant columns.");
  std::sort(heap.begin(), heap.end(), Better{});
  Rcpp::IntegerVector x(s), y(s);
  Rcpp::NumericVector scores(s);
  for (int k = 0; k < s; ++k) {
    x[k] = heap[k].x;
    y[k] = heap[k].y;
    scores[k] = heap[k].score;
  }
  return Rcpp::DataFrame::create(Rcpp::Named("x") = x, Rcpp::Named("y") = y,
                                Rcpp::Named("ipc2") = scores);
}

int max_workers(int requested) {
#ifdef _OPENMP
  return std::min(requested, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  return 1;
#endif
}
}

// [[Rcpp::export]]
Rcpp::List ipc_cpp_screen_cached(const arma::mat& x, const arma::mat& y,
                                 const arma::vec& sx, const arma::vec& sy,
                                 int s, double budget_bytes, int threads) {
  const std::size_t n = x.n_rows;
  const std::size_t stride = n * (n - 1) / 2;
  const auto pair_count = static_cast<std::int64_t>(x.n_cols) * y.n_cols;
  int workers = static_cast<int>(std::min<std::int64_t>(max_workers(threads), pair_count));
  const double heap_bytes = static_cast<double>(s) * sizeof(PairScore);
  const double column_bytes = static_cast<double>(stride) * sizeof(double) + sizeof(int);
  while (workers > 1 && (workers + 1.0) * heap_bytes + 2 * column_bytes > budget_bytes)
    workers /= 2;
  const double slots = (budget_bytes - (workers + 1.0) * heap_bytes) / column_bytes;
  if (slots < 2) {
    return Rcpp::List::create(
      Rcpp::Named("pairs") = ipc_cpp_screen_reference(x, y, sx, sy, s),
      Rcpp::Named("engine") = "reference", Rcpp::Named("threads_used") = 1,
      Rcpp::Named("extra_memory_mb") = 0.0);
  }

  const bool swapped = x.n_cols > y.n_cols;
  const arma::mat& outer = swapped ? y : x;
  const arma::mat& inner = swapped ? x : y;
  const arma::vec& outer_scales = swapped ? sy : sx;
  const arma::vec& inner_scales = swapped ? sx : sy;
  const double total = static_cast<double>(outer.n_cols) + inner.n_cols;
  const auto capacity = static_cast<std::uint64_t>(std::min(total, slots));
  const auto outer_cap = static_cast<arma::uword>(
    std::min<std::uint64_t>(outer.n_cols, capacity / 2));
  const auto inner_cap = static_cast<arma::uword>(
    std::min<std::uint64_t>(inner.n_cols, capacity - outer_cap));

  PackedColumns a(stride, outer_cap), b(stride, inner_cap);
  std::vector<Heap> heaps(workers);
  for (auto& heap : heaps) heap.reserve(s);
  int threads_used = 1;
  for (arma::uword i = 0; i < outer.n_cols; i += outer_cap) {
    Rcpp::checkUserInterrupt();
    a.fill(outer, outer_scales, i, i + std::min(outer_cap, outer.n_cols - i));
    if (a.columns.empty()) continue;
    for (arma::uword j = 0; j < inner.n_cols; j += inner_cap) {
      Rcpp::checkUserInterrupt();
      b.fill(inner, inner_scales, j, j + std::min(inner_cap, inner.n_cols - j));
      const auto width = static_cast<std::int64_t>(b.columns.size());
      const auto tasks = static_cast<std::int64_t>(a.columns.size()) * width;
      if (tasks == 0) continue;
#ifdef _OPENMP
      const auto tile_threads = static_cast<int>(std::min<std::int64_t>(workers, tasks));
      #pragma omp parallel num_threads(tile_threads) if(tile_threads > 1)
#endif
      {
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
        #pragma omp master
        {
          threads_used = std::max(threads_used, omp_get_num_threads());
        }
#endif
        auto& heap = heaps[worker];
        // This region uses only C++ buffers and thread-local heaps.
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (std::int64_t k = 0; k < tasks; ++k) {
          const auto row = static_cast<std::size_t>(k / width);
          const auto col = static_cast<std::size_t>(k % width);
          const int u = a.columns[row], v = b.columns[col];
          const double score = dot(a.kernels.data() + row * stride,
                                   b.kernels.data() + col * stride, stride);
          keep_best(heap, {score, swapped ? v : u, swapped ? u : v}, s);
        }
      }
    }
  }
  Heap best;
  best.reserve(s);
  for (const auto& heap : heaps)
    for (const auto& pair : heap) keep_best(best, pair, s);
  Rcpp::checkUserInterrupt();
  const double extra_bytes = (static_cast<double>(outer_cap) + inner_cap) * column_bytes
    + (workers + 1.0) * heap_bytes;
  return Rcpp::List::create(
    Rcpp::Named("pairs") = as_pairs(best, s),
    Rcpp::Named("engine") = "cached", Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("extra_memory_mb") = extra_bytes / (1024 * 1024));
}
