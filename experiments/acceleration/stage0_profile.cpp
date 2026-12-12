// Stage 0: Exact instrumented replica of ipcHD 0.1.1 ipc_cpp_screen_cached
// to measure fill_ms, score_ms, merge_ms, and high-res wall clock.
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace v0_prof {
using Clock = std::chrono::steady_clock;

inline double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline arma::mat angular(const arma::mat& z, double scale) {
  const double sigma = std::sqrt(scale);
  arma::mat w(z.n_rows, z.n_cols + 1);
  for (arma::uword i = 0; i < z.n_rows; ++i) {
    double m = sigma;
    for (arma::uword j = 0; j < z.n_cols; ++j) m = std::max(m, std::abs(z(i, j)));
    w(i, 0) = sigma / m;
    for (arma::uword j = 0; j < z.n_cols; ++j) w(i, j + 1) = z(i, j) / m;
    w.row(i) /= arma::norm(w.row(i), 2);
  }
  arma::mat a = w * w.t();
  for (arma::uword i = 0; i < a.n_rows; ++i) {
    a(i, i) = 0;
    for (arma::uword j = 0; j < i; ++j) {
      const double cosine = std::max(-1.0, std::min(1.0, a(i, j)));
      const double value = std::abs(cosine) > 1.0 - 1e-12
        ? 2.0 * std::atan2(arma::norm(w.row(i) - w.row(j), 2),
                           arma::norm(w.row(i) + w.row(j), 2))
        : std::acos(cosine);
      a(i, j) = value; a(j, i) = value;
    }
  }
  return a;
}

inline void center(arma::mat& a) {
  const double n = static_cast<double>(a.n_rows);
  const arma::vec sums = arma::sum(a, 1);
  const double total = arma::accu(sums) / ((n - 1) * (n - 2));
  for (arma::uword i = 0; i < a.n_rows; ++i) {
    a(i, i) = 0;
    for (arma::uword j = 0; j < i; ++j) {
      double value = a(i, j) - (sums(i) + sums(j)) / (n - 2) + total;
      a(i, j) = value; a(j, i) = value;
    }
  }
}

struct PairScore { double score; int x, y; };
struct Better {
  bool operator()(const PairScore& a, const PairScore& b) const {
    if (a.score != b.score) return a.score > b.score;
    if (a.x != b.x) return a.x < b.x;
    return a.y < b.y;
  }
};
using Heap = std::vector<PairScore>;

inline void keep_best(Heap& heap, const PairScore& pair, std::size_t limit) {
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
      arma::mat kernel = angular(z.col(j), scales[j]);
      center(kernel);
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

inline double dot4(const double* a, const double* b, std::size_t size) {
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
} // namespace v0_prof

// [[Rcpp::export]]
double now_ms() {
  using Clock = std::chrono::steady_clock;
  static const auto origin = Clock::now();
  return std::chrono::duration<double, std::milli>(Clock::now() - origin).count();
}

// [[Rcpp::export]]
Rcpp::List profile_v0_screen(const arma::mat& x, const arma::mat& y,
                             const arma::vec& sx, const arma::vec& sy,
                             int s, int threads) {
  using namespace v0_prof;
  const auto t_total = Clock::now();
  const std::size_t n = x.n_rows;
  const std::size_t stride = n * (n - 1) / 2;
  const bool swapped = x.n_cols > y.n_cols;
  const arma::mat& outer = swapped ? y : x;
  const arma::mat& inner = swapped ? x : y;
  const arma::vec& outer_scales = swapped ? sy : sx;
  const arma::vec& inner_scales = swapped ? sx : sy;

  const auto t_alloc = Clock::now();
  PackedColumns a(stride, outer.n_cols), b(stride, inner.n_cols);
  const double alloc_ms = ms_since(t_alloc);

  const auto t_fill = Clock::now();
  a.fill(outer, outer_scales, 0, outer.n_cols);
  b.fill(inner, inner_scales, 0, inner.n_cols);
  const double fill_ms = ms_since(t_fill);

  int workers = threads;
#ifdef _OPENMP
  workers = std::min(workers, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  workers = 1;
#endif
  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);

  const auto width = static_cast<std::int64_t>(b.columns.size());
  const auto tasks = static_cast<std::int64_t>(a.columns.size()) * width;
  int threads_used = 1;

  const auto t_score = Clock::now();
#ifdef _OPENMP
  const int tile_threads = static_cast<int>(std::min<std::int64_t>(workers, tasks));
  #pragma omp parallel num_threads(tile_threads) if(tile_threads > 1)
#endif
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
    #pragma omp master
    { threads_used = omp_get_num_threads(); }
#endif
    auto& heap = heaps[worker];
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t k = 0; k < tasks; ++k) {
      const auto row = static_cast<std::size_t>(k / width);
      const auto col = static_cast<std::size_t>(k % width);
      const int u = a.columns[row], v = b.columns[col];
      const double score = dot4(a.kernels.data() + row * stride,
                                b.kernels.data() + col * stride, stride);
      keep_best(heap, {score, swapped ? v : u, swapped ? u : v}, s);
    }
  }
  const double score_ms = ms_since(t_score);

  const auto t_merge = Clock::now();
  Heap best; best.reserve(s);
  for (const auto& h : heaps)
    for (const auto& p : h) keep_best(best, p, s);
  std::sort(best.begin(), best.end(), Better{});
  Rcpp::IntegerVector ix(s), iy(s);
  Rcpp::NumericVector scores(s);
  for (int k = 0; k < s; ++k) {
    ix[k] = best[k].x; iy[k] = best[k].y; scores[k] = best[k].score;
  }
  Rcpp::DataFrame pairs = Rcpp::DataFrame::create(
    Rcpp::Named("x") = ix, Rcpp::Named("y") = iy, Rcpp::Named("ipc2") = scores);
  const double merge_ms = ms_since(t_merge);
  const double total_screen_ms = ms_since(t_total);

  return Rcpp::List::create(
    Rcpp::Named("pairs") = pairs,
    Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("alloc_ms") = alloc_ms,
    Rcpp::Named("fill_ms") = fill_ms,
    Rcpp::Named("score_ms") = score_ms,
    Rcpp::Named("merge_ms") = merge_ms,
    Rcpp::Named("total_screen_ms") = total_screen_ms);
}
