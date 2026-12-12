// Stage 1: V1 (1D atan kernel + in-place packed U-centering + uninitialized buffer)
// and V2 (V1 + OpenMP parallel fill).
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace stage1 {
using Clock = std::chrono::steady_clock;
inline double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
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

// Compute 1D U-centered normalized strict-lower-triangle kernel directly into dest[0..stride-1].
// Exact identity: acos((sigma^2 + z_i*z_j)/sqrt((sigma^2+z_i^2)(sigma^2+z_j^2)))
//                 = |atan(z_i/sigma) - atan(z_j/sigma)|.
// Returns true if kernel has strictly positive Frobenius norm.
inline bool pack_1d_column(const double* col_ptr, std::size_t m, double scale,
                           double* dest, double* theta_buf, double* rsum_buf) {
  const double inv_sigma = 1.0 / std::sqrt(scale);
  for (std::size_t i = 0; i < m; ++i) {
    theta_buf[i] = std::atan(col_ptr[i] * inv_sigma);
    rsum_buf[i] = 0.0;
  }
  std::size_t idx = 0;
  for (std::size_t c = 0; c < m; ++c) {
    const double tc = theta_buf[c];
    double rc = rsum_buf[c];
    for (std::size_t r = c + 1; r < m; ++r) {
      const double d = std::abs(theta_buf[r] - tc);
      dest[idx++] = d;
      rc += d;
      rsum_buf[r] += d;
    }
    rsum_buf[c] = rc;
  }
  double total_sum = 0.0;
  for (std::size_t i = 0; i < m; ++i) total_sum += rsum_buf[i];
  const double dm = static_cast<double>(m);
  const double inv_m2 = 1.0 / (dm - 2.0);
  const double total = total_sum / ((dm - 1.0) * (dm - 2.0));

  // Center in place and accumulate half Frobenius norm squared (sum_{r > c} v^2).
  // Note: full ||A_tilde||_F = sqrt(2 * half_ss), so sqrt(2) / ||A_tilde||_F = 1 / sqrt(half_ss).
  double half_ss = 0.0;
  idx = 0;
  for (std::size_t c = 0; c < m; ++c) {
    const double shift_c = rsum_buf[c] * inv_m2 - total;
    for (std::size_t r = c + 1; r < m; ++r) {
      const double v = dest[idx] - shift_c - rsum_buf[r] * inv_m2;
      dest[idx] = v;
      half_ss += v * v;
      ++idx;
    }
  }
  if (!(half_ss > 0.0) || !std::isfinite(half_ss)) return false;
  const double inv_norm = 1.0 / std::sqrt(half_ss);
  const std::size_t stride = m * (m - 1) / 2;
  for (std::size_t k = 0; k < stride; ++k) dest[k] *= inv_norm;
  return true;
}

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

struct FastPacked {
  const std::size_t m;
  const std::size_t stride;
  std::unique_ptr<double[]> kernels; // uninitialized raw buffer!
  std::vector<int> orig_cols;        // 1-based original column index
  std::vector<std::size_t> slots;    // slot offset in kernels for each valid column

  FastPacked(std::size_t m_, std::size_t capacity)
    : m(m_), stride(m_ * (m_ - 1) / 2),
      kernels(new double[stride * capacity]) {
    orig_cols.reserve(capacity);
    slots.reserve(capacity);
  }

  void fill(const arma::mat& z, const arma::vec& scales, int fill_threads) {
    const std::size_t p = z.n_cols;
    std::vector<std::size_t> elig;
    elig.reserve(p);
    for (std::size_t j = 0; j < p; ++j)
      if (std::isfinite(scales[j])) elig.push_back(j);

    const std::size_t n_elig = elig.size();
    std::vector<unsigned char> ok(n_elig, 0);

#ifdef _OPENMP
    const int nthr = std::min<int>(fill_threads, static_cast<int>(n_elig));
    #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
    {
      std::vector<double> theta(m), rsum(m);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(n_elig); ++idx) {
        const std::size_t j = elig[idx];
        double* dest = kernels.get() + static_cast<std::size_t>(idx) * stride;
        if (pack_1d_column(z.colptr(j), m, scales[j], dest, theta.data(), rsum.data())) {
          ok[idx] = 1;
        }
      }
    }

    orig_cols.clear();
    slots.clear();
    for (std::size_t idx = 0; idx < n_elig; ++idx) {
      if (ok[idx]) {
        orig_cols.push_back(static_cast<int>(elig[idx] + 1));
        slots.push_back(idx);
      }
    }
  }
};
} // namespace stage1

// [[Rcpp::export]]
Rcpp::List screen_atan_cpp(const arma::mat& x, const arma::mat& y,
                           const arma::vec& sx, const arma::vec& sy,
                           int s, int threads, bool parallel_fill) {
  using namespace stage1;
  const auto t_total = Clock::now();
  const std::size_t m = x.n_rows;
  const std::size_t stride = m * (m - 1) / 2;
  const bool swapped = x.n_cols > y.n_cols;
  const arma::mat& outer = swapped ? y : x;
  const arma::mat& inner = swapped ? x : y;
  const arma::vec& outer_scales = swapped ? sy : sx;
  const arma::vec& inner_scales = swapped ? sx : sy;

  int workers = threads;
#ifdef _OPENMP
  workers = std::min(workers, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  workers = 1;
#endif
  const int fill_threads = parallel_fill ? workers : 1;

  const auto t_alloc = Clock::now();
  FastPacked a(m, outer.n_cols), b(m, inner.n_cols);
  const double alloc_ms = ms_since(t_alloc);

  const auto t_fill = Clock::now();
  a.fill(outer, outer_scales, fill_threads);
  b.fill(inner, inner_scales, fill_threads);
  const double fill_ms = ms_since(t_fill);

  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);

  const auto width = static_cast<std::int64_t>(b.orig_cols.size());
  const auto tasks = static_cast<std::int64_t>(a.orig_cols.size()) * width;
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
    const double* a_base = a.kernels.get();
    const double* b_base = b.kernels.get();
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t k = 0; k < tasks; ++k) {
      const auto row = static_cast<std::size_t>(k / width);
      const auto col = static_cast<std::size_t>(k % width);
      const int u = a.orig_cols[row], v = b.orig_cols[col];
      const double score = dot4(a_base + a.slots[row] * stride,
                                b_base + b.slots[col] * stride, stride);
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

  return Rcpp::List::create(
    Rcpp::Named("pairs") = pairs,
    Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("alloc_ms") = alloc_ms,
    Rcpp::Named("fill_ms") = fill_ms,
    Rcpp::Named("score_ms") = score_ms,
    Rcpp::Named("merge_ms") = merge_ms,
    Rcpp::Named("total_screen_ms") = ms_since(t_total));
}
