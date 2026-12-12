// Stage 2: V3a (Armadillo/default Rblas U.t() * V) vs
// V3b (Cache-blocked + 4x3 AVX2/FMA register-blocked GEMM + OpenMP + fused Top-s heap)
// vs V2 (V1 + parallel fill + dot4).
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
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace stage2 {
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

// Compact valid columns contiguously (aligned stride padded to multiple of 4 doubles
// for clean aligned/unrolled SIMD loads with 0-padding at tail).
struct ContiguousPacked {
  const std::size_t m;
  const std::size_t stride;
  const std::size_t padded_stride;
  std::unique_ptr<double[]> kernels;
  std::vector<int> orig_cols;
  std::size_t n_valid = 0;

  ContiguousPacked(std::size_t m_, std::size_t capacity)
    : m(m_), stride(m_ * (m_ - 1) / 2),
      padded_stride(((m_ * (m_ - 1) / 2) + 3) & ~std::size_t(3)),
      kernels(new double[padded_stride * capacity]) {
    orig_cols.reserve(capacity);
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
        double* dest = kernels.get() + static_cast<std::size_t>(idx) * padded_stride;
        if (pack_1d_column(z.colptr(j), m, scales[j], dest, theta.data(), rsum.data())) {
          for (std::size_t k = stride; k < padded_stride; ++k) dest[k] = 0.0;
          ok[idx] = 1;
        }
      }
    }

    // Compact only if any column was degenerate (rare); otherwise zero-copy!
    orig_cols.clear();
    std::size_t write_pos = 0;
    for (std::size_t idx = 0; idx < n_elig; ++idx) {
      if (ok[idx]) {
        if (write_pos != idx) {
          std::copy_n(kernels.get() + idx * padded_stride, padded_stride,
                      kernels.get() + write_pos * padded_stride);
        }
        orig_cols.push_back(static_cast<int>(elig[idx] + 1));
        ++write_pos;
      }
    }
    n_valid = write_pos;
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

#ifdef __AVX2__
inline double hsum256(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d sum = _mm_add_pd(lo, hi);
  __m128d shuf = _mm_unpackhi_pd(sum, sum);
  return _mm_cvtsd_f64(_mm_add_sd(sum, shuf));
}

// 4x3 AVX2+FMA register-blocked micro-kernel:
// Computes 4 rows of A x 3 rows of B into 12 YMM accumulators (fits 16 YMM registers!).
// Exact 4x3 = 12 dot products simultaneously -> ~3.4x less memory bandwidth vs dot4!
inline void microkernel_4x3_avx2(
    const double* a0, const double* a1, const double* a2, const double* a3,
    const double* b0, const double* b1, const double* b2,
    std::size_t k_len, double out[4][3]) {
  __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd();
  __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
  __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(), c22 = _mm256_setzero_pd();
  __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd(), c32 = _mm256_setzero_pd();

  for (std::size_t k = 0; k < k_len; k += 4) {
    __m256d vb0 = _mm256_loadu_pd(b0 + k);
    __m256d vb1 = _mm256_loadu_pd(b1 + k);
    __m256d vb2 = _mm256_loadu_pd(b2 + k);

    __m256d va = _mm256_loadu_pd(a0 + k);
    c00 = _mm256_fmadd_pd(va, vb0, c00);
    c01 = _mm256_fmadd_pd(va, vb1, c01);
    c02 = _mm256_fmadd_pd(va, vb2, c02);

    va = _mm256_loadu_pd(a1 + k);
    c10 = _mm256_fmadd_pd(va, vb0, c10);
    c11 = _mm256_fmadd_pd(va, vb1, c11);
    c12 = _mm256_fmadd_pd(va, vb2, c12);

    va = _mm256_loadu_pd(a2 + k);
    c20 = _mm256_fmadd_pd(va, vb0, c20);
    c21 = _mm256_fmadd_pd(va, vb1, c21);
    c22 = _mm256_fmadd_pd(va, vb2, c22);

    va = _mm256_loadu_pd(a3 + k);
    c30 = _mm256_fmadd_pd(va, vb0, c30);
    c31 = _mm256_fmadd_pd(va, vb1, c31);
    c32 = _mm256_fmadd_pd(va, vb2, c32);
  }
  out[0][0] = hsum256(c00); out[0][1] = hsum256(c01); out[0][2] = hsum256(c02);
  out[1][0] = hsum256(c10); out[1][1] = hsum256(c11); out[1][2] = hsum256(c12);
  out[2][0] = hsum256(c20); out[2][1] = hsum256(c21); out[2][2] = hsum256(c22);
  out[3][0] = hsum256(c30); out[3][1] = hsum256(c31); out[3][2] = hsum256(c32);
}

inline double dot_avx2(const double* a, const double* b, std::size_t k_len) {
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  std::size_t k = 0;
  for (; k + 8 <= k_len; k += 8) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), acc1);
  }
  for (; k < k_len; k += 4) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
  }
  return hsum256(_mm256_add_pd(acc0, acc1));
}
#endif

// Portable fallback 4x3 register-blocked micro-kernel
inline void microkernel_4x3_scalar(
    const double* a0, const double* a1, const double* a2, const double* a3,
    const double* b0, const double* b1, const double* b2,
    std::size_t k_len, double out[4][3]) {
  double c00=0,c01=0,c02=0, c10=0,c11=0,c12=0, c20=0,c21=0,c22=0, c30=0,c31=0,c32=0;
  for (std::size_t k = 0; k < k_len; ++k) {
    const double vb0 = b0[k], vb1 = b1[k], vb2 = b2[k];
    const double va0 = a0[k]; c00 += va0*vb0; c01 += va0*vb1; c02 += va0*vb2;
    const double va1 = a1[k]; c10 += va1*vb0; c11 += va1*vb1; c12 += va1*vb2;
    const double va2 = a2[k]; c20 += va2*vb0; c21 += va2*vb1; c22 += va2*vb2;
    const double va3 = a3[k]; c30 += va3*vb0; c31 += va3*vb1; c32 += va3*vb2;
  }
  out[0][0]=c00; out[0][1]=c01; out[0][2]=c02;
  out[1][0]=c10; out[1][1]=c11; out[1][2]=c12;
  out[2][0]=c20; out[2][1]=c21; out[2][2]=c22;
  out[3][0]=c30; out[3][1]=c31; out[3][2]=c32;
}
} // namespace stage2

// mode: "V2_dot4", "V3a_blas_gemm", "V3b_avx2_4x3"
// [[Rcpp::export]]
Rcpp::List screen_stage2_cpp(const arma::mat& x, const arma::mat& y,
                             const arma::vec& sx, const arma::vec& sy,
                             int s, int threads, std::string mode,
                             int tile_m = 32, int tile_n = 24) {
  using namespace stage2;
  const auto t_total = Clock::now();
  const std::size_t m = x.n_rows;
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

  const auto t_alloc = Clock::now();
  ContiguousPacked a(m, outer.n_cols), b(m, inner.n_cols);
  const double alloc_ms = ms_since(t_alloc);

  const auto t_fill = Clock::now();
  a.fill(outer, outer_scales, workers);
  b.fill(inner, inner_scales, workers);
  const double fill_ms = ms_since(t_fill);

  const std::size_t na = a.n_valid;
  const std::size_t nb = b.n_valid;
  const std::size_t pstride = a.padded_stride;
  const double* a_base = a.kernels.get();
  const double* b_base = b.kernels.get();

  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);
  int threads_used = 1;

  const auto t_score = Clock::now();
  if (mode == "V2_dot4") {
    const auto tasks = static_cast<std::int64_t>(na) * static_cast<std::int64_t>(nb);
#ifdef _OPENMP
    const int nthr = static_cast<int>(std::min<std::int64_t>(workers, tasks));
    #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
    {
      int w = 0;
#ifdef _OPENMP
      w = omp_get_thread_num();
      #pragma omp master
      { threads_used = omp_get_num_threads(); }
#endif
      auto& heap = heaps[w];
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (std::int64_t k = 0; k < tasks; ++k) {
        const auto row = static_cast<std::size_t>(k / nb);
        const auto col = static_cast<std::size_t>(k % nb);
        const int u = a.orig_cols[row], v = b.orig_cols[col];
        const double sc = dot4(a_base + row * pstride, b_base + col * pstride, a.stride);
        keep_best(heap, {sc, swapped ? v : u, swapped ? u : v}, s);
      }
    }
  } else if (mode == "V3a_blas_gemm") {
    // Wrap contiguous buffers as Armadillo matrices (zero copy!):
    // U is pstride x na, V is pstride x nb -> scores = U.t() * V (na x nb) via BLAS DGEMM!
    arma::mat U(const_cast<double*>(a_base), pstride, na, false, true);
    arma::mat V(const_cast<double*>(b_base), pstride, nb, false, true);
    arma::mat S = U.t() * V; // calls R's BLAS DGEMM directly
    auto& heap = heaps[0];
    for (std::size_t col = 0; col < nb; ++col) {
      const int v = b.orig_cols[col];
      const double* scol = S.colptr(col);
      for (std::size_t row = 0; row < na; ++row) {
        const int u = a.orig_cols[row];
        keep_best(heap, {scol[row], swapped ? v : u, swapped ? u : v}, s);
      }
    }
    threads_used = 1;
  } else if (mode == "V3b_avx2_4x3") {
    // Cache-blocked 2D tiles (tile_m x tile_n) distributed across OpenMP threads.
    // Inside each tile, 4x3 AVX2+FMA register micro-kernel maximizes register & L1 reuse.
    const std::size_t tm = static_cast<std::size_t>(tile_m);
    const std::size_t tn = static_cast<std::size_t>(tile_n);
    const std::size_t n_ti = (na + tm - 1) / tm;
    const std::size_t n_tj = (nb + tn - 1) / tn;
    const std::size_t n_tiles = n_ti * n_tj;
#ifdef _OPENMP
    const int nthr = static_cast<int>(std::min<std::size_t>(workers, n_tiles));
    #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
    {
      int w = 0;
#ifdef _OPENMP
      w = omp_get_thread_num();
      #pragma omp master
      { threads_used = omp_get_num_threads(); }
#endif
      auto& heap = heaps[w];
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (std::int64_t tid = 0; tid < static_cast<std::int64_t>(n_tiles); ++tid) {
        const std::size_t ti = static_cast<std::size_t>(tid) / n_tj;
        const std::size_t tj = static_cast<std::size_t>(tid) % n_tj;
        const std::size_t i0 = ti * tm, i1 = std::min(na, i0 + tm);
        const std::size_t j0 = tj * tn, j1 = std::min(nb, j0 + tn);

        std::size_t i = i0;
        for (; i + 4 <= i1; i += 4) {
          const double* a0 = a_base + (i + 0) * pstride;
          const double* a1 = a_base + (i + 1) * pstride;
          const double* a2 = a_base + (i + 2) * pstride;
          const double* a3 = a_base + (i + 3) * pstride;
          const int u0 = a.orig_cols[i + 0], u1 = a.orig_cols[i + 1];
          const int u2 = a.orig_cols[i + 2], u3 = a.orig_cols[i + 3];

          std::size_t j = j0;
          for (; j + 3 <= j1; j += 3) {
            const double* b0 = b_base + (j + 0) * pstride;
            const double* b1 = b_base + (j + 1) * pstride;
            const double* b2 = b_base + (j + 2) * pstride;
            double out[4][3];
#ifdef __AVX2__
            microkernel_4x3_avx2(a0, a1, a2, a3, b0, b1, b2, pstride, out);
#else
            microkernel_4x3_scalar(a0, a1, a2, a3, b0, b1, b2, pstride, out);
#endif
            const int vs[3] = {b.orig_cols[j], b.orig_cols[j + 1], b.orig_cols[j + 2]};
            const int us[4] = {u0, u1, u2, u3};
            for (int ri = 0; ri < 4; ++ri)
              for (int cj = 0; cj < 3; ++cj)
                keep_best(heap, {out[ri][cj], swapped ? vs[cj] : us[ri],
                                              swapped ? us[ri] : vs[cj]}, s);
          }
          for (; j < j1; ++j) {
            const double* bj = b_base + j * pstride;
            const int v = b.orig_cols[j];
            const double* as[4] = {a0, a1, a2, a3};
            const int us[4] = {u0, u1, u2, u3};
            for (int ri = 0; ri < 4; ++ri) {
#ifdef __AVX2__
              const double sc = dot_avx2(as[ri], bj, pstride);
#else
              const double sc = dot4(as[ri], bj, a.stride);
#endif
              keep_best(heap, {sc, swapped ? v : us[ri], swapped ? us[ri] : v}, s);
            }
          }
        }
        // Remaining < 4 rows
        for (; i < i1; ++i) {
          const double* ai = a_base + i * pstride;
          const int u = a.orig_cols[i];
          for (std::size_t j = j0; j < j1; ++j) {
            const double* bj = b_base + j * pstride;
            const int v = b.orig_cols[j];
#ifdef __AVX2__
            const double sc = dot_avx2(ai, bj, pstride);
#else
            const double sc = dot4(ai, bj, a.stride);
#endif
            keep_best(heap, {sc, swapped ? v : u, swapped ? u : v}, s);
          }
        }
      }
    }
  } else {
    Rcpp::stop("Unknown mode: " + mode);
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
    Rcpp::Named("total_screen_ms") = ms_since(t_total),
    Rcpp::Named("avx2_enabled") =
#ifdef __AVX2__
      true
#else
      false
#endif
  );
}
