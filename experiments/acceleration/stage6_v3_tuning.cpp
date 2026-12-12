// Stage 6: Deep study of V3 matrix-multiplication screening:
// - Portability: scalar 4x3 (-O2 / -O3) vs AVX2 4x3 vs AVX2 4x3 K-blocked (Bk=256, 512)
//   vs AVX2 6x2 K-blocked
// - Full thread scaling: t in {1, 2, 4, 8, 12, 16}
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

namespace stage6 {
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

struct Packed {
  const std::size_t m, stride, pstride;
  std::unique_ptr<double[]> kernels;
  std::vector<int> orig_cols;
  std::size_t n_valid = 0;

  Packed(std::size_t m_, std::size_t cap)
    : m(m_), stride(m_ * (m_ - 1) / 2),
      pstride(((m_ * (m_ - 1) / 2) + 3) & ~std::size_t(3)),
      kernels(new double[pstride * cap]) {
    orig_cols.reserve(cap);
  }

  void fill(const arma::mat& z, const arma::vec& scales, int threads) {
    const std::size_t p = z.n_cols;
    std::vector<std::size_t> elig; elig.reserve(p);
    for (std::size_t j = 0; j < p; ++j) if (std::isfinite(scales[j])) elig.push_back(j);
    const std::size_t ne = elig.size();
    std::vector<unsigned char> ok(ne, 0);
#ifdef _OPENMP
    const int nthr = std::min<int>(threads, static_cast<int>(ne));
    #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
    {
      std::vector<double> theta(m), rsum(m);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(ne); ++idx) {
        const std::size_t j = elig[idx];
        double* dst = kernels.get() + static_cast<std::size_t>(idx) * pstride;
        if (pack_1d_column(z.colptr(j), m, scales[j], dst, theta.data(), rsum.data())) {
          for (std::size_t k = stride; k < pstride; ++k) dst[k] = 0.0;
          ok[idx] = 1;
        }
      }
    }
    orig_cols.clear();
    std::size_t w = 0;
    for (std::size_t idx = 0; idx < ne; ++idx) {
      if (ok[idx]) {
        if (w != idx)
          std::copy_n(kernels.get() + idx * pstride, pstride, kernels.get() + w * pstride);
        orig_cols.push_back(static_cast<int>(elig[idx] + 1));
        ++w;
      }
    }
    n_valid = w;
  }
};

#ifdef __AVX2__
inline double hsum256(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d sum = _mm_add_pd(lo, hi);
  __m128d shuf = _mm_unpackhi_pd(sum, sum);
  return _mm_cvtsd_f64(_mm_add_sd(sum, shuf));
}

inline void add_4x3_avx2(
    const double* a0, const double* a1, const double* a2, const double* a3,
    const double* b0, const double* b1, const double* b2,
    std::size_t k0, std::size_t k1, double out[4][3]) {
  __m256d c00=_mm256_setzero_pd(), c01=_mm256_setzero_pd(), c02=_mm256_setzero_pd();
  __m256d c10=_mm256_setzero_pd(), c11=_mm256_setzero_pd(), c12=_mm256_setzero_pd();
  __m256d c20=_mm256_setzero_pd(), c21=_mm256_setzero_pd(), c22=_mm256_setzero_pd();
  __m256d c30=_mm256_setzero_pd(), c31=_mm256_setzero_pd(), c32=_mm256_setzero_pd();
  for (std::size_t k = k0; k < k1; k += 4) {
    __m256d vb0 = _mm256_loadu_pd(b0 + k);
    __m256d vb1 = _mm256_loadu_pd(b1 + k);
    __m256d vb2 = _mm256_loadu_pd(b2 + k);
    __m256d va = _mm256_loadu_pd(a0 + k);
    c00=_mm256_fmadd_pd(va,vb0,c00); c01=_mm256_fmadd_pd(va,vb1,c01); c02=_mm256_fmadd_pd(va,vb2,c02);
    va = _mm256_loadu_pd(a1 + k);
    c10=_mm256_fmadd_pd(va,vb0,c10); c11=_mm256_fmadd_pd(va,vb1,c11); c12=_mm256_fmadd_pd(va,vb2,c12);
    va = _mm256_loadu_pd(a2 + k);
    c20=_mm256_fmadd_pd(va,vb0,c20); c21=_mm256_fmadd_pd(va,vb1,c21); c22=_mm256_fmadd_pd(va,vb2,c22);
    va = _mm256_loadu_pd(a3 + k);
    c30=_mm256_fmadd_pd(va,vb0,c30); c31=_mm256_fmadd_pd(va,vb1,c31); c32=_mm256_fmadd_pd(va,vb2,c32);
  }
  out[0][0]+=hsum256(c00); out[0][1]+=hsum256(c01); out[0][2]+=hsum256(c02);
  out[1][0]+=hsum256(c10); out[1][1]+=hsum256(c11); out[1][2]+=hsum256(c12);
  out[2][0]+=hsum256(c20); out[2][1]+=hsum256(c21); out[2][2]+=hsum256(c22);
  out[3][0]+=hsum256(c30); out[3][1]+=hsum256(c31); out[3][2]+=hsum256(c32);
}

inline void add_6x2_avx2(
    const double* a0, const double* a1, const double* a2,
    const double* a3, const double* a4, const double* a5,
    const double* b0, const double* b1,
    std::size_t k0, std::size_t k1, double out[6][2]) {
  __m256d c00=_mm256_setzero_pd(), c01=_mm256_setzero_pd();
  __m256d c10=_mm256_setzero_pd(), c11=_mm256_setzero_pd();
  __m256d c20=_mm256_setzero_pd(), c21=_mm256_setzero_pd();
  __m256d c30=_mm256_setzero_pd(), c31=_mm256_setzero_pd();
  __m256d c40=_mm256_setzero_pd(), c41=_mm256_setzero_pd();
  __m256d c50=_mm256_setzero_pd(), c51=_mm256_setzero_pd();
  for (std::size_t k = k0; k < k1; k += 4) {
    __m256d vb0 = _mm256_loadu_pd(b0 + k);
    __m256d vb1 = _mm256_loadu_pd(b1 + k);
    __m256d va = _mm256_loadu_pd(a0 + k);
    c00=_mm256_fmadd_pd(va,vb0,c00); c01=_mm256_fmadd_pd(va,vb1,c01);
    va = _mm256_loadu_pd(a1 + k);
    c10=_mm256_fmadd_pd(va,vb0,c10); c11=_mm256_fmadd_pd(va,vb1,c11);
    va = _mm256_loadu_pd(a2 + k);
    c20=_mm256_fmadd_pd(va,vb0,c20); c21=_mm256_fmadd_pd(va,vb1,c21);
    va = _mm256_loadu_pd(a3 + k);
    c30=_mm256_fmadd_pd(va,vb0,c30); c31=_mm256_fmadd_pd(va,vb1,c31);
    va = _mm256_loadu_pd(a4 + k);
    c40=_mm256_fmadd_pd(va,vb0,c40); c41=_mm256_fmadd_pd(va,vb1,c41);
    va = _mm256_loadu_pd(a5 + k);
    c50=_mm256_fmadd_pd(va,vb0,c50); c51=_mm256_fmadd_pd(va,vb1,c51);
  }
  out[0][0]+=hsum256(c00); out[0][1]+=hsum256(c01);
  out[1][0]+=hsum256(c10); out[1][1]+=hsum256(c11);
  out[2][0]+=hsum256(c20); out[2][1]+=hsum256(c21);
  out[3][0]+=hsum256(c30); out[3][1]+=hsum256(c31);
  out[4][0]+=hsum256(c40); out[4][1]+=hsum256(c41);
  out[5][0]+=hsum256(c50); out[5][1]+=hsum256(c51);
}

inline double dot_fast(const double* a, const double* b, std::size_t k0, std::size_t k1) {
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  std::size_t k = k0;
  for (; k + 8 <= k1; k += 8) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), acc1);
  }
  for (; k < k1; k += 4)
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
  return hsum256(_mm256_add_pd(acc0, acc1));
}
#endif

// Portable scalar 4x3 micro-kernel (works on ANY CPU / -O2 / -O3 without AVX2 intrinsics!)
inline void add_4x3_scalar(
    const double* a0, const double* a1, const double* a2, const double* a3,
    const double* b0, const double* b1, const double* b2,
    std::size_t k0, std::size_t k1, double out[4][3]) {
  double c00=0,c01=0,c02=0, c10=0,c11=0,c12=0, c20=0,c21=0,c22=0, c30=0,c31=0,c32=0;
  for (std::size_t k = k0; k < k1; ++k) {
    const double vb0 = b0[k], vb1 = b1[k], vb2 = b2[k];
    const double va0 = a0[k]; c00 += va0*vb0; c01 += va0*vb1; c02 += va0*vb2;
    const double va1 = a1[k]; c10 += va1*vb0; c11 += va1*vb1; c12 += va1*vb2;
    const double va2 = a2[k]; c20 += va2*vb0; c21 += va2*vb1; c22 += va2*vb2;
    const double va3 = a3[k]; c30 += va3*vb0; c31 += va3*vb1; c32 += va3*vb2;
  }
  out[0][0]+=c00; out[0][1]+=c01; out[0][2]+=c02;
  out[1][0]+=c10; out[1][1]+=c11; out[1][2]+=c12;
  out[2][0]+=c20; out[2][1]+=c21; out[2][2]+=c22;
  out[3][0]+=c30; out[3][1]+=c31; out[3][2]+=c32;
}

inline double dot_scalar(const double* a, const double* b, std::size_t k0, std::size_t k1) {
  double s0=0,s1=0,s2=0,s3=0;
  std::size_t k = k0;
  for (; k + 4 <= k1; k += 4) {
    s0 += a[k]*b[k]; s1 += a[k+1]*b[k+1]; s2 += a[k+2]*b[k+2]; s3 += a[k+3]*b[k+3];
  }
  for (; k < k1; ++k) s0 += a[k]*b[k];
  return (s0 + s1) + (s2 + s3);
}
} // namespace stage6

// kernel_mode: "scalar_4x3", "avx2_4x3", "avx2_6x2"
// bk: 0 means full stride (no K-blocking); otherwise K-block size (multiple of 4, e.g. 256, 512)
// [[Rcpp::export]]
Rcpp::List screen_stage6_cpp(const arma::mat& x, const arma::mat& y,
                             const arma::vec& sx, const arma::vec& sy,
                             int s, int threads, std::string kernel_mode,
                             int bk = 0, int tile_m = 32, int tile_n = 24) {
  using namespace stage6;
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

  Packed a(m, outer.n_cols), b(m, inner.n_cols);
  const auto t_fill = Clock::now();
  a.fill(outer, outer_scales, workers);
  b.fill(inner, inner_scales, workers);
  const double fill_ms = ms_since(t_fill);

  const std::size_t na = a.n_valid, nb = b.n_valid, pstride = a.pstride;
  const double* a_base = a.kernels.get();
  const double* b_base = b.kernels.get();
  const std::size_t tm = static_cast<std::size_t>(tile_m);
  const std::size_t tn = static_cast<std::size_t>(tile_n);
  const std::size_t step_k = (bk <= 0) ? pstride : static_cast<std::size_t>((bk + 3) & ~3);

  const std::size_t n_ti = (na + tm - 1) / tm;
  const std::size_t n_tj = (nb + tn - 1) / tn;
  const std::size_t n_tiles = n_ti * n_tj;

  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);
  int threads_used = 1;

  const auto t_score = Clock::now();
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
    // Tile score buffer (tm x tn doubles, ~6 KB, stays in L1!)
    std::vector<double> tile_buf(tm * tn);

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (std::int64_t tid = 0; tid < static_cast<std::int64_t>(n_tiles); ++tid) {
      const std::size_t ti = static_cast<std::size_t>(tid) / n_tj;
      const std::size_t tj = static_cast<std::size_t>(tid) % n_tj;
      const std::size_t i0 = ti * tm, i1 = std::min(na, i0 + tm);
      const std::size_t j0 = tj * tn, j1 = std::min(nb, j0 + tn);
      const std::size_t rm = i1 - i0, rn = j1 - j0;
      std::fill_n(tile_buf.data(), rm * rn, 0.0);

      for (std::size_t k0 = 0; k0 < pstride; k0 += step_k) {
        const std::size_t k1 = std::min(pstride, k0 + step_k);

        if (kernel_mode == "avx2_6x2") {
          std::size_t r = 0;
          for (; r + 6 <= rm; r += 6) {
            const double* a0 = a_base + (i0 + r + 0) * pstride;
            const double* a1 = a_base + (i0 + r + 1) * pstride;
            const double* a2 = a_base + (i0 + r + 2) * pstride;
            const double* a3 = a_base + (i0 + r + 3) * pstride;
            const double* a4 = a_base + (i0 + r + 4) * pstride;
            const double* a5 = a_base + (i0 + r + 5) * pstride;
            std::size_t c = 0;
            for (; c + 2 <= rn; c += 2) {
              double out[6][2] = {{0}};
#ifdef __AVX2__
              add_6x2_avx2(a0,a1,a2,a3,a4,a5,
                           b_base+(j0+c)*pstride, b_base+(j0+c+1)*pstride, k0, k1, out);
#else
              for (int rr=0;rr<6;++rr)
                for (int cc=0;cc<2;++cc)
                  out[rr][cc]=dot_scalar(a_base+(i0+r+rr)*pstride, b_base+(j0+c+cc)*pstride, k0, k1);
#endif
              for (int rr = 0; rr < 6; ++rr) {
                tile_buf[(r + rr) * rn + c]     += out[rr][0];
                tile_buf[(r + rr) * rn + c + 1] += out[rr][1];
              }
            }
            for (; c < rn; ++c) {
              const double* bc = b_base + (j0 + c) * pstride;
              for (int rr = 0; rr < 6; ++rr) {
#ifdef __AVX2__
                tile_buf[(r + rr) * rn + c] += dot_fast(a_base + (i0 + r + rr) * pstride, bc, k0, k1);
#else
                tile_buf[(r + rr) * rn + c] += dot_scalar(a_base + (i0 + r + rr) * pstride, bc, k0, k1);
#endif
              }
            }
          }
          for (; r < rm; ++r) {
            const double* ar = a_base + (i0 + r) * pstride;
            for (std::size_t c = 0; c < rn; ++c) {
#ifdef __AVX2__
              tile_buf[r * rn + c] += dot_fast(ar, b_base + (j0 + c) * pstride, k0, k1);
#else
              tile_buf[r * rn + c] += dot_scalar(ar, b_base + (j0 + c) * pstride, k0, k1);
#endif
            }
          }
        } else {
          // 4x3 micro-kernel (either AVX2 or portable scalar)
          const bool use_avx = (kernel_mode == "avx2_4x3");
          std::size_t r = 0;
          for (; r + 4 <= rm; r += 4) {
            const double* a0 = a_base + (i0 + r + 0) * pstride;
            const double* a1 = a_base + (i0 + r + 1) * pstride;
            const double* a2 = a_base + (i0 + r + 2) * pstride;
            const double* a3 = a_base + (i0 + r + 3) * pstride;
            std::size_t c = 0;
            for (; c + 3 <= rn; c += 3) {
              double out[4][3] = {{0}};
              const double* b0 = b_base + (j0 + c + 0) * pstride;
              const double* b1 = b_base + (j0 + c + 1) * pstride;
              const double* b2 = b_base + (j0 + c + 2) * pstride;
#ifdef __AVX2__
              if (use_avx) add_4x3_avx2(a0,a1,a2,a3,b0,b1,b2,k0,k1,out);
              else         add_4x3_scalar(a0,a1,a2,a3,b0,b1,b2,k0,k1,out);
#else
              (void)use_avx;
              add_4x3_scalar(a0,a1,a2,a3,b0,b1,b2,k0,k1,out);
#endif
              for (int rr = 0; rr < 4; ++rr) {
                tile_buf[(r + rr) * rn + c + 0] += out[rr][0];
                tile_buf[(r + rr) * rn + c + 1] += out[rr][1];
                tile_buf[(r + rr) * rn + c + 2] += out[rr][2];
              }
            }
            for (; c < rn; ++c) {
              const double* bc = b_base + (j0 + c) * pstride;
              for (int rr = 0; rr < 4; ++rr) {
#ifdef __AVX2__
                const double v = use_avx ? dot_fast(a_base + (i0 + r + rr) * pstride, bc, k0, k1)
                                         : dot_scalar(a_base + (i0 + r + rr) * pstride, bc, k0, k1);
#else
                const double v = dot_scalar(a_base + (i0 + r + rr) * pstride, bc, k0, k1);
#endif
                tile_buf[(r + rr) * rn + c] += v;
              }
            }
          }
          for (; r < rm; ++r) {
            const double* ar = a_base + (i0 + r) * pstride;
            for (std::size_t c = 0; c < rn; ++c) {
#ifdef __AVX2__
              const double v = use_avx ? dot_fast(ar, b_base + (j0 + c) * pstride, k0, k1)
                                       : dot_scalar(ar, b_base + (j0 + c) * pstride, k0, k1);
#else
              const double v = dot_scalar(ar, b_base + (j0 + c) * pstride, k0, k1);
#endif
              tile_buf[r * rn + c] += v;
            }
          }
        }
      }

      // Push tile scores into thread-local Top-s heap
      for (std::size_t r = 0; r < rm; ++r) {
        const int u = a.orig_cols[i0 + r];
        const double* row_sc = tile_buf.data() + r * rn;
        for (std::size_t c = 0; c < rn; ++c) {
          const int v = b.orig_cols[j0 + c];
          keep_best(heap, {row_sc[c], swapped ? v : u, swapped ? u : v}, s);
        }
      }
    }
  }
  const double score_ms = ms_since(t_score);

  Heap best; best.reserve(s);
  for (const auto& h : heaps)
    for (const auto& p : h) keep_best(best, p, s);
  std::sort(best.begin(), best.end(), Better{});
  Rcpp::IntegerVector ix(s), iy(s);
  Rcpp::NumericVector scores(s);
  for (int k = 0; k < s; ++k) {
    ix[k] = best[k].x; iy[k] = best[k].y; scores[k] = best[k].score;
  }
  return Rcpp::List::create(
    Rcpp::Named("pairs") = Rcpp::DataFrame::create(
      Rcpp::Named("x") = ix, Rcpp::Named("y") = iy, Rcpp::Named("ipc2") = scores),
    Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("fill_ms") = fill_ms,
    Rcpp::Named("score_ms") = score_ms,
    Rcpp::Named("total_screen_ms") = ms_since(t_total),
    Rcpp::Named("avx2_compiled") =
#ifdef __AVX2__
      true
#else
      false
#endif
  );
}
