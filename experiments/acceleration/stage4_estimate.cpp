// Stage 4: Multivariate ipc_estimate() acceleration:
// E0: Baseline (ipcHD 0.1.1)
// E1: Default Rblas w*w.t() + OpenMP parallel lower-tri acos + lower-tri correlation
// E2: Parallel symmetric AVX2/FMA W*W^T + parallel lower-tri acos + lower-tri correlation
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

namespace stage4 {
using Clock = std::chrono::steady_clock;
inline double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#ifdef __AVX2__
inline double hsum256(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d sum = _mm_add_pd(lo, hi);
  __m128d shuf = _mm_unpackhi_pd(sum, sum);
  return _mm_cvtsd_f64(_mm_add_sd(sum, shuf));
}

inline void mk_4x3_avx2(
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
    c00 = _mm256_fmadd_pd(va, vb0, c00); c01 = _mm256_fmadd_pd(va, vb1, c01); c02 = _mm256_fmadd_pd(va, vb2, c02);
    va = _mm256_loadu_pd(a1 + k);
    c10 = _mm256_fmadd_pd(va, vb0, c10); c11 = _mm256_fmadd_pd(va, vb1, c11); c12 = _mm256_fmadd_pd(va, vb2, c12);
    va = _mm256_loadu_pd(a2 + k);
    c20 = _mm256_fmadd_pd(va, vb0, c20); c21 = _mm256_fmadd_pd(va, vb1, c21); c22 = _mm256_fmadd_pd(va, vb2, c22);
    va = _mm256_loadu_pd(a3 + k);
    c30 = _mm256_fmadd_pd(va, vb0, c30); c31 = _mm256_fmadd_pd(va, vb1, c31); c32 = _mm256_fmadd_pd(va, vb2, c32);
  }
  out[0][0]=hsum256(c00); out[0][1]=hsum256(c01); out[0][2]=hsum256(c02);
  out[1][0]=hsum256(c10); out[1][1]=hsum256(c11); out[1][2]=hsum256(c12);
  out[2][0]=hsum256(c20); out[2][1]=hsum256(c21); out[2][2]=hsum256(c22);
  out[3][0]=hsum256(c30); out[3][1]=hsum256(c31); out[3][2]=hsum256(c32);
}

inline double dot_avx2(const double* a, const double* b, std::size_t k_len) {
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  std::size_t k = 0;
  for (; k + 8 <= k_len; k += 8) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), acc1);
  }
  for (; k < k_len; k += 4)
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc0);
  return hsum256(_mm256_add_pd(acc0, acc1));
}
#endif

inline double half_angle_from_rows(const double* wi, const double* wj, std::size_t d) {
  double dminus = 0.0, dplus = 0.0;
  for (std::size_t k = 0; k < d; ++k) {
    const double dm = wi[k] - wj[k];
    const double dp = wi[k] + wj[k];
    dminus += dm * dm;
    dplus += dp * dp;
  }
  return 2.0 * std::atan2(std::sqrt(dminus), std::sqrt(dplus));
}

// Build centered lower-triangle packed vector (length n*(n-1)/2) and half Frobenius norm squared.
// If use_avx_gram == false (E1), uses Armadillo w * w.t(); if true (E2), uses parallel AVX2 symmetric Gram.
inline double build_centered_lower(const arma::mat& z, double scale, int threads,
                                   bool use_avx_gram,
                                   std::vector<double>& packed,
                                   double& gram_ms, double& acos_ms, double& center_ms) {
  const std::size_t n = z.n_rows;
  const std::size_t p = z.n_cols;
  const std::size_t d = p + 1;
  const std::size_t dp = (d + 3) & ~std::size_t(3);
  const double sigma = std::sqrt(scale);

  const auto t0 = Clock::now();
  // Row-major unit-normalized W (n x dp, 0-padded) — ideal for row dot products & AVX2!
  std::unique_ptr<double[]> W_rm(new double[n * dp]);
  arma::mat W_arma;
  if (!use_avx_gram) W_arma.set_size(n, d);

#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
#endif
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    double m = sigma;
    for (std::size_t j = 0; j < p; ++j) m = std::max(m, std::abs(z(i, j)));
    double* row = W_rm.get() + i * dp;
    row[0] = sigma / m;
    double ss = row[0] * row[0];
    for (std::size_t j = 0; j < p; ++j) {
      const double v = z(i, j) / m;
      row[j + 1] = v;
      ss += v * v;
    }
    const double inv_nrm = 1.0 / std::sqrt(ss);
    for (std::size_t k = 0; k < d; ++k) row[k] *= inv_nrm;
    for (std::size_t k = d; k < dp; ++k) row[k] = 0.0;
    if (!use_avx_gram) {
      for (std::size_t k = 0; k < d; ++k) W_arma(i, k) = row[k];
    }
  }

  const std::size_t stride = n * (n - 1) / 2;
  packed.resize(stride); // stored row-wise lower triangle: row i has j=0..i-1 at offset i*(i-1)/2 + j

  if (!use_avx_gram) {
    arma::mat G = W_arma * W_arma.t();
    gram_ms += ms_since(t0);

    const auto t1 = Clock::now();
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(guided) if(threads > 1)
#endif
    for (std::int64_t ii = 1; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      double* dst = packed.data() + i * (i - 1) / 2;
      const double* wi = W_rm.get() + i * dp;
      for (std::size_t j = 0; j < i; ++j) {
        const double cosine = std::max(-1.0, std::min(1.0, G(i, j)));
        dst[j] = std::abs(cosine) > 1.0 - 1e-12
          ? half_angle_from_rows(wi, W_rm.get() + j * dp, d)
          : std::acos(cosine);
      }
    }
    acos_ms += ms_since(t1);
  } else {
    // Parallel symmetric lower-triangle Gram via 4x3 AVX2 micro-kernel
    const std::size_t tm = 32, tn = 24;
    struct Tile { std::size_t i0, i1, j0, j1; };
    std::vector<Tile> tiles;
    for (std::size_t i0 = 0; i0 < n; i0 += tm) {
      const std::size_t i1 = std::min(n, i0 + tm);
      for (std::size_t j0 = 0; j0 < i1; j0 += tn) {
        const std::size_t j1 = std::min(i1, j0 + tn);
        tiles.push_back({i0, i1, j0, j1});
      }
    }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if(threads > 1)
#endif
    for (std::int64_t tid = 0; tid < static_cast<std::int64_t>(tiles.size()); ++tid) {
      const auto& tl = tiles[tid];
      if (tl.j1 <= tl.i0) {
        // Strictly below diagonal: full 4x3 AVX2 tile!
        std::size_t i = tl.i0;
        for (; i + 4 <= tl.i1; i += 4) {
          const double* a0 = W_rm.get() + (i + 0) * dp;
          const double* a1 = W_rm.get() + (i + 1) * dp;
          const double* a2 = W_rm.get() + (i + 2) * dp;
          const double* a3 = W_rm.get() + (i + 3) * dp;
          double* p0 = packed.data() + (i + 0) * (i - 1) / 2;
          double* p1 = packed.data() + (i + 1) * (i + 0) / 2;
          double* p2 = packed.data() + (i + 2) * (i + 1) / 2;
          double* p3 = packed.data() + (i + 3) * (i + 2) / 2;
          std::size_t j = tl.j0;
          for (; j + 3 <= tl.j1; j += 3) {
            double out[4][3];
#ifdef __AVX2__
            mk_4x3_avx2(a0, a1, a2, a3,
                        W_rm.get() + (j + 0) * dp,
                        W_rm.get() + (j + 1) * dp,
                        W_rm.get() + (j + 2) * dp, dp, out);
#else
            for (int r = 0; r < 4; ++r)
              for (int c = 0; c < 3; ++c) {
                double s = 0;
                const double* ar = W_rm.get() + (i + r) * dp;
                const double* bc = W_rm.get() + (j + c) * dp;
                for (std::size_t k = 0; k < d; ++k) s += ar[k] * bc[k];
                out[r][c] = s;
              }
#endif
            p0[j]=out[0][0]; p0[j+1]=out[0][1]; p0[j+2]=out[0][2];
            p1[j]=out[1][0]; p1[j+1]=out[1][1]; p1[j+2]=out[1][2];
            p2[j]=out[2][0]; p2[j+1]=out[2][1]; p2[j+2]=out[2][2];
            p3[j]=out[3][0]; p3[j+1]=out[3][1]; p3[j+2]=out[3][2];
          }
          for (; j < tl.j1; ++j) {
            const double* bj = W_rm.get() + j * dp;
#ifdef __AVX2__
            p0[j] = dot_avx2(a0, bj, dp); p1[j] = dot_avx2(a1, bj, dp);
            p2[j] = dot_avx2(a2, bj, dp); p3[j] = dot_avx2(a3, bj, dp);
#else
            double s0=0,s1=0,s2=0,s3=0;
            for (std::size_t k=0;k<d;++k){s0+=a0[k]*bj[k];s1+=a1[k]*bj[k];s2+=a2[k]*bj[k];s3+=a3[k]*bj[k];}
            p0[j]=s0; p1[j]=s1; p2[j]=s2; p3[j]=s3;
#endif
          }
        }
        for (; i < tl.i1; ++i) {
          const double* ai = W_rm.get() + i * dp;
          double* pi = packed.data() + i * (i - 1) / 2;
          for (std::size_t j = tl.j0; j < tl.j1; ++j) {
#ifdef __AVX2__
            pi[j] = dot_avx2(ai, W_rm.get() + j * dp, dp);
#else
            double s=0; const double* bj=W_rm.get()+j*dp;
            for (std::size_t k=0;k<d;++k) s+=ai[k]*bj[k];
            pi[j]=s;
#endif
          }
        }
      } else {
        // Diagonal tile: compute only j < i
        for (std::size_t i = tl.i0; i < tl.i1; ++i) {
          const double* ai = W_rm.get() + i * dp;
          double* pi = packed.data() + i * (i - 1) / 2;
          const std::size_t j_end = std::min(i, tl.j1);
          for (std::size_t j = tl.j0; j < j_end; ++j) {
#ifdef __AVX2__
            pi[j] = dot_avx2(ai, W_rm.get() + j * dp, dp);
#else
            double s=0; const double* bj=W_rm.get()+j*dp;
            for (std::size_t k=0;k<d;++k) s+=ai[k]*bj[k];
            pi[j]=s;
#endif
          }
        }
      }
    }
    gram_ms += ms_since(t0);

    const auto t1 = Clock::now();
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(guided) if(threads > 1)
#endif
    for (std::int64_t ii = 1; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      double* dst = packed.data() + i * (i - 1) / 2;
      const double* wi = W_rm.get() + i * dp;
      for (std::size_t j = 0; j < i; ++j) {
        const double cosine = std::max(-1.0, std::min(1.0, dst[j]));
        dst[j] = std::abs(cosine) > 1.0 - 1e-12
          ? half_angle_from_rows(wi, W_rm.get() + j * dp, d)
          : std::acos(cosine);
      }
    }
    acos_ms += ms_since(t1);
  }

  // U-centering directly on packed lower triangle!
  const auto t2 = Clock::now();
  std::vector<double> rsum(n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    const double* row = packed.data() + i * (i - 1) / 2;
    double ri = 0.0;
    for (std::size_t j = 0; j < i; ++j) {
      const double v = row[j];
      ri += v;
      rsum[j] += v;
    }
    rsum[i] += ri;
  }
  double total_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) total_sum += rsum[i];
  const double dn = static_cast<double>(n);
  const double inv_n2 = 1.0 / (dn - 2.0);
  const double total = total_sum / ((dn - 1.0) * (dn - 2.0));

  double half_ss = 0.0;
#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(guided) reduction(+:half_ss) if(threads > 1)
#endif
  for (std::int64_t ii = 1; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    double* row = packed.data() + i * (i - 1) / 2;
    const double shift_i = rsum[i] * inv_n2 - total;
    double local_ss = 0.0;
    for (std::size_t j = 0; j < i; ++j) {
      const double v = row[j] - shift_i - rsum[j] * inv_n2;
      row[j] = v;
      local_ss += v * v;
    }
    half_ss += local_ss;
  }
  center_ms += ms_since(t2);
  return std::sqrt(2.0 * half_ss); // full Frobenius norm
}
} // namespace stage4

// [[Rcpp::export]]
Rcpp::List ipc_estimate_opt_cpp(const arma::mat& x, const arma::mat& y,
                                double sx, double sy, int threads,
                                bool use_avx_gram) {
  using namespace stage4;
  const auto t_tot = Clock::now();
  double gram_ms = 0.0, acos_ms = 0.0, center_ms = 0.0;
  std::vector<double> pa, pb;
  const double na = build_centered_lower(x, sx, threads, use_avx_gram, pa, gram_ms, acos_ms, center_ms);
  const double nb = build_centered_lower(y, sy, threads, use_avx_gram, pb, gram_ms, acos_ms, center_ms);

  const auto t_corr = Clock::now();
  const std::size_t stride = pa.size();
  long double num_norm = 0.0L;
  double num_raw = 0.0;
  const double inv_na = 1.0 / na, inv_nb = 1.0 / nb;
  for (std::size_t k = 0; k < stride; ++k) {
    num_raw += pa[k] * pb[k];
    num_norm += static_cast<long double>(pa[k] * inv_na) *
                static_cast<long double>(pb[k] * inv_nb);
  }
  const double corr_ms = ms_since(t_corr);
  const double dn = static_cast<double>(x.n_rows);
  const double den = dn * (dn - 3.0);

  return Rcpp::List::create(
    Rcpp::Named("ipcov2") = 2.0 * num_raw / den,
    Rcpp::Named("ipc2") = static_cast<double>(2.0L * num_norm),
    Rcpp::Named("self_x") = na * na / den,
    Rcpp::Named("self_y") = nb * nb / den,
    Rcpp::Named("gram_ms") = gram_ms,
    Rcpp::Named("acos_ms") = acos_ms,
    Rcpp::Named("center_ms") = center_ms,
    Rcpp::Named("corr_ms") = corr_ms,
    Rcpp::Named("total_ms") = ms_since(t_tot));
}
