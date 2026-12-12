// Stage 8: Unified Adaptive Engine combining:
//   - V3c (1D atan + uninitialized buffer + parallel fill + K-blocked 4x3 AVX2/FMA GEMM)
//   - V4b (O(m log m) Huo-Szekely 1D IPC with flat arrays & SSE2 BIT + long double combine)
//   - E2 vs E3 (fused acos inside symmetric 4x3 AVX2 Gram tile) for multivariate ipc_estimate
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace unified {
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

inline double dot_avx2(const double* a, const double* b, std::size_t k0, std::size_t k1) {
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

inline double dot_scalar(const double* a, const double* b, std::size_t k0, std::size_t k1) {
  double s0=0,s1=0,s2=0,s3=0;
  std::size_t k = k0;
  for (; k + 4 <= k1; k += 4) {
    s0+=a[k]*b[k]; s1+=a[k+1]*b[k+1]; s2+=a[k+2]*b[k+2]; s3+=a[k+3]*b[k+3];
  }
  for (; k < k1; ++k) s0 += a[k]*b[k];
  return (s0+s1)+(s2+s3);
}

inline double half_angle_rows(const double* wi, const double* wj, std::size_t d) {
  double dm2 = 0.0, dp2 = 0.0;
  for (std::size_t k = 0; k < d; ++k) {
    const double dm = wi[k] - wj[k], dp = wi[k] + wj[k];
    dm2 += dm * dm; dp2 += dp * dp;
  }
  return 2.0 * std::atan2(std::sqrt(dm2), std::sqrt(dp2));
}

inline double safe_angle(double dot_val, const double* wi, const double* wj, std::size_t d) {
  const double c = std::max(-1.0, std::min(1.0, dot_val));
  return std::abs(c) > 1.0 - 1e-12 ? half_angle_rows(wi, wj, d) : std::acos(c);
}

// --- Multivariate ipc_estimate: E2 (two-pass) vs E3 (fused acos inside symmetric tile) ---
inline double build_centered_lower_mv(const arma::mat& z, double scale, int threads,
                                      bool fuse_acos, std::vector<double>& packed) {
  const std::size_t n = z.n_rows, p = z.n_cols, d = p + 1;
  const std::size_t dp = (d + 3) & ~std::size_t(3);
  const double sigma = std::sqrt(scale);
  std::unique_ptr<double[]> W(new double[n * dp]);

#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1 && n >= 128)
#endif
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    double m = sigma;
    for (std::size_t j = 0; j < p; ++j) m = std::max(m, std::abs(z(i, j)));
    double* row = W.get() + i * dp;
    row[0] = sigma / m;
    double ss = row[0] * row[0];
    for (std::size_t j = 0; j < p; ++j) {
      const double v = z(i, j) / m;
      row[j + 1] = v; ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss);
    for (std::size_t k = 0; k < d; ++k) row[k] *= inv;
    for (std::size_t k = d; k < dp; ++k) row[k] = 0.0;
  }

  packed.resize(n * (n - 1) / 2);
  const std::size_t tm = 32, tn = 24;
  struct Tile { std::size_t i0, i1, j0, j1; };
  std::vector<Tile> tiles;
  for (std::size_t i0 = 0; i0 < n; i0 += tm) {
    const std::size_t i1 = std::min(n, i0 + tm);
    for (std::size_t j0 = 0; j0 < i1; j0 += tn)
      tiles.push_back({i0, i1, j0, std::min(i1, j0 + tn)});
  }

#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if(threads > 1 && n >= 128)
#endif
  for (std::int64_t tid = 0; tid < static_cast<std::int64_t>(tiles.size()); ++tid) {
    const auto& tl = tiles[tid];
    if (tl.j1 <= tl.i0) {
      std::size_t i = tl.i0;
      for (; i + 4 <= tl.i1; i += 4) {
        const double* a0 = W.get() + (i + 0) * dp;
        const double* a1 = W.get() + (i + 1) * dp;
        const double* a2 = W.get() + (i + 2) * dp;
        const double* a3 = W.get() + (i + 3) * dp;
        double* p0 = packed.data() + (i + 0) * (i - 1) / 2;
        double* p1 = packed.data() + (i + 1) * (i + 0) / 2;
        double* p2 = packed.data() + (i + 2) * (i + 1) / 2;
        double* p3 = packed.data() + (i + 3) * (i + 2) / 2;
        std::size_t j = tl.j0;
        for (; j + 3 <= tl.j1; j += 3) {
          const double* b0 = W.get() + (j + 0) * dp;
          const double* b1 = W.get() + (j + 1) * dp;
          const double* b2 = W.get() + (j + 2) * dp;
          double out[4][3] = {{0}};
#ifdef __AVX2__
          add_4x3_avx2(a0,a1,a2,a3,b0,b1,b2,0,dp,out);
#else
          const double* as[4]={a0,a1,a2,a3}; const double* bs[3]={b0,b1,b2};
          for (int r=0;r<4;++r) for (int c=0;c<3;++c) out[r][c]=dot_scalar(as[r],bs[c],0,d);
#endif
          if (fuse_acos) {
            const double* as[4]={a0,a1,a2,a3}; const double* bs[3]={b0,b1,b2};
            double* ps[4]={p0,p1,p2,p3};
            for (int r=0;r<4;++r) for (int c=0;c<3;++c)
              ps[r][j+c] = safe_angle(out[r][c], as[r], bs[c], d);
          } else {
            p0[j]=out[0][0]; p0[j+1]=out[0][1]; p0[j+2]=out[0][2];
            p1[j]=out[1][0]; p1[j+1]=out[1][1]; p1[j+2]=out[1][2];
            p2[j]=out[2][0]; p2[j+1]=out[2][1]; p2[j+2]=out[2][2];
            p3[j]=out[3][0]; p3[j+1]=out[3][1]; p3[j+2]=out[3][2];
          }
        }
        for (; j < tl.j1; ++j) {
          const double* bj = W.get() + j * dp;
          const double* as[4]={a0,a1,a2,a3}; double* ps[4]={p0,p1,p2,p3};
          for (int r=0;r<4;++r) {
#ifdef __AVX2__
            double v = dot_avx2(as[r], bj, 0, dp);
#else
            double v = dot_scalar(as[r], bj, 0, d);
#endif
            ps[r][j] = fuse_acos ? safe_angle(v, as[r], bj, d) : v;
          }
        }
      }
      for (; i < tl.i1; ++i) {
        const double* ai = W.get() + i * dp;
        double* pi = packed.data() + i * (i - 1) / 2;
        for (std::size_t j = tl.j0; j < tl.j1; ++j) {
          const double* bj = W.get() + j * dp;
#ifdef __AVX2__
          double v = dot_avx2(ai, bj, 0, dp);
#else
          double v = dot_scalar(ai, bj, 0, d);
#endif
          pi[j] = fuse_acos ? safe_angle(v, ai, bj, d) : v;
        }
      }
    } else {
      for (std::size_t i = tl.i0; i < tl.i1; ++i) {
        const double* ai = W.get() + i * dp;
        double* pi = packed.data() + i * (i - 1) / 2;
        const std::size_t je = std::min(i, tl.j1);
        for (std::size_t j = tl.j0; j < je; ++j) {
          const double* bj = W.get() + j * dp;
#ifdef __AVX2__
          double v = dot_avx2(ai, bj, 0, dp);
#else
          double v = dot_scalar(ai, bj, 0, d);
#endif
          pi[j] = fuse_acos ? safe_angle(v, ai, bj, d) : v;
        }
      }
    }
  }

  if (!fuse_acos) {
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(guided) if(threads > 1 && n >= 128)
#endif
    for (std::int64_t ii = 1; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      double* dst = packed.data() + i * (i - 1) / 2;
      const double* wi = W.get() + i * dp;
      for (std::size_t j = 0; j < i; ++j)
        dst[j] = safe_angle(dst[j], wi, W.get() + j * dp, d);
    }
  }

  std::vector<double> rsum(n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    const double* row = packed.data() + i * (i - 1) / 2;
    double ri = 0.0;
    for (std::size_t j = 0; j < i; ++j) { const double v = row[j]; ri += v; rsum[j] += v; }
    rsum[i] += ri;
  }
  double total_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) total_sum += rsum[i];
  const double dn = static_cast<double>(n);
  const double inv_n2 = 1.0 / (dn - 2.0);
  const double total = total_sum / ((dn - 1.0) * (dn - 2.0));

  double half_ss = 0.0;
#ifdef _OPENMP
  #pragma omp parallel for num_threads(threads) schedule(guided) reduction(+:half_ss) if(threads > 1 && n >= 128)
#endif
  for (std::int64_t ii = 1; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    double* row = packed.data() + i * (i - 1) / 2;
    const double si = rsum[i] * inv_n2 - total;
    double lss = 0.0;
    for (std::size_t j = 0; j < i; ++j) {
      const double v = row[j] - si - rsum[j] * inv_n2;
      row[j] = v; lss += v * v;
    }
    half_ss += lss;
  }
  return std::sqrt(2.0 * half_ss);
}

// --- Screening Engine 1: V3c (avx2_4x3_bk512) ---
inline bool pack_1d(const double* col_ptr, std::size_t m, double scale,
                    double* dest, double* theta, double* rsum) {
  const double inv_sig = 1.0 / std::sqrt(scale);
  for (std::size_t i = 0; i < m; ++i) { theta[i] = std::atan(col_ptr[i] * inv_sig); rsum[i] = 0.0; }
  std::size_t idx = 0;
  for (std::size_t c = 0; c < m; ++c) {
    const double tc = theta[c]; double rc = rsum[c];
    for (std::size_t r = c + 1; r < m; ++r) {
      const double d = std::abs(theta[r] - tc);
      dest[idx++] = d; rc += d; rsum[r] += d;
    }
    rsum[c] = rc;
  }
  double tot_s = 0.0; for (std::size_t i = 0; i < m; ++i) tot_s += rsum[i];
  const double dm = static_cast<double>(m), inv_m2 = 1.0 / (dm - 2.0);
  const double total = tot_s / ((dm - 1.0) * (dm - 2.0));
  double half_ss = 0.0; idx = 0;
  for (std::size_t c = 0; c < m; ++c) {
    const double sc = rsum[c] * inv_m2 - total;
    for (std::size_t r = c + 1; r < m; ++r) {
      const double v = dest[idx] - sc - rsum[r] * inv_m2;
      dest[idx] = v; half_ss += v * v; ++idx;
    }
  }
  if (!(half_ss > 0.0) || !std::isfinite(half_ss)) return false;
  const double inv_n = 1.0 / std::sqrt(half_ss);
  const std::size_t stride = m * (m - 1) / 2;
  for (std::size_t k = 0; k < stride; ++k) dest[k] *= inv_n;
  return true;
}

inline Heap run_v3c(const arma::mat& x, const arma::mat& y,
                    const arma::vec& sx, const arma::vec& sy, int s, int workers) {
  const std::size_t m = x.n_rows, stride = m * (m - 1) / 2;
  const std::size_t pstride = (stride + 3) & ~std::size_t(3);
  const bool swapped = x.n_cols > y.n_cols;
  const arma::mat& outer = swapped ? y : x;
  const arma::mat& inner = swapped ? x : y;
  const arma::vec& os = swapped ? sy : sx;
  const arma::vec& is = swapped ? sx : sy;

  auto fill_side = [&](const arma::mat& z, const arma::vec& sc,
                       std::unique_ptr<double[]>& buf, std::vector<int>& cols) {
    std::vector<std::size_t> elig; elig.reserve(z.n_cols);
    for (std::size_t j = 0; j < z.n_cols; ++j) if (std::isfinite(sc[j])) elig.push_back(j);
    const std::size_t ne = elig.size();
    buf.reset(new double[pstride * ne]);
    std::vector<unsigned char> ok(ne, 0);
#ifdef _OPENMP
    const int nt = std::min<int>(workers, static_cast<int>(ne));
    #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
      std::vector<double> th(m), rs(m);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(ne); ++idx) {
        double* dst = buf.get() + static_cast<std::size_t>(idx) * pstride;
        if (pack_1d(z.colptr(elig[idx]), m, sc[elig[idx]], dst, th.data(), rs.data())) {
          for (std::size_t k = stride; k < pstride; ++k) dst[k] = 0.0;
          ok[idx] = 1;
        }
      }
    }
    cols.clear(); std::size_t w = 0;
    for (std::size_t idx = 0; idx < ne; ++idx) {
      if (ok[idx]) {
        if (w != idx) std::memcpy(buf.get() + w * pstride, buf.get() + idx * pstride, pstride * sizeof(double));
        cols.push_back(static_cast<int>(elig[idx] + 1)); ++w;
      }
    }
  };

  std::unique_ptr<double[]> abuf, bbuf;
  std::vector<int> acols, bcols;
  fill_side(outer, os, abuf, acols);
  fill_side(inner, is, bbuf, bcols);
  const std::size_t na = acols.size(), nb = bcols.size();
  const std::size_t tm = 32, tn = 24, step_k = 512;
  const std::size_t n_ti = (na + tm - 1) / tm, n_tj = (nb + tn - 1) / tn;
  const std::size_t n_tiles = n_ti * n_tj;
  std::vector<Heap> heaps(workers); for (auto& h : heaps) h.reserve(s);

#ifdef _OPENMP
  const int nt = static_cast<int>(std::min<std::size_t>(workers, n_tiles));
  #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
  {
    int w = 0;
#ifdef _OPENMP
    w = omp_get_thread_num();
#endif
    auto& heap = heaps[w];
    std::vector<double> tbuf(tm * tn);
    const double* ab = abuf.get(); const double* bb = bbuf.get();
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (std::int64_t tid = 0; tid < static_cast<std::int64_t>(n_tiles); ++tid) {
      const std::size_t ti = static_cast<std::size_t>(tid) / n_tj;
      const std::size_t tj = static_cast<std::size_t>(tid) % n_tj;
      const std::size_t i0 = ti * tm, i1 = std::min(na, i0 + tm);
      const std::size_t j0 = tj * tn, j1 = std::min(nb, j0 + tn);
      const std::size_t rm = i1 - i0, rn = j1 - j0;
      std::fill_n(tbuf.data(), rm * rn, 0.0);

      for (std::size_t k0 = 0; k0 < pstride; k0 += step_k) {
        const std::size_t k1 = std::min(pstride, k0 + step_k);
        std::size_t r = 0;
        for (; r + 4 <= rm; r += 4) {
          const double* a0 = ab + (i0+r+0)*pstride; const double* a1 = ab + (i0+r+1)*pstride;
          const double* a2 = ab + (i0+r+2)*pstride; const double* a3 = ab + (i0+r+3)*pstride;
          std::size_t c = 0;
          for (; c + 3 <= rn; c += 3) {
            double out[4][3] = {{0}};
#ifdef __AVX2__
            add_4x3_avx2(a0,a1,a2,a3, bb+(j0+c)*pstride, bb+(j0+c+1)*pstride, bb+(j0+c+2)*pstride, k0, k1, out);
#else
            const double* as[4]={a0,a1,a2,a3};
            for (int rr=0;rr<4;++rr) for (int cc=0;cc<3;++cc)
              out[rr][cc]=dot_scalar(as[rr], bb+(j0+c+cc)*pstride, k0, k1);
#endif
            for (int rr=0;rr<4;++rr) {
              tbuf[(r+rr)*rn+c+0]+=out[rr][0]; tbuf[(r+rr)*rn+c+1]+=out[rr][1]; tbuf[(r+rr)*rn+c+2]+=out[rr][2];
            }
          }
          for (; c < rn; ++c) {
            const double* bc = bb + (j0+c)*pstride;
            for (int rr=0;rr<4;++rr) {
#ifdef __AVX2__
              tbuf[(r+rr)*rn+c] += dot_avx2(ab+(i0+r+rr)*pstride, bc, k0, k1);
#else
              tbuf[(r+rr)*rn+c] += dot_scalar(ab+(i0+r+rr)*pstride, bc, k0, k1);
#endif
            }
          }
        }
        for (; r < rm; ++r) {
          const double* ar = ab + (i0+r)*pstride;
          for (std::size_t c = 0; c < rn; ++c) {
#ifdef __AVX2__
            tbuf[r*rn+c] += dot_avx2(ar, bb+(j0+c)*pstride, k0, k1);
#else
            tbuf[r*rn+c] += dot_scalar(ar, bb+(j0+c)*pstride, k0, k1);
#endif
          }
        }
      }
      for (std::size_t r = 0; r < rm; ++r) {
        const int u = acols[i0 + r];
        const double* rsc = tbuf.data() + r * rn;
        for (std::size_t c = 0; c < rn; ++c) {
          const int v = bcols[j0 + c];
          keep_best(heap, {rsc[c], swapped ? v : u, swapped ? u : v}, s);
        }
      }
    }
  }
  Heap best; best.reserve(s);
  for (const auto& h : heaps) for (const auto& p : h) keep_best(best, p, s);
  std::sort(best.begin(), best.end(), Better{});
  return best;
}

// --- Screening Engine 2: V4b (O(m log m) fast BIT) ---
struct BITNode { int c; int pad; double x, y, xy; };

inline Heap run_v4b(const arma::mat& x, const arma::mat& y,
                    const arma::vec& sx, const arma::vec& sy, int s, int workers) {
  const std::size_t m = x.n_rows;
  const double dm = static_cast<double>(m);
  std::vector<std::size_t> ex, ey;
  for (std::size_t j = 0; j < x.n_cols; ++j) if (std::isfinite(sx[j])) ex.push_back(j);
  for (std::size_t j = 0; j < y.n_cols; ++j) if (std::isfinite(sy[j])) ey.push_back(j);
  const std::size_t nex = ex.size(), ney = ey.size();

  std::unique_ptr<int[]> x_ord(new int[nex * m]), y_rk(new int[ney * m]);
  std::unique_ptr<double[]> x_th(new double[nex * m]), x_rs(new double[nex * m]);
  std::unique_ptr<double[]> y_ph(new double[ney * m]), y_rs(new double[ney * m]);
  std::vector<double> xS(nex), xN(nex), yS(ney), yN(ney);
  std::vector<unsigned char> xok(nex, 0), yok(ney, 0);

#ifdef _OPENMP
  #pragma omp parallel num_threads(std::min<int>(workers, static_cast<int>(nex))) if(workers > 1 && nex > 1)
#endif
  {
    std::vector<double> raw(m);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(nex); ++idx) {
      const double* col = x.colptr(ex[idx]); const double isig = 1.0 / std::sqrt(sx[ex[idx]]);
      double mu = 0.0; for (std::size_t i=0;i<m;++i){ raw[i]=std::atan(col[i]*isig); mu+=raw[i]; }
      mu /= dm; for (std::size_t i=0;i<m;++i) raw[i]-=mu;
      int* op = x_ord.get() + idx * m; std::iota(op, op + m, 0);
      std::sort(op, op + m, [&](int a, int b){ return raw[a] < raw[b]; });
      double* tp = x_th.get() + idx * m; double* rp = x_rs.get() + idx * m;
      double tt=0, sq=0; for (std::size_t k=0;k<m;++k){ double t=raw[op[k]]; tp[k]=t; tt+=t; sq+=t*t; }
      double pf=0, S=0, sr2=0;
      for (std::size_t k=0;k<m;++k){ double t=tp[k]; double rk=(2.0*k-dm)*t+tt-2.0*pf; rp[k]=rk; S+=rk; sr2+=rk*rk; pf+=t; }
      long double f2 = 2.0L*dm*sq - 2.0L*tt*tt - (2.0L/(dm-2.0L))*sr2 + (static_cast<long double>(S)*S)/((dm-1.0L)*(dm-2.0L));
      if (f2 > 0.0L && std::isfinite(static_cast<double>(f2))) { xS[idx]=S; xN[idx]=std::sqrt(static_cast<double>(f2)); xok[idx]=1; }
    }
  }
#ifdef _OPENMP
  #pragma omp parallel num_threads(std::min<int>(workers, static_cast<int>(ney))) if(workers > 1 && ney > 1)
#endif
  {
    std::vector<int> ord(m);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(ney); ++idx) {
      const double* col = y.colptr(ey[idx]); const double isig = 1.0 / std::sqrt(sy[ey[idx]]);
      double* pp = y_ph.get() + idx * m;
      double mu = 0.0; for (std::size_t i=0;i<m;++i){ pp[i]=std::atan(col[i]*isig); mu+=pp[i]; }
      mu /= dm; for (std::size_t i=0;i<m;++i) pp[i]-=mu;
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](int a, int b){ return pp[a] < pp[b]; });
      int* rkp = y_rk.get() + idx * m; double* rsp = y_rs.get() + idx * m;
      double tt=0, sq=0; for (std::size_t k=0;k<m;++k){ double v=pp[ord[k]]; tt+=v; sq+=v*v; }
      int cr=1; double pf=0, S=0, sr2=0;
      for (std::size_t k=0;k<m;++k){
        if (k>0 && pp[ord[k]]!=pp[ord[k-1]]) cr=static_cast<int>(k)+1;
        int oi=ord[k]; rkp[oi]=cr; double v=pp[oi];
        double rk=(2.0*k-dm)*v+tt-2.0*pf; rsp[oi]=rk; S+=rk; sr2+=rk*rk; pf+=v;
      }
      long double f2 = 2.0L*dm*sq - 2.0L*tt*tt - (2.0L/(dm-2.0L))*sr2 + (static_cast<long double>(S)*S)/((dm-1.0L)*(dm-2.0L));
      if (f2 > 0.0L && std::isfinite(static_cast<double>(f2))) { yS[idx]=S; yN[idx]=std::sqrt(static_cast<double>(f2)); yok[idx]=1; }
    }
  }
  std::vector<int> ax, ay; std::vector<std::size_t> sx_idx, sy_idx;
  for (std::size_t i=0;i<nex;++i) if (xok[i]) { ax.push_back(static_cast<int>(ex[i]+1)); sx_idx.push_back(i); }
  for (std::size_t i=0;i<ney;++i) if (yok[i]) { ay.push_back(static_cast<int>(ey[i]+1)); sy_idx.push_back(i); }

  const std::size_t na = ax.size(), nb = ay.size();
  const auto tasks = static_cast<std::int64_t>(na) * static_cast<std::int64_t>(nb);
  std::vector<Heap> heaps(workers); for (auto& h : heaps) h.reserve(s);
  const int mi = static_cast<int>(m);

#ifdef _OPENMP
  const int nt = static_cast<int>(std::min<std::int64_t>(workers, tasks));
  #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
  {
    int w = 0;
#ifdef _OPENMP
    w = omp_get_thread_num();
#endif
    auto& heap = heaps[w];
    std::vector<BITNode> bit(m + 1);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t k = 0; k < tasks; ++k) {
      const std::size_t r = static_cast<std::size_t>(k / nb), c = static_cast<std::size_t>(k % nb);
      const std::size_t xi_s = sx_idx[r], yi_s = sy_idx[c];
      const int* ox = x_ord.get() + xi_s * m; const double* tx = x_th.get() + xi_s * m; const double* rx = x_rs.get() + xi_s * m;
      const double* py = y_ph.get() + yi_s * m; const int* rky = y_rk.get() + yi_s * m; const double* ry = y_rs.get() + yi_s * m;
      std::memset(bit.data(), 0, (m + 1) * sizeof(BITNode));
      double T1h = 0.0, T2 = 0.0, to_x = 0.0, to_y = 0.0, to_xy = 0.0;
      for (int i = 0; i < mi; ++i) {
        const int oi = ox[i]; const double xi = tx[i], yi = py[oi]; const int rk = rky[oi];
        T2 += rx[i] * ry[oi];
        int cl = 0; double xl = 0, yl = 0, xyl = 0;
        for (int b = rk; b > 0; b -= b & -b) { const BITNode& nd = bit[b]; cl+=nd.c; xl+=nd.x; yl+=nd.y; xyl+=nd.xy; }
        const double xy = xi * yi;
        T1h += xy*(2*cl - i) - xi*(2.0*yl - to_y) - yi*(2.0*xl - to_x) + (2.0*xyl - to_xy);
        for (int b = rk; b <= mi; b += b & -b) { BITNode& nd = bit[b]; nd.c+=1; nd.x+=xi; nd.y+=yi; nd.xy+=xy; }
        to_x += xi; to_y += yi; to_xy += xy;
      }
      long double inner = 2.0L*T1h - (2.0L/(dm-2.0L))*T2 + (static_cast<long double>(xS[xi_s])*yS[yi_s])/((dm-1.0L)*(dm-2.0L));
      const double sc = static_cast<double>(inner / (static_cast<long double>(xN[xi_s]) * yN[yi_s]));
      keep_best(heap, {sc, ax[r], ay[c]}, s);
    }
  }
  Heap best; best.reserve(s);
  for (const auto& h : heaps) for (const auto& p : h) keep_best(best, p, s);
  std::sort(best.begin(), best.end(), Better{});
  return best;
}
} // namespace unified

// [[Rcpp::export]]
Rcpp::List ipc_estimate_e2e3_cpp(const arma::mat& x, const arma::mat& y,
                                 double sx, double sy, int threads, bool fuse_acos) {
  using namespace unified;
  const auto t0 = Clock::now();
  std::vector<double> pa, pb;
  const double na = build_centered_lower_mv(x, sx, threads, fuse_acos, pa);
  const double nb = build_centered_lower_mv(y, sy, threads, fuse_acos, pb);
  long double num_norm = 0.0L; double num_raw = 0.0;
  const double ina = 1.0 / na, inb = 1.0 / nb;
  for (std::size_t k = 0; k < pa.size(); ++k) {
    num_raw += pa[k] * pb[k];
    num_norm += static_cast<long double>(pa[k] * ina) * static_cast<long double>(pb[k] * inb);
  }
  const double dn = static_cast<double>(x.n_rows), den = dn * (dn - 3.0);
  return Rcpp::List::create(
    Rcpp::Named("ipcov2") = 2.0 * num_raw / den,
    Rcpp::Named("ipc2") = static_cast<double>(2.0L * num_norm),
    Rcpp::Named("self_x") = na * na / den,
    Rcpp::Named("self_y") = nb * nb / den,
    Rcpp::Named("total_ms") = ms_since(t0));
}

// [[Rcpp::export]]
Rcpp::List ipc_screen_adaptive_cpp(const arma::mat& x, const arma::mat& y,
                                   const arma::vec& sx, const arma::vec& sy,
                                   int s, int threads, double budget_mb = 512.0,
                                   std::string force_engine = "auto") {
  using namespace unified;
  const std::size_t m = x.n_rows, p = x.n_cols, q = y.n_cols;
  int workers = threads;
#ifdef _OPENMP
  workers = std::min(workers, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  workers = 1;
#endif
  const double cache_mb = static_cast<double>(p + q) * (static_cast<double>(m) * (m - 1) / 2.0) * 8.0 / (1024.0 * 1024.0);
  const double m_thresh = std::min(450.0, 75.0 + 2.8 * std::sqrt(static_cast<double>(p) * q));
  bool use_v4 = false;
  if (force_engine == "v4b") use_v4 = true;
  else if (force_engine == "v3c") use_v4 = false;
  else use_v4 = (cache_mb > budget_mb) || (static_cast<double>(m) > m_thresh);

  Heap best = use_v4 ? run_v4b(x, y, sx, sy, s, workers) : run_v3c(x, y, sx, sy, s, workers);
  Rcpp::IntegerVector ix(s), iy(s); Rcpp::NumericVector scores(s);
  for (int k = 0; k < s; ++k) { ix[k] = best[k].x; iy[k] = best[k].y; scores[k] = best[k].score; }
  return Rcpp::List::create(
    Rcpp::Named("pairs") = Rcpp::DataFrame::create(Rcpp::Named("x")=ix, Rcpp::Named("y")=iy, Rcpp::Named("ipc2")=scores),
    Rcpp::Named("engine") = use_v4 ? "V4b_nlogn" : "V3c_avx2_bk512");
}
