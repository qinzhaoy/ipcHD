// Stage 7: V4b (Optimized O(m log m) Huo-Szekely 1D IPC with flat contiguous layout
// and SSE2 double hot loop + long double final combine) to compare against V3c
// across 2D (n, p) grid and low-memory budget.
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

namespace stage7 {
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

struct BITNode {
  int c;
  int pad;
  double x;
  double y;
  double xy;
};

struct FlatX {
  std::size_t m, n_valid = 0;
  std::vector<int> orig_cols;
  std::unique_ptr<int[]> ord;      // n_valid * m
  std::unique_ptr<double[]> theta; // n_valid * m
  std::unique_ptr<double[]> rsum;  // n_valid * m
  std::vector<double> S, norm;
};

struct FlatY {
  std::size_t m, n_valid = 0;
  std::vector<int> orig_cols;
  std::unique_ptr<double[]> phi;   // n_valid * m
  std::unique_ptr<int[]> rank;     // n_valid * m
  std::unique_ptr<double[]> rsum;  // n_valid * m
  std::vector<double> S, norm;
};

inline void prepare_x(const arma::mat& x, const arma::vec& sx, int workers, FlatX& fx) {
  const std::size_t m = x.n_rows, p = x.n_cols;
  fx.m = m;
  std::vector<std::size_t> elig; elig.reserve(p);
  for (std::size_t j = 0; j < p; ++j) if (std::isfinite(sx[j])) elig.push_back(j);
  const std::size_t ne = elig.size();

  fx.ord.reset(new int[ne * m]);
  fx.theta.reset(new double[ne * m]);
  fx.rsum.reset(new double[ne * m]);
  std::vector<double> S_tmp(ne), N_tmp(ne);
  std::vector<unsigned char> ok(ne, 0);

#ifdef _OPENMP
  const int nthr = std::min<int>(workers, static_cast<int>(ne));
  #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
  {
    std::vector<double> raw(m);
    const double dm = static_cast<double>(m);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(ne); ++idx) {
      const std::size_t j = elig[idx];
      const double* col = x.colptr(j);
      const double inv_sig = 1.0 / std::sqrt(sx[j]);
      double mean = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        const double t = std::atan(col[i] * inv_sig);
        raw[i] = t; mean += t;
      }
      mean /= dm;
      for (std::size_t i = 0; i < m; ++i) raw[i] -= mean;

      int* ord_p = fx.ord.get() + idx * m;
      std::iota(ord_p, ord_p + m, 0);
      std::sort(ord_p, ord_p + m, [&](int a, int b) { return raw[a] < raw[b]; });

      double* th_p = fx.theta.get() + idx * m;
      double* rs_p = fx.rsum.get() + idx * m;
      double tot_t = 0.0, sum_sq = 0.0;
      for (std::size_t k = 0; k < m; ++k) {
        const double t = raw[ord_p[k]];
        th_p[k] = t; tot_t += t; sum_sq += t * t;
      }
      double pref = 0.0, S = 0.0, sum_r2 = 0.0;
      for (std::size_t k = 0; k < m; ++k) {
        const double t = th_p[k];
        const double rk = (2.0 * static_cast<double>(k) - dm) * t + tot_t - 2.0 * pref;
        rs_p[k] = rk; S += rk; sum_r2 += rk * rk; pref += t;
      }
      const long double T_AA = 2.0L * dm * sum_sq - 2.0L * tot_t * tot_t;
      const long double frob2 = T_AA - (2.0L / (dm - 2.0L)) * sum_r2 +
        (static_cast<long double>(S) * S) / ((dm - 1.0L) * (dm - 2.0L));
      if (frob2 > 0.0L && std::isfinite(static_cast<double>(frob2))) {
        S_tmp[idx] = S;
        N_tmp[idx] = std::sqrt(static_cast<double>(frob2));
        ok[idx] = 1;
      }
    }
  }
  fx.orig_cols.clear(); fx.S.clear(); fx.norm.clear();
  std::size_t w = 0;
  for (std::size_t idx = 0; idx < ne; ++idx) {
    if (ok[idx]) {
      if (w != idx) {
        std::memcpy(fx.ord.get() + w * m, fx.ord.get() + idx * m, m * sizeof(int));
        std::memcpy(fx.theta.get() + w * m, fx.theta.get() + idx * m, m * sizeof(double));
        std::memcpy(fx.rsum.get() + w * m, fx.rsum.get() + idx * m, m * sizeof(double));
      }
      fx.orig_cols.push_back(static_cast<int>(elig[idx] + 1));
      fx.S.push_back(S_tmp[idx]);
      fx.norm.push_back(N_tmp[idx]);
      ++w;
    }
  }
  fx.n_valid = w;
}

inline void prepare_y(const arma::mat& y, const arma::vec& sy, int workers, FlatY& fy) {
  const std::size_t m = y.n_rows, q = y.n_cols;
  fy.m = m;
  std::vector<std::size_t> elig; elig.reserve(q);
  for (std::size_t j = 0; j < q; ++j) if (std::isfinite(sy[j])) elig.push_back(j);
  const std::size_t ne = elig.size();

  fy.phi.reset(new double[ne * m]);
  fy.rank.reset(new int[ne * m]);
  fy.rsum.reset(new double[ne * m]);
  std::vector<double> S_tmp(ne), N_tmp(ne);
  std::vector<unsigned char> ok(ne, 0);

#ifdef _OPENMP
  const int nthr = std::min<int>(workers, static_cast<int>(ne));
  #pragma omp parallel num_threads(nthr) if(nthr > 1)
#endif
  {
    std::vector<int> ord(m);
    const double dm = static_cast<double>(m);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t idx = 0; idx < static_cast<std::int64_t>(ne); ++idx) {
      const std::size_t j = elig[idx];
      const double* col = y.colptr(j);
      const double inv_sig = 1.0 / std::sqrt(sy[j]);
      double* ph_p = fy.phi.get() + idx * m;
      double mean = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        const double p = std::atan(col[i] * inv_sig);
        ph_p[i] = p; mean += p;
      }
      mean /= dm;
      for (std::size_t i = 0; i < m; ++i) ph_p[i] -= mean;

      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ph_p[a] < ph_p[b]; });

      int* rk_p = fy.rank.get() + idx * m;
      double* rs_p = fy.rsum.get() + idx * m;
      double tot_p = 0.0, sum_sq = 0.0;
      for (std::size_t k = 0; k < m; ++k) {
        const double p = ph_p[ord[k]];
        tot_p += p; sum_sq += p * p;
      }
      int cur_rank = 1;
      double pref = 0.0, S = 0.0, sum_r2 = 0.0;
      for (std::size_t k = 0; k < m; ++k) {
        if (k > 0 && ph_p[ord[k]] != ph_p[ord[k - 1]]) cur_rank = static_cast<int>(k) + 1;
        const int oi = ord[k];
        rk_p[oi] = cur_rank;
        const double p = ph_p[oi];
        const double rk = (2.0 * static_cast<double>(k) - dm) * p + tot_p - 2.0 * pref;
        rs_p[oi] = rk; S += rk; sum_r2 += rk * rk; pref += p;
      }
      const long double T_BB = 2.0L * dm * sum_sq - 2.0L * tot_p * tot_p;
      const long double frob2 = T_BB - (2.0L / (dm - 2.0L)) * sum_r2 +
        (static_cast<long double>(S) * S) / ((dm - 1.0L) * (dm - 2.0L));
      if (frob2 > 0.0L && std::isfinite(static_cast<double>(frob2))) {
        S_tmp[idx] = S;
        N_tmp[idx] = std::sqrt(static_cast<double>(frob2));
        ok[idx] = 1;
      }
    }
  }
  fy.orig_cols.clear(); fy.S.clear(); fy.norm.clear();
  std::size_t w = 0;
  for (std::size_t idx = 0; idx < ne; ++idx) {
    if (ok[idx]) {
      if (w != idx) {
        std::memcpy(fy.phi.get() + w * m, fy.phi.get() + idx * m, m * sizeof(double));
        std::memcpy(fy.rank.get() + w * m, fy.rank.get() + idx * m, m * sizeof(int));
        std::memcpy(fy.rsum.get() + w * m, fy.rsum.get() + idx * m, m * sizeof(double));
      }
      fy.orig_cols.push_back(static_cast<int>(elig[idx] + 1));
      fy.S.push_back(S_tmp[idx]);
      fy.norm.push_back(N_tmp[idx]);
      ++w;
    }
  }
  fy.n_valid = w;
}

// Fast SSE2 double inner loop + long double final combine
inline double score_v4b(const int* ord_x, const double* th_x, const double* rs_x,
                        double Sx, double nx,
                        const double* ph_y, const int* rk_y, const double* rs_y,
                        double Sy, double ny,
                        int m_int, BITNode* bit) {
  std::memset(bit, 0, static_cast<std::size_t>(m_int + 1) * sizeof(BITNode));
  double T1_half = 0.0, T2 = 0.0;
  double tot_x = 0.0, tot_y = 0.0, tot_xy = 0.0;

  for (int i = 0; i < m_int; ++i) {
    const int oi = ord_x[i];
    const double xi = th_x[i];
    const double yi = ph_y[oi];
    const int ry = rk_y[oi];
    T2 += rs_x[i] * rs_y[oi];

    int c_le = 0;
    double x_le = 0.0, y_le = 0.0, xy_le = 0.0;
    for (int idx = ry; idx > 0; idx -= idx & -idx) {
      const BITNode& nd = bit[idx];
      c_le += nd.c; x_le += nd.x; y_le += nd.y; xy_le += nd.xy;
    }
    const double xy = xi * yi;
    T1_half += xy * static_cast<double>(2 * c_le - i)
             - xi * (2.0 * y_le - tot_y)
             - yi * (2.0 * x_le - tot_x)
             + (2.0 * xy_le - tot_xy);

    for (int idx = ry; idx <= m_int; idx += idx & -idx) {
      BITNode& nd = bit[idx];
      nd.c += 1; nd.x += xi; nd.y += yi; nd.xy += xy;
    }
    tot_x += xi; tot_y += yi; tot_xy += xy;
  }

  const long double dm = static_cast<long double>(m_int);
  const long double inner = 2.0L * static_cast<long double>(T1_half)
    - (2.0L / (dm - 2.0L)) * static_cast<long double>(T2)
    + (static_cast<long double>(Sx) * static_cast<long double>(Sy)) /
      ((dm - 1.0L) * (dm - 2.0L));
  return static_cast<double>(inner / (static_cast<long double>(nx) *
                                      static_cast<long double>(ny)));
}
} // namespace stage7

// [[Rcpp::export]]
Rcpp::List screen_v4b_fast_cpp(const arma::mat& x, const arma::mat& y,
                               const arma::vec& sx, const arma::vec& sy,
                               int s, int threads) {
  using namespace stage7;
  const auto t_total = Clock::now();
  const std::size_t m = x.n_rows;
  int workers = threads;
#ifdef _OPENMP
  workers = std::min(workers, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  workers = 1;
#endif

  const auto t_fill = Clock::now();
  FlatX fx; FlatY fy;
  prepare_x(x, sx, workers, fx);
  prepare_y(y, sy, workers, fy);
  const double fill_ms = ms_since(t_fill);

  const std::size_t na = fx.n_valid, nb = fy.n_valid;
  const auto tasks = static_cast<std::int64_t>(na) * static_cast<std::int64_t>(nb);
  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);
  int threads_used = 1;
  const int m_int = static_cast<int>(m);

  const auto t_score = Clock::now();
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
    std::vector<BITNode> bit(m + 1);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (std::int64_t k = 0; k < tasks; ++k) {
      const auto row = static_cast<std::size_t>(k / nb);
      const auto col = static_cast<std::size_t>(k % nb);
      const double sc = score_v4b(
        fx.ord.get() + row * m, fx.theta.get() + row * m, fx.rsum.get() + row * m,
        fx.S[row], fx.norm[row],
        fy.phi.get() + col * m, fy.rank.get() + col * m, fy.rsum.get() + col * m,
        fy.S[col], fy.norm[col], m_int, bit.data());
      keep_best(heap, {sc, fx.orig_cols[row], fy.orig_cols[col]}, s);
    }
  }
  const double score_ms = ms_since(t_score);

  Heap best; best.reserve(s);
  for (const auto& h : heaps)
    for (const auto& pair : h) keep_best(best, pair, s);
  std::sort(best.begin(), best.end(), Better{});
  Rcpp::IntegerVector ix(s), iy(s);
  Rcpp::NumericVector scores(s);
  for (int k = 0; k < s; ++k) {
    ix[k] = best[k].x; iy[k] = best[k].y; scores[k] = best[k].score;
  }
  const double mem_bytes =
    static_cast<double>(na + nb) * (m * (sizeof(int) + 2 * sizeof(double))) +
    static_cast<double>(threads_used) * ((m + 1) * sizeof(BITNode));
  return Rcpp::List::create(
    Rcpp::Named("pairs") = Rcpp::DataFrame::create(
      Rcpp::Named("x") = ix, Rcpp::Named("y") = iy, Rcpp::Named("ipc2") = scores),
    Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("fill_ms") = fill_ms,
    Rcpp::Named("score_ms") = score_ms,
    Rcpp::Named("total_screen_ms") = ms_since(t_total),
    Rcpp::Named("mem_mb") = mem_bytes / (1024.0 * 1024.0));
}
