// Stage 3: V4 — Exact O(m log m) 1D IPC screening via Huo-Szekely (2016) /
// Chaudhuri-Hu (2019) using pre-sorted X columns, pre-ranked Y columns, and
// cache-hot 4-field interleaved Fenwick tree (BIT).
// Space complexity: O((p+q) * m) instead of O((p+q) * m^2)!
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace stage3 {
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
  double x;
  double y;
  double xy;
};

struct PreppedX {
  int orig_col;
  std::vector<int> ord;        // indices sorted by ascending theta
  std::vector<double> theta;   // sorted, mean-centered atan(x/sigma)
  std::vector<double> rsum;    // row sums aligned with ord[0..m-1]
  double S;                    // total sum of A
  double norm;                 // Frobenius norm ||A_tilde||_F
};

struct PreppedY {
  int orig_col;
  std::vector<double> phi;     // original observation order, mean-centered atan(y/sigma)
  std::vector<int> rank;       // 1-based compressed rank of phi[i] in 1..m
  std::vector<double> rsum;    // row sums in original observation order
  double S;                    // total sum of B
  double norm;                 // Frobenius norm ||B_tilde||_F
};

inline bool prep_x_col(const double* col_ptr, std::size_t m, double scale,
                       int orig_col, PreppedX& out) {
  const double inv_sigma = 1.0 / std::sqrt(scale);
  std::vector<double> raw(m);
  long double mean = 0.0L;
  for (std::size_t i = 0; i < m; ++i) {
    raw[i] = std::atan(col_ptr[i] * inv_sigma);
    mean += raw[i];
  }
  const double mu = static_cast<double>(mean / static_cast<long double>(m));
  for (std::size_t i = 0; i < m; ++i) raw[i] -= mu;

  out.ord.resize(m);
  std::iota(out.ord.begin(), out.ord.end(), 0);
  std::sort(out.ord.begin(), out.ord.end(), [&](int a, int b) {
    return raw[a] < raw[b];
  });

  out.theta.resize(m);
  out.rsum.resize(m);
  long double pref = 0.0L;
  long double sum_sq_theta = 0.0L;
  for (std::size_t k = 0; k < m; ++k) {
    const double t = raw[out.ord[k]];
    out.theta[k] = t;
    sum_sq_theta += static_cast<long double>(t) * static_cast<long double>(t);
  }
  long double tot_theta = 0.0L;
  for (std::size_t k = 0; k < m; ++k) tot_theta += out.theta[k];

  long double S = 0.0L;
  long double sum_r2 = 0.0L;
  const long double dm = static_cast<long double>(m);
  for (std::size_t k = 0; k < m; ++k) {
    const long double t = out.theta[k];
    const long double rk = (2.0L * static_cast<long double>(k) - dm) * t + tot_theta - 2.0L * pref;
    out.rsum[k] = static_cast<double>(rk);
    S += rk;
    sum_r2 += rk * rk;
    pref += t;
  }
  // T_AA = sum_{i,j} (theta_i - theta_j)^2 = 2 * m * sum(theta_i^2) - 2 * (sum theta_i)^2
  const long double T_AA = 2.0L * dm * sum_sq_theta - 2.0L * tot_theta * tot_theta;
  const long double frob2 = T_AA - (2.0L / (dm - 2.0L)) * sum_r2 +
                            (S * S) / ((dm - 1.0L) * (dm - 2.0L));
  if (!(frob2 > 0.0L) || !std::isfinite(static_cast<double>(frob2))) return false;
  out.orig_col = orig_col;
  out.S = static_cast<double>(S);
  out.norm = std::sqrt(static_cast<double>(frob2));
  return true;
}

inline bool prep_y_col(const double* col_ptr, std::size_t m, double scale,
                       int orig_col, PreppedY& out) {
  const double inv_sigma = 1.0 / std::sqrt(scale);
  out.phi.resize(m);
  long double mean = 0.0L;
  for (std::size_t i = 0; i < m; ++i) {
    out.phi[i] = std::atan(col_ptr[i] * inv_sigma);
    mean += out.phi[i];
  }
  const double mu = static_cast<double>(mean / static_cast<long double>(m));
  for (std::size_t i = 0; i < m; ++i) out.phi[i] -= mu;

  std::vector<int> ord(m);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    return out.phi[a] < out.phi[b];
  });

  out.rank.resize(m);
  out.rsum.resize(m);
  long double tot_phi = 0.0L, sum_sq_phi = 0.0L;
  for (std::size_t k = 0; k < m; ++k) {
    const double p = out.phi[ord[k]];
    tot_phi += p;
    sum_sq_phi += static_cast<long double>(p) * static_cast<long double>(p);
  }
  // Assign identical 1-based rank to tied phi values (handles ties cleanly!)
  int cur_rank = 1;
  long double pref = 0.0L, S = 0.0L, sum_r2 = 0.0L;
  const long double dm = static_cast<long double>(m);
  for (std::size_t k = 0; k < m; ++k) {
    if (k > 0 && out.phi[ord[k]] != out.phi[ord[k - 1]]) cur_rank = static_cast<int>(k) + 1;
    const int orig_i = ord[k];
    out.rank[orig_i] = cur_rank;
    const long double p = out.phi[orig_i];
    const long double rk = (2.0L * static_cast<long double>(k) - dm) * p + tot_phi - 2.0L * pref;
    out.rsum[orig_i] = static_cast<double>(rk);
    S += rk;
    sum_r2 += rk * rk;
    pref += p;
  }
  const long double T_BB = 2.0L * dm * sum_sq_phi - 2.0L * tot_phi * tot_phi;
  const long double frob2 = T_BB - (2.0L / (dm - 2.0L)) * sum_r2 +
                            (S * S) / ((dm - 1.0L) * (dm - 2.0L));
  if (!(frob2 > 0.0L) || !std::isfinite(static_cast<double>(frob2))) return false;
  out.orig_col = orig_col;
  out.S = static_cast<double>(S);
  out.norm = std::sqrt(static_cast<double>(frob2));
  return true;
}

// Compute exact 1D IPC^2 between prepped X column and prepped Y column in O(m log m)
inline double score_nlogn(const PreppedX& px, const PreppedY& py,
                          std::vector<BITNode>& bit) {
  const std::size_t m = px.theta.size();
  std::fill(bit.begin(), bit.end(), BITNode{0, 0.0, 0.0, 0.0});
  const int m_int = static_cast<int>(m);

  long double T1_half = 0.0L;
  long double T2 = 0.0L;
  double tot_x = 0.0, tot_y = 0.0, tot_xy = 0.0;

  for (int i = 0; i < m_int; ++i) {
    const int orig_i = px.ord[i];
    const double xi = px.theta[i];
    const double yi = py.phi[orig_i];
    const int ry = py.rank[orig_i];
    T2 += static_cast<long double>(px.rsum[i]) * static_cast<long double>(py.rsum[orig_i]);

    // Query prefix [1..ry] (all j < i with phi_j <= phi_i)
    int c_le = 0;
    double x_le = 0.0, y_le = 0.0, xy_le = 0.0;
    for (int idx = ry; idx > 0; idx -= idx & -idx) {
      const BITNode& nd = bit[idx];
      c_le += nd.c;
      x_le += nd.x;
      y_le += nd.y;
      xy_le += nd.xy;
    }

    const long double xyi = static_cast<long double>(xi) * static_cast<long double>(yi);
    T1_half += xyi * static_cast<long double>(2 * c_le - i)
             - static_cast<long double>(xi) * static_cast<long double>(2.0 * y_le - tot_y)
             - static_cast<long double>(yi) * static_cast<long double>(2.0 * x_le - tot_x)
             + static_cast<long double>(2.0 * xy_le - tot_xy);

    // Update BIT at ry
    const double xy_d = xi * yi;
    for (int idx = ry; idx <= m_int; idx += idx & -idx) {
      BITNode& nd = bit[idx];
      nd.c += 1;
      nd.x += xi;
      nd.y += yi;
      nd.xy += xy_d;
    }
    tot_x += xi;
    tot_y += yi;
    tot_xy += xy_d;
  }

  const long double dm = static_cast<long double>(m);
  const long double inner = 2.0L * T1_half
    - (2.0L / (dm - 2.0L)) * T2
    + (static_cast<long double>(px.S) * static_cast<long double>(py.S)) /
      ((dm - 1.0L) * (dm - 2.0L));
  return static_cast<double>(inner / (static_cast<long double>(px.norm) *
                                      static_cast<long double>(py.norm)));
}
} // namespace stage3

// [[Rcpp::export]]
Rcpp::List screen_v4_nlogn_cpp(const arma::mat& x, const arma::mat& y,
                               const arma::vec& sx, const arma::vec& sy,
                               int s, int threads) {
  using namespace stage3;
  const auto t_total = Clock::now();
  const std::size_t m = x.n_rows;
  const std::size_t p = x.n_cols, q = y.n_cols;

  int workers = threads;
#ifdef _OPENMP
  workers = std::min(workers, std::min(omp_get_num_procs(), omp_get_thread_limit()));
#else
  workers = 1;
#endif

  const auto t_fill = Clock::now();
  std::vector<PreppedX> px_raw(p);
  std::vector<unsigned char> x_ok(p, 0);
  std::vector<PreppedY> py_raw(q);
  std::vector<unsigned char> y_ok(q, 0);

#ifdef _OPENMP
  #pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
#endif
  for (std::int64_t j = 0; j < static_cast<std::int64_t>(p); ++j) {
    if (std::isfinite(sx[j]) &&
        prep_x_col(x.colptr(j), m, sx[j], static_cast<int>(j + 1), px_raw[j])) {
      x_ok[j] = 1;
    }
  }
#ifdef _OPENMP
  #pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
#endif
  for (std::int64_t j = 0; j < static_cast<std::int64_t>(q); ++j) {
    if (std::isfinite(sy[j]) &&
        prep_y_col(y.colptr(j), m, sy[j], static_cast<int>(j + 1), py_raw[j])) {
      y_ok[j] = 1;
    }
  }
  std::vector<PreppedX> pxs; pxs.reserve(p);
  for (std::size_t j = 0; j < p; ++j) if (x_ok[j]) pxs.push_back(std::move(px_raw[j]));
  std::vector<PreppedY> pys; pys.reserve(q);
  for (std::size_t j = 0; j < q; ++j) if (y_ok[j]) pys.push_back(std::move(py_raw[j]));
  const double fill_ms = ms_since(t_fill);

  const std::size_t na = pxs.size(), nb = pys.size();
  const auto tasks = static_cast<std::int64_t>(na) * static_cast<std::int64_t>(nb);
  std::vector<Heap> heaps(workers);
  for (auto& h : heaps) h.reserve(s);
  int threads_used = 1;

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
      const double sc = score_nlogn(pxs[row], pys[col], bit);
      keep_best(heap, {sc, pxs[row].orig_col, pys[col].orig_col}, s);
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
  Rcpp::DataFrame pairs = Rcpp::DataFrame::create(
    Rcpp::Named("x") = ix, Rcpp::Named("y") = iy, Rcpp::Named("ipc2") = scores);

  // Estimate working memory in MiB: O((p+q) * m)
  const double mem_bytes =
    static_cast<double>(na) * (m * (sizeof(int) + 2 * sizeof(double))) +
    static_cast<double>(nb) * (m * (sizeof(int) + 2 * sizeof(double))) +
    static_cast<double>(threads_used) * ((m + 1) * sizeof(BITNode));

  return Rcpp::List::create(
    Rcpp::Named("pairs") = pairs,
    Rcpp::Named("threads_used") = threads_used,
    Rcpp::Named("fill_ms") = fill_ms,
    Rcpp::Named("score_ms") = score_ms,
    Rcpp::Named("total_screen_ms") = ms_since(t_total),
    Rcpp::Named("mem_mb") = mem_bytes / (1024.0 * 1024.0));
}
