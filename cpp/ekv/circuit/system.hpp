#pragma once
// The circuit as an ODE system in charge space:  dq/dt = A I(V(q), V_r).
//
// Per evaluation: V_f = C_ff^{-1}(q - C_fr V_r); two exponentials per
// transistor; scatter of the drain current into the drain and source rows.
// When every slope n is 1 the two exponentials factor into per-node ones,
// exp(polarity v_g) exp(-polarity v_d) and exp(polarity v_g) exp(-polarity v_s), so the
// kernel evaluates two exponentials per node instead of two per transistor and
// gathers products; set_parameters picks that kernel, and the general one
// handles any n. The evaluation at the last right-hand side is kept, so the
// Jacobian at the same state (the start of every Rosenbrock step) costs no
// transistor evaluation.
//
// Rosenbrock W solves: three factorizations are available for the same
// pattern -- dense LU (small F), the static-pattern sparse LU, and the
// block-triangular LU of btf_lu.hpp, which has no fill on feed-forward
// circuits -- and the one with the fewest stored entries is chosen once per
// topology (`w_solver` names it). Eigen's pivoting SparseLU is the fallback
// when a pivot is too small.
//
// Source recording (`set_recorded`): the transistor current into chosen
// regulated nodes is appended to the state as extra components, so the
// integrator carries Q_r = integral of that current since the segment start
// (the charge of the switch that opens the segment is added by solve_segment).
// The charge a source delivered through node r is then the change of the
// plate term (see `plate_term`) minus Q_r; neither part touches the free rows.

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <array>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ekv/circuit/capacitance.hpp"
#include "ekv/circuit/topology.hpp"
#include "ekv/linalg/btf_lu.hpp"
#include "ekv/linalg/sparse_lu.hpp"
#include "ekv/simd/exp.hpp"

namespace ekv::circuit {

template <class T>
class CircuitSystem {
 public:
  static constexpr int W = simd::Width<T>::value;

  CircuitSystem(const Topology& topo, const CapacitanceSolver<T>& cap) : topo_(&topo), cap_(&cap) {
    const std::size_t nt = topo.n_transistors();
    nt_ = nt;
    // transistor arrays are padded to a multiple of the vector width; padding
    // entries point at node 0 with scale 0 and contribute nothing
    nt_pad_ = (nt + W - 1) / W * W;
    term_.assign(nt_pad_ * 4, 0);
    for (std::size_t i = 0; i < nt * 4; ++i) term_[i] = topo.terminals[i];
    polarity_.assign(nt_pad_, T(1));
    for (std::size_t t = 0; t < nt; ++t) polarity_[t] = T(topo.polarity[t]);
    scale_.assign(nt_pad_, T(0));
    for (std::size_t t = 0; t < nt; ++t) scale_[t] = T(1);
    inv_n_.assign(nt_pad_, T(1));
    current_.assign(nt_pad_, T(0));
    e_d_.assign(nt_pad_, T(0));
    e_s_.assign(nt_pad_, T(0));
    // node arrays are padded too, for the per-node exponentials of the unit-slope kernel
    nn_pad_ = (topo.n_nodes() + W - 1) / W * W;
    v_all_.assign(nn_pad_, T(0));
    pm_.assign(2 * nn_pad_, T(0));
    gidx_.assign(nt_pad_, 0);
    didx_.assign(nt_pad_, 0);
    sidx_.assign(nt_pad_, 0);
    for (std::size_t t = 0; t < nt; ++t) {
      // NMOS: e_d = exp(v_g) exp(-v_d); PMOS: e_d = exp(-v_g) exp(v_d). pm_ holds exp(v) for every
      // node followed by exp(-v), so each factor is one gather at a fixed index.
      const std::int32_t s = term_[4 * t], d = term_[4 * t + 1], g = term_[4 * t + 2];
      const std::int32_t neg = std::int32_t(nn_pad_);
      if (topo.polarity[t] > 0) { gidx_[t] = g; didx_[t] = neg + d; sidx_[t] = neg + s; }
      else { gidx_[t] = neg + g; didx_[t] = d; sidx_[t] = s; }
    }
    mutual_.assign(std::size_t(topo.n_free), T(0));
    rhs_buf_.assign(std::size_t(topo.n_free), T(0));
    F_ = std::size_t(topo.n_free);
    eval_q_.assign(F_, T(0));
    build_incidence();
    build_w_pattern();
  }

  // Dense LU is a candidate for W when n_free <= dense_threshold (see choose_w_solver).
  void set_dense_threshold(std::size_t n) {
    dense_threshold_ = n;
    w_mode_chosen_ = false;
  }

  // Which factorization W gets on this topology: "btf", "dense" or "sparse".
  const char* w_solver() {
    if (!w_mode_chosen_) choose_w_solver();
    return w_mode_ == WMode::btf ? "btf" : w_mode_ == WMode::dense ? "dense" : "sparse";
  }

  // True when the unit-slope kernel (per-node exponentials) is in use.
  bool unit_slope_kernel() const { return fast_; }

  // State size: free charges plus one recorded transistor charge per recorded node.
  std::size_t size() const { return F_ + n_rec_; }
  std::size_t n_free() const { return F_; }
  std::size_t n_reg() const { return std::size_t(topo_->n_reg); }
  std::size_t n_recorded() const { return n_rec_; }
  const std::int32_t* recorded_nodes() const { return rec_nodes_.data(); }

  // Append, for each of these regulated nodes (indices into the regulated
  // ordering, 0 .. n_reg-1), the transistor current into the node as a state
  // component. Call before any evaluation; an empty list restores the plain system.
  void set_recorded(const std::int32_t* reg_nodes, std::size_t n) {
    rec_nodes_.assign(reg_nodes, reg_nodes + n);
    n_rec_ = n;
    rec_ptr_.assign(n + 1, 0);
    rec_tid_.clear();
    rec_sign_.clear();
    for (std::size_t i = 0; i < n; ++i) {
      const std::int32_t node = std::int32_t(F_) + reg_nodes[i];
      for (std::size_t t = 0; t < nt_; ++t) {
        if (term_[4 * t + 1] == node) {
          rec_tid_.push_back(std::int32_t(t));
          rec_sign_.push_back(T(1));
        }
        if (term_[4 * t] == node) {
          rec_tid_.push_back(std::int32_t(t));
          rec_sign_.push_back(T(-1));
        }
      }
      rec_ptr_[i + 1] = std::int32_t(rec_tid_.size());
    }
    di_.assign(n ? 4 * nt_ : 0, T(0));
    eval_valid_ = false;
  }

  // out (length n_reg) = C_fr^T v_free, see CapacitanceSolver::plate_term.
  void plate_term(const T* v_free, T* out) const { cap_->plate_term(v_free, out); }

  // Charges the regulated nodes deliver in an instantaneous step dv_reg, see
  // CapacitanceSolver::step_charges.
  void step_charges(const T* dv_reg, T* dv_free, T* dq_reg) const { cap_->step_charges(dv_reg, dv_free, dq_reg); }

  // Per-simulation transistor parameters (length n_transistors each).
  void set_parameters(const T* scale, const T* n) {
    bool unit = true;
    for (std::size_t t = 0; t < nt_; ++t) {
      scale_[t] = scale[t];
      inv_n_[t] = T(1) / n[t];
      if (n[t] != T(1)) unit = false;
    }
    fast_ = unit;
    eval_valid_ = false;
  }

  // Regulated voltages for the segment (length n_reg).
  void set_regulated(const T* v_reg) {
    const std::size_t F = F_;
    for (std::size_t j = 0; j < std::size_t(topo_->n_reg); ++j) v_all_[F + j] = v_reg[j];
    cap_->mutual(v_reg, mutual_.data());
    eval_valid_ = false;
  }

  // Free-node voltages from charges; writes into v_free (length F).
  void voltages(const T* q, T* v_free) const {
    const std::size_t F = F_;
    for (std::size_t i = 0; i < F; ++i) rhs_buf_[i] = q[i] - mutual_[i];
    cap_->solve(rhs_buf_.data(), v_free);
  }

  // Charges from free-node voltages; writes into q (length F).
  void charges(const T* v_free, T* q) const {
    const std::size_t F = F_;
    cap_->multiply(v_free, q);
    for (std::size_t i = 0; i < F; ++i) q[i] += mutual_[i];
  }

  // Evaluate, for every transistor, the two exponentials and the drain current
  // at the full node-voltage vector. Vectorized over blocks of W transistors.
  //   common = polarity ((v_g - v_b) / n + v_b)
  //   e_d = exp(common - polarity v_d),  e_s = exp(common - polarity v_s)
  //   I_d = polarity scale (e_d - e_s)
  void evaluate_transistors(const T* v_all) {
    if (fast_) {
      evaluate_transistors_unit_slope(v_all);
      return;
    }
    // Two blocks per iteration so that two independent exp polynomial chains
    // are in flight (the kernel is FMA-latency bound otherwise). nt_pad_ is a
    // multiple of W; an odd trailing block is handled after the loop.
    std::size_t t0 = 0;
    for (; t0 + 2 * W <= nt_pad_; t0 += 2 * W) {
      evaluate_block(v_all, t0);
      evaluate_block(v_all, t0 + W);
    }
    if (t0 < nt_pad_) evaluate_block(v_all, t0);
  }

  inline void evaluate_block(const T* v_all, std::size_t t0) {
    using V = simd::Vec<T>;
    alignas(32) T lvs[W], lvd[W], lvg[W], lvb[W];
    const std::int32_t* term = term_.data() + 4 * t0;
    for (int l = 0; l < W; ++l) {
      lvs[l] = v_all[term[4 * l]];
      lvd[l] = v_all[term[4 * l + 1]];
      lvg[l] = v_all[term[4 * l + 2]];
      lvb[l] = v_all[term[4 * l + 3]];
    }
    V vs, vd, vg, vb, pol, sc, inv_n;
    std::memcpy(&vs, lvs, sizeof(V));
    std::memcpy(&vd, lvd, sizeof(V));
    std::memcpy(&vg, lvg, sizeof(V));
    std::memcpy(&vb, lvb, sizeof(V));
    std::memcpy(&pol, polarity_.data() + t0, sizeof(V));
    std::memcpy(&sc, scale_.data() + t0, sizeof(V));
    std::memcpy(&inv_n, inv_n_.data() + t0, sizeof(V));
    const V common = pol * ((vg - vb) * inv_n + vb);
    const V ed = simd::exp<T>(common - pol * vd);
    const V es = simd::exp<T>(common - pol * vs);
    const V cur = pol * sc * (ed - es);
    std::memcpy(e_d_.data() + t0, &ed, sizeof(V));
    std::memcpy(e_s_.data() + t0, &es, sizeof(V));
    std::memcpy(current_.data() + t0, &cur, sizeof(V));
  }

  // n == 1 for every transistor: exp(polarity (v_g - v_d)) = exp(polarity v_g) exp(-polarity v_d), so
  // two exponentials per node (free and regulated, padded) and three gathers per transistor.
  // `v_all` must be the padded node array (v_all_).
  void evaluate_transistors_unit_slope(const T* v_all) {
    using V = simd::Vec<T>;
    T* pm = pm_.data();
    for (std::size_t i = 0; i < nn_pad_; i += W) {
      V v;
      std::memcpy(&v, v_all + i, sizeof(V));
      const V ep = simd::exp<T>(v), em = simd::exp<T>(-v);
      std::memcpy(pm + i, &ep, sizeof(V));
      std::memcpy(pm + nn_pad_ + i, &em, sizeof(V));
    }
    std::size_t t0 = 0;
    for (; t0 + 2 * W <= nt_pad_; t0 += 2 * W) {
      evaluate_block_unit_slope(t0);
      evaluate_block_unit_slope(t0 + W);
    }
    if (t0 < nt_pad_) evaluate_block_unit_slope(t0);
  }

  inline void evaluate_block_unit_slope(std::size_t t0) {
    using V = simd::Vec<T>;
    alignas(32) T lg[W], ld[W], ls[W];
    const T* pm = pm_.data();
    const std::int32_t* gi = gidx_.data() + t0;
    const std::int32_t* di = didx_.data() + t0;
    const std::int32_t* si = sidx_.data() + t0;
    for (int l = 0; l < W; ++l) {
      lg[l] = pm[gi[l]];
      ld[l] = pm[di[l]];
      ls[l] = pm[si[l]];
    }
    V g, d, s, pol, sc;
    std::memcpy(&g, lg, sizeof(V));
    std::memcpy(&d, ld, sizeof(V));
    std::memcpy(&s, ls, sizeof(V));
    std::memcpy(&pol, polarity_.data() + t0, sizeof(V));
    std::memcpy(&sc, scale_.data() + t0, sizeof(V));
    const V ed = g * d;
    const V es = g * s;
    const V cur = pol * sc * (ed - es);
    std::memcpy(e_d_.data() + t0, &ed, sizeof(V));
    std::memcpy(e_s_.data() + t0, &es, sizeof(V));
    std::memcpy(current_.data() + t0, &cur, sizeof(V));
  }

  // Drain current of every transistor at the full node-voltage vector (length n_nodes).
  void transistor_currents(const T* v_all, T* out) {
    for (std::size_t i = 0; i < topo_->n_nodes(); ++i) v_all_[i] = v_all[i];
    evaluate_transistors(v_all_.data());
    eval_valid_ = false;
    for (std::size_t t = 0; t < nt_; ++t) out[t] = current_[t];
  }

  // Net current into every node (free and regulated) for the given free
  // voltages, using the regulated voltages set for the segment.
  void node_currents(const T* v_free, T* out) {
    const std::size_t F = F_;
    for (std::size_t i = 0; i < F; ++i) v_all_[i] = v_free[i];
    evaluate_transistors(v_all_.data());
    eval_valid_ = false;
    const std::size_t nn = topo_->n_nodes();
    for (std::size_t i = 0; i < nn; ++i) out[i] = T(0);
    const std::int32_t* term = term_.data();
    for (std::size_t t = 0; t < nt_; ++t) {
      out[term[4 * t + 1]] += current_[t];
      out[term[4 * t]] -= current_[t];
    }
  }

  // Voltages and transistor exponentials at `q`, unless that is where they were last evaluated.
  void ensure_evaluated(const T* q) {
    if (eval_valid_ && std::memcmp(q, eval_q_.data(), F_ * sizeof(T)) == 0) return;
    voltages(q, v_all_.data());
    evaluate_transistors(v_all_.data());
    std::memcpy(eval_q_.data(), q, F_ * sizeof(T));
    eval_valid_ = true;
  }

  void rhs(T /*t*/, const T* q, T* dqdt) {
    const std::size_t F = F_;
    ensure_evaluated(q);
    // per-node gather of incident transistor currents: no read-modify-write
    // chains through memory, unlike a scatter over transistors
    for (std::size_t i = 0; i < F; ++i) {
      T acc = T(0);
      for (std::int32_t k = inc_ptr_[i]; k < inc_ptr_[i + 1]; ++k) acc += inc_sign_[k] * current_[inc_tid_[k]];
      dqdt[i] = acc;
    }
    // recorded regulated nodes: the same gather, appended to the state
    for (std::size_t i = 0; i < n_rec_; ++i) {
      T acc = T(0);
      for (std::int32_t k = rec_ptr_[i]; k < rec_ptr_[i + 1]; ++k) acc += rec_sign_[k] * current_[rec_tid_[k]];
      dqdt[F + i] = acc;
    }
  }

  const T* last_voltages() const { return v_all_.data(); }

  // ---- stiff-solver support ------------------------------------------------
  // The Rosenbrock stages need u = W^{-1} r with W = I/(h gamma) - J and
  // J = d(dq/dt)/dq = A G C_ff^{-1} (G = dI/dV). Writing u = C_ff w turns this
  // into the sparse system (C_ff/(h gamma) - A G) w = r, whose pattern is the
  // union of the capacitor graph and the transistor couplings. C_ff^{-1} is
  // never formed.
  bool factorize_w(T inv_h_gamma, const T* q) {
    h_gamma_ = T(1) / inv_h_gamma;
    ensure_evaluated(q);
    T* vals = w_.valuePtr();
    const std::size_t nnz = std::size_t(w_.nonZeros());
    for (std::size_t i = 0; i < nnz; ++i) vals[i] = T(0);
    const std::vector<T>& cap = cap_->values();
    for (const CapTerm& c : cap_terms_) vals[c.pos] += c.sign * cap[c.k] * inv_h_gamma;
    for (std::size_t t = 0; t < nt_; ++t) {
      const T sc = scale_[t], inv_n = inv_n_[t];
      const T e_d = e_d_[t], e_s = e_s_[t];
      // derivatives of the drain current w.r.t. (v_s, v_d, v_g, v_b)
      const T d[4] = {sc * e_s, -sc * e_d, sc * inv_n * (e_d - e_s), sc * (T(1) - inv_n) * (e_d - e_s)};
      if (n_rec_) {
        for (int c = 0; c < 4; ++c) di_[4 * t + c] = d[c];  // kept for the recorded rows of solve_w
      }
      const JacTerm& jt = jac_terms_[t];
      for (int r = 0; r < 2; ++r) {
        const T row_sign = r == 0 ? T(1) : T(-1);  // drain row +, source row -
        for (int c = 0; c < 4; ++c) {
          const std::int32_t pos = jt.pos[r][c];
          if (pos >= 0) vals[pos] -= row_sign * d[c];
        }
      }
    }
    for (std::size_t i = 0; i < nnz; ++i) {
      if (!std::isfinite(vals[i])) return false;
    }
    if (!w_mode_chosen_) choose_w_solver();
    switch (w_mode_) {
      case WMode::dense:
        w_dense_ = Dense(w_);
        lu_dense_.compute(w_dense_);
        active_ = WMode::dense;
        return true;  // PartialPivLU does not report singularity; NaNs surface in the solution
      case WMode::btf:
        if (btf_.factorize(w_)) {
          active_ = WMode::btf;
          return true;
        }
        break;
      case WMode::sparse:
        if (static_lu_.factorize(w_)) {
          active_ = WMode::sparse;
          return true;
        }
        break;
      case WMode::eigen:
        break;
    }
    // a pivot too small for the no-pivoting factorizations: Eigen's pivoting SparseLU
    ++n_lu_fallbacks_;
    active_ = WMode::eigen;
    if (!w_analyzed_) {
      lu_sparse_.analyzePattern(w_);
      w_analyzed_ = true;
    }
    lu_sparse_.factorize(w_);
    return lu_sparse_.info() == Eigen::Success;
  }

  void solve_w(const T* r, T* u) {
    const std::size_t F = F_;
    if (w_tmp_.size() != Eigen::Index(F)) w_tmp_.resize(Eigen::Index(F));
    switch (active_) {
      case WMode::dense: {
        Eigen::Map<const Vec> rv(r, Eigen::Index(F));
        w_tmp_ = lu_dense_.solve(rv);
        break;
      }
      case WMode::btf:
        btf_.solve(r, w_tmp_.data());
        break;
      case WMode::sparse:
        static_lu_.solve(r, w_tmp_.data());
        break;
      case WMode::eigen: {
        Eigen::Map<const Vec> rv(r, Eigen::Index(F));
        w_tmp_ = lu_sparse_.solve(rv);
        break;
      }
    }
    cap_->multiply(w_tmp_.data(), u);  // u = C_ff w
    // Recorded rows. They feed nothing back, so W is block lower triangular:
    //   u_Q = h gamma (r_Q + (dg/dq) u_q),   (dg/dq) u_q = (dg/dV_f) C_ff^{-1} u_q = (dg/dV_f) w
    // where g is the gathered transistor current into the recorded node and
    // dg/dV_f uses the per-terminal derivatives kept by factorize_w.
    const T* w = w_tmp_.data();
    for (std::size_t i = 0; i < n_rec_; ++i) {
      T acc = r[F + i];
      for (std::int32_t k = rec_ptr_[i]; k < rec_ptr_[i + 1]; ++k) {
        const std::int32_t t = rec_tid_[k];
        const std::int32_t* term = term_.data() + 4 * t;
        T s = T(0);
        for (int c = 0; c < 4; ++c) {
          if (std::size_t(term[c]) < F) s += di_[4 * t + c] * w[term[c]];
        }
        acc += rec_sign_[k] * s;
      }
      u[F + i] = h_gamma_ * acc;
    }
  }

  std::int64_t n_lu_fallbacks() const { return n_lu_fallbacks_; }

 private:
  enum class WMode { dense, btf, sparse, eigen };

  // The factorization with the fewest stored entries: the dense LU (F^2, only when F is within
  // dense_threshold), the static sparse LU (nnz of L and U, with its fill), or the block-triangular LU
  // (its diagonal blocks and the off-block entries of W, no fill). The symbolic analyses are cheap and
  // run once per topology, so the choice is made by measuring rather than by a size rule. Ties keep
  // the established path.
  void choose_w_solver() {
    if (!btf_.analyzed()) btf_.analyze(w_);
    if (!static_lu_.analyzed()) static_lu_.analyze(w_);
    const bool dense_ok = F_ <= dense_threshold_;
    WMode mode = dense_ok ? WMode::dense : WMode::sparse;
    std::size_t best = dense_ok ? F_ * F_ : static_lu_.nnz_l() + static_lu_.nnz_u();
    if (btf_.n_entries() < best) mode = WMode::btf;
    w_mode_ = mode;
    w_mode_chosen_ = true;
  }
  using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  using Sparse = Eigen::SparseMatrix<T>;

  struct CapTerm {
    std::int32_t pos;
    std::int32_t k;
    T sign;
  };
  struct JacTerm {
    std::int32_t pos[2][4];  // [drain row, source row] x [s, d, g, b]; -1 if absent
  };

  // CSR lists of (transistor, sign) incident on each free node.
  void build_incidence() {
    const std::size_t F = F_;
    std::vector<std::vector<std::pair<std::int32_t, T>>> per_node(F);
    for (std::size_t t = 0; t < nt_; ++t) {
      const std::int32_t s_node = term_[4 * t], d_node = term_[4 * t + 1];
      if (std::size_t(d_node) < F) per_node[d_node].emplace_back(std::int32_t(t), T(1));
      if (std::size_t(s_node) < F) per_node[s_node].emplace_back(std::int32_t(t), T(-1));
    }
    inc_ptr_.assign(F + 1, 0);
    inc_tid_.clear();
    inc_sign_.clear();
    for (std::size_t i = 0; i < F; ++i) {
      for (const auto& [t, sign] : per_node[i]) {
        inc_tid_.push_back(t);
        inc_sign_.push_back(sign);
      }
      inc_ptr_[i + 1] = std::int32_t(inc_tid_.size());
    }
  }

  void build_w_pattern() {
    const std::size_t F = F_;
    std::unordered_map<std::int64_t, std::int32_t> index;  // row * F + col -> entry id
    std::vector<std::pair<std::int32_t, std::int32_t>> entries;
    auto entry = [&](std::int32_t row, std::int32_t col) -> std::int32_t {
      const std::int64_t key = std::int64_t(row) * std::int64_t(F) + col;
      auto it = index.find(key);
      if (it != index.end()) return it->second;
      const std::int32_t id = std::int32_t(entries.size());
      index.emplace(key, id);
      entries.emplace_back(row, col);
      return id;
    };
    std::vector<std::tuple<std::int32_t, std::int32_t, T>> cap_raw;  // entry id, k, sign
    for (std::size_t k = 0; k < topo_->n_capacitors(); ++k) {
      const std::int32_t a = topo_->cap_nodes[2 * k], b = topo_->cap_nodes[2 * k + 1];
      const bool af = a < std::int32_t(F), bf = b < std::int32_t(F);
      if (af) cap_raw.emplace_back(entry(a, a), std::int32_t(k), T(1));
      if (bf) cap_raw.emplace_back(entry(b, b), std::int32_t(k), T(1));
      if (af && bf) {
        cap_raw.emplace_back(entry(a, b), std::int32_t(k), T(-1));
        cap_raw.emplace_back(entry(b, a), std::int32_t(k), T(-1));
      }
    }
    std::vector<std::array<std::array<std::int32_t, 4>, 2>> jac_raw(nt_);
    const std::int32_t* term = topo_->terminals.data();
    for (std::size_t t = 0; t < nt_; ++t) {
      const std::int32_t rows[2] = {term[4 * t + 1], term[4 * t]};  // drain, source
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c) {
          const std::int32_t col = term[4 * t + c];
          jac_raw[t][r][c] = (rows[r] < std::int32_t(F) && col < std::int32_t(F)) ? entry(rows[r], col) : -1;
        }
      }
    }
    std::vector<Eigen::Triplet<T>> trip;
    trip.reserve(entries.size());
    for (const auto& e : entries) trip.emplace_back(e.first, e.second, T(1));
    w_.resize(Eigen::Index(F), Eigen::Index(F));
    w_.setFromTriplets(trip.begin(), trip.end());
    w_.makeCompressed();
    // position of each entry in the compressed value array
    std::vector<std::int32_t> pos_of_entry(entries.size(), -1);
    for (Eigen::Index col = 0; col < w_.outerSize(); ++col) {
      for (typename Sparse::InnerIterator it(w_, col); it; ++it) {
        const std::int64_t key = std::int64_t(it.row()) * std::int64_t(F) + it.col();
        pos_of_entry[index.at(key)] = std::int32_t(&it.value() - w_.valuePtr());
      }
    }
    cap_terms_.clear();
    for (const auto& [id, k, sign] : cap_raw) cap_terms_.push_back(CapTerm{pos_of_entry[id], k, sign});
    jac_terms_.resize(nt_);
    for (std::size_t t = 0; t < nt_; ++t) {
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c) {
          const std::int32_t id = jac_raw[t][r][c];
          jac_terms_[t].pos[r][c] = id >= 0 ? pos_of_entry[id] : -1;
        }
      }
    }
  }

  const Topology* topo_;
  const CapacitanceSolver<T>* cap_;
  std::size_t F_ = 0;
  std::size_t nt_ = 0, nt_pad_ = 0;
  std::vector<std::int32_t> term_;  // padded terminals
  std::vector<std::int32_t> inc_ptr_, inc_tid_;
  std::vector<T> inc_sign_;
  std::vector<T> polarity_, scale_, inv_n_, current_, e_d_, e_s_;
  std::vector<T> v_all_, mutual_;  // v_all_ is padded to nn_pad_
  mutable std::vector<T> rhs_buf_;

  // unit-slope kernel: per-node exp(v) then exp(-v), and each transistor's gather indices into it
  bool fast_ = false;
  std::size_t nn_pad_ = 0;
  std::vector<T> pm_;
  std::vector<std::int32_t> gidx_, didx_, sidx_;

  // the state the transistors were last evaluated at (rhs and factorize_w share it)
  std::vector<T> eval_q_;
  bool eval_valid_ = false;

  // source recording
  std::size_t n_rec_ = 0;
  std::vector<std::int32_t> rec_nodes_;          // regulated indices
  std::vector<std::int32_t> rec_ptr_, rec_tid_;  // CSR of incident transistors per recorded node
  std::vector<T> rec_sign_;
  std::vector<T> di_;                            // 4 per transistor: dI_d/d(v_s, v_d, v_g, v_b) at the last factorize_w
  T h_gamma_ = T(0);

  std::size_t dense_threshold_ = 32;
  Sparse w_;
  std::vector<CapTerm> cap_terms_;
  std::vector<JacTerm> jac_terms_;
  Dense w_dense_;
  Eigen::PartialPivLU<Dense> lu_dense_;
  Eigen::SparseLU<Sparse, Eigen::COLAMDOrdering<int>> lu_sparse_;
  bool w_analyzed_ = false;
  linalg::StaticSparseLU<T> static_lu_;
  linalg::BlockTriangularLU<T> btf_;
  WMode w_mode_ = WMode::sparse, active_ = WMode::sparse;
  bool w_mode_chosen_ = false;
  std::int64_t n_lu_fallbacks_ = 0;
  Vec w_tmp_;
};

}  // namespace ekv::circuit
