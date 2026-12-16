#pragma once
// Free-node capacitance matrix: assembly, factorization and solves.
//
//   q = C_ff V_f + C_fr V_r      =>      V_f = C_ff^{-1} (q - C_fr V_r)
//
// Three modes behind one interface: diagonal (no free-free coupling), dense
// Cholesky for small F, sparse Cholesky otherwise. Positive definiteness is
// verified by the factorization; a failure is reported, never thrown.

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ekv/circuit/topology.hpp"

namespace ekv::circuit {

template <class T>
class CapacitanceSolver {
 public:
  enum class Mode { none, diagonal, dense, sparse };
  using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  using Sparse = Eigen::SparseMatrix<T>;

  // Assemble C_ff, C_fr from `cap` (one value per capacitor) and factorize.
  // Returns false (with `error()` set) if C_ff is not symmetric positive
  // definite or a value is not finite/positive.
  bool factorize(const Topology& topo, const T* cap, std::size_t dense_threshold = 32) {
    F_ = std::size_t(topo.n_free);
    R_ = std::size_t(topo.n_reg);
    error_.clear();
    values_.assign(cap, cap + topo.n_capacitors());
    nodes_.assign(topo.cap_nodes.begin(), topo.cap_nodes.end());
    diag_.assign(F_, T(0));
    fr_i_.clear();
    fr_j_.clear();
    fr_c_.clear();
    std::vector<Eigen::Triplet<T>> off;
    bool coupled = false;
    for (std::size_t k = 0; k < topo.n_capacitors(); ++k) {
      const T c = cap[k];
      if (!(c > T(0)) || !std::isfinite(c)) {
        error_ = "capacitance values must be finite and strictly positive";
        mode_ = Mode::none;
        return false;
      }
      const std::size_t a = std::size_t(topo.cap_nodes[2 * k]);
      const std::size_t b = std::size_t(topo.cap_nodes[2 * k + 1]);
      const bool a_free = a < F_, b_free = b < F_;
      if (a_free) diag_[a] += c;
      if (b_free) diag_[b] += c;
      if (a_free && b_free) {
        off.emplace_back(int(a), int(b), -c);
        off.emplace_back(int(b), int(a), -c);
        coupled = true;
      } else if (a_free) {
        fr_i_.push_back(std::int32_t(a));
        fr_j_.push_back(std::int32_t(b - F_));
        fr_c_.push_back(-c);
      } else if (b_free) {
        fr_i_.push_back(std::int32_t(b));
        fr_j_.push_back(std::int32_t(a - F_));
        fr_c_.push_back(-c);
      }
    }
    for (std::size_t i = 0; i < F_; ++i) {
      if (!(diag_[i] > T(0))) {
        error_ = "free node " + std::to_string(i) + " has no capacitance; C_ff is singular";
        mode_ = Mode::none;
        return false;
      }
    }
    if (!coupled) {
      mode_ = Mode::diagonal;
      inv_diag_.resize(F_);
      for (std::size_t i = 0; i < F_; ++i) inv_diag_[i] = T(1) / diag_[i];
      return true;
    }
    for (std::size_t i = 0; i < F_; ++i) off.emplace_back(int(i), int(i), diag_[i]);
    if (F_ <= dense_threshold) {
      mode_ = Mode::dense;
      dense_ = Dense::Zero(Eigen::Index(F_), Eigen::Index(F_));
      for (const auto& t : off) dense_(t.row(), t.col()) += t.value();
      dense_llt_.compute(dense_);
      if (dense_llt_.info() != Eigen::Success) {
        error_ = "C_ff is not positive definite";
        mode_ = Mode::none;
        return false;
      }
    } else {
      mode_ = Mode::sparse;
      sparse_.resize(Eigen::Index(F_), Eigen::Index(F_));
      sparse_.setFromTriplets(off.begin(), off.end());
      sparse_llt_.compute(sparse_);
      if (sparse_llt_.info() != Eigen::Success) {
        error_ = "C_ff is not positive definite";
        mode_ = Mode::none;
        return false;
      }
      extract_factor();
    }
    return true;
  }

  Mode mode() const { return mode_; }
  const std::vector<T>& values() const { return values_; }  // capacitor values of the last factorize
  const std::string& error() const { return error_; }
  std::size_t n_free() const { return F_; }
  std::size_t n_reg() const { return R_; }

  // out = C_fr v_reg  (length F)
  void mutual(const T* v_reg, T* out) const {
    for (std::size_t i = 0; i < F_; ++i) out[i] = T(0);
    for (std::size_t e = 0; e < fr_i_.size(); ++e) out[fr_i_[e]] += fr_c_[e] * v_reg[fr_j_[e]];
  }

  // out = C_fr^T v_free  (length R): out[j] = -sum_f c_jf v_free[f], the part of
  // the plate charge on regulated node j that depends on the free voltages.
  // Its change over a segment (regulated voltages fixed) is the charge that
  // flowed from node j into its capacitors.
  void plate_term(const T* v_free, T* out) const {
    for (std::size_t j = 0; j < R_; ++j) out[j] = T(0);
    for (std::size_t e = 0; e < fr_i_.size(); ++e) out[fr_j_[e]] += fr_c_[e] * v_free[fr_i_[e]];
  }

  // The charge each regulated node delivers into its capacitors when the
  // regulated voltages step by dv_reg (length R) at an instant, the free
  // charges held: the free voltages move by dv_free = -C_ff^{-1} C_fr dv_reg,
  // and node j delivers dq_reg[j] = sum over its capacitors of
  // c (dv_j - dv_other), capacitors to other regulated nodes included (they
  // enter nothing else). dv_free (length F) is written too. Where nothing
  // coupled to a node steps, its dq_reg is exactly zero.
  void step_charges(const T* dv_reg, T* dv_free, T* dq_reg) const {
    mutual(dv_reg, dv_free);
    for (std::size_t i = 0; i < F_; ++i) dv_free[i] = -dv_free[i];
    solve(dv_free, dv_free);
    for (std::size_t j = 0; j < R_; ++j) dq_reg[j] = T(0);
    for (std::size_t k = 0; k < values_.size(); ++k) {
      const std::size_t a = std::size_t(nodes_[2 * k]), b = std::size_t(nodes_[2 * k + 1]);
      const T dva = a < F_ ? dv_free[a] : dv_reg[a - F_];
      const T dvb = b < F_ ? dv_free[b] : dv_reg[b - F_];
      const T d = values_[k] * (dva - dvb);
      if (a >= F_) dq_reg[a - F_] += d;
      if (b >= F_) dq_reg[b - F_] -= d;
    }
  }

  // v = C_ff^{-1} rhs  (length F; rhs and v may alias)
  void solve(const T* rhs, T* v) const {
    switch (mode_) {
      case Mode::diagonal:
        for (std::size_t i = 0; i < F_; ++i) v[i] = rhs[i] * inv_diag_[i];
        break;
      case Mode::dense: {
        Eigen::Map<const Vec> r(rhs, Eigen::Index(F_));
        Eigen::Map<Vec> out(v, Eigen::Index(F_));
        tmp_ = dense_llt_.solve(r);
        out = tmp_;
        break;
      }
      case Mode::sparse:
        sparse_solve(rhs, v);
        break;
      case Mode::none:
        break;
    }
  }

  // q = C_ff v  (length F)
  void multiply(const T* v, T* q) const {
    switch (mode_) {
      case Mode::diagonal:
        for (std::size_t i = 0; i < F_; ++i) q[i] = diag_[i] * v[i];
        break;
      case Mode::dense: {
        Eigen::Map<const Vec> in(v, Eigen::Index(F_));
        Eigen::Map<Vec> out(q, Eigen::Index(F_));
        tmp_ = dense_ * in;
        out = tmp_;
        break;
      }
      case Mode::sparse: {
        Eigen::Map<const Vec> in(v, Eigen::Index(F_));
        Eigen::Map<Vec> out(q, Eigen::Index(F_));
        tmp_ = sparse_ * in;
        out = tmp_;
        break;
      }
      case Mode::none:
        break;
    }
  }

 private:
  // Copy the Cholesky factor (CSC, lower triangular, diagonal first in each
  // column) and the fill-reducing permutation out of Eigen, so that solves are
  // two plain substitution loops without Eigen's per-call overhead.
  void extract_factor() {
    Sparse L = sparse_llt_.matrixL();
    L.makeCompressed();
    const Eigen::Index n = L.cols();
    l_outer_.assign(L.outerIndexPtr(), L.outerIndexPtr() + n + 1);
    l_inner_.assign(L.innerIndexPtr(), L.innerIndexPtr() + L.nonZeros());
    l_val_.assign(L.valuePtr(), L.valuePtr() + L.nonZeros());
    for (Eigen::Index j = 0; j < n; ++j) {
      // the diagonal must lead each column for the substitution loops below
      if (l_outer_[j] == l_outer_[j + 1] || l_inner_[l_outer_[j]] != j) {
        // fall back: sort so the diagonal comes first (rare; Eigen stores it first)
        for (int k = l_outer_[j]; k < l_outer_[j + 1]; ++k) {
          if (l_inner_[k] == j) {
            std::swap(l_inner_[k], l_inner_[l_outer_[j]]);
            std::swap(l_val_[k], l_val_[l_outer_[j]]);
            break;
          }
        }
      }
    }
    const auto& P = sparse_llt_.permutationP();
    perm_.assign(P.indices().data(), P.indices().data() + P.size());
    // reciprocal diagonal: the substitution loops are latency-bound on the
    // per-column division otherwise
    l_inv_diag_.resize(std::size_t(n));
    for (Eigen::Index j = 0; j < n; ++j) l_inv_diag_[std::size_t(j)] = T(1) / l_val_[l_outer_[j]];
    work_.resize(std::size_t(n));
  }

  // v = C_ff^{-1} rhs via P^T L^{-T} L^{-1} P rhs.
  void sparse_solve(const T* rhs, T* v) const {
    const std::size_t n = F_;
    T* x = work_.data();
    // x = P rhs  (Eigen: (P b)(indices[i]) = b(i))
    for (std::size_t i = 0; i < n; ++i) x[perm_[i]] = rhs[i];
    // forward: L y = x
    for (std::size_t j = 0; j < n; ++j) {
      const int start = l_outer_[j], end = l_outer_[j + 1];
      const T xj = x[j] * l_inv_diag_[j];
      x[j] = xj;
      for (int k = start + 1; k < end; ++k) x[l_inner_[k]] -= l_val_[k] * xj;
    }
    // backward: L^T z = y
    for (std::size_t jj = n; jj-- > 0;) {
      const int start = l_outer_[jj], end = l_outer_[jj + 1];
      T acc = x[jj];
      for (int k = start + 1; k < end; ++k) acc -= l_val_[k] * x[l_inner_[k]];
      x[jj] = acc * l_inv_diag_[jj];
    }
    // v = P^T z
    for (std::size_t i = 0; i < n; ++i) v[i] = x[perm_[i]];
  }

  Mode mode_ = Mode::none;
  std::size_t F_ = 0, R_ = 0;
  std::string error_;
  std::vector<T> diag_, inv_diag_, values_;
  std::vector<std::int32_t> nodes_;  // capacitor node pairs of the last factorize
  std::vector<std::int32_t> fr_i_, fr_j_;
  std::vector<T> fr_c_;
  Dense dense_;
  Eigen::LLT<Dense> dense_llt_;
  Sparse sparse_;
  Eigen::SimplicialLLT<Sparse> sparse_llt_;
  std::vector<int> l_outer_, l_inner_, perm_;
  std::vector<T> l_val_, l_inv_diag_;
  mutable std::vector<T> work_;
  mutable Vec tmp_;
};

}  // namespace ekv::circuit
