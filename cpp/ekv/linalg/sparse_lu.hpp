#pragma once
// Static-pattern sparse LU for matrices with a structurally symmetric
// nonzero pattern (the circuit matrix C_ff/(h gamma) - dI/dV after adding the
// transpose pattern). Meant for repeated refactorization of matrices that
// share one pattern: the symbolic analysis (fill-reducing ordering,
// elimination tree, structures of L and U) runs once, the numeric
// factorization is a left-looking pass over the fixed structure with no
// pivoting, and solves are two substitutions. A pivot-size check reports
// failure so that the caller can fall back to a pivoting solver.
//
// Storage: A is CSC. L is unit lower triangular (CSC, diagonal not stored),
// U is upper triangular (CSC, diagonal last in each column). Because the
// pattern is symmetric, pattern(U(:, j)) == pattern(L(j, :)), so both come
// from the elimination tree of the symmetric pattern (Liu's algorithm, as in
// CSparse's cs_etree / cs_ereach).

#include <Eigen/OrderingMethods>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ekv::linalg {

template <class T>
class StaticSparseLU {
 public:
  using Sparse = Eigen::SparseMatrix<T>;

  // Symbolic analysis of the pattern of `a` (its values are ignored). The
  // pattern must be structurally symmetric; it is symmetrized here anyway.
  void analyze(const Sparse& a) {
    n_ = int(a.cols());
    // symmetric pattern S = pattern(A + A^T), values irrelevant
    Sparse at = a.transpose();
    Sparse s = a + at;
    s.makeCompressed();
    // fill-reducing ordering
    Eigen::AMDOrdering<int> amd;
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> perm;
    amd(s, perm);
    // perm maps original index -> position:  (perm * v)(perm.indices()[i]) = v[i]
    p_.assign(perm.indices().data(), perm.indices().data() + n_);
    pinv_.resize(n_);
    for (int i = 0; i < n_; ++i) pinv_[p_[i]] = i;
    // permuted symmetric pattern C = P S P^T  (row/col i of S becomes p_[i])
    Sparse c(n_, n_);
    {
      std::vector<Eigen::Triplet<T>> trip;
      for (int col = 0; col < n_; ++col)
        for (typename Sparse::InnerIterator it(s, col); it; ++it) trip.emplace_back(p_[it.row()], p_[col], T(1));
      c.setFromTriplets(trip.begin(), trip.end());
      c.makeCompressed();
    }
    // elimination tree of C (symmetric): parent[]
    parent_.assign(n_, -1);
    std::vector<int> ancestor(n_, -1);
    for (int k = 0; k < n_; ++k) {
      for (typename Sparse::InnerIterator it(c, k); it; ++it) {
        int i = int(it.row());
        if (i >= k) continue;
        // path from i to the root, with path compression
        while (i != -1 && i < k) {
          const int inext = ancestor[i];
          ancestor[i] = k;
          if (inext == -1) parent_[i] = k;
          i = inext;
        }
      }
    }
    // row patterns of L (== column patterns of U): reach of A(0:k, k) in the etree
    std::vector<std::vector<int>> urow(n_);  // urow[k] = indices j < k with U(j,k) != 0, sorted
    std::vector<int> mark(n_, -1), stack;
    for (int k = 0; k < n_; ++k) {
      mark[k] = k;
      std::vector<int> reach;
      for (typename Sparse::InnerIterator it(c, k); it; ++it) {
        int i = int(it.row());
        if (i >= k) continue;
        stack.clear();
        while (mark[i] != k) {
          stack.push_back(i);
          mark[i] = k;
          i = parent_[i];
        }
        reach.insert(reach.end(), stack.begin(), stack.end());
      }
      std::sort(reach.begin(), reach.end());
      urow[k] = std::move(reach);
    }
    // U columns: entries (j, k) for j in urow[k], then the diagonal
    u_ptr_.assign(n_ + 1, 0);
    for (int k = 0; k < n_; ++k) u_ptr_[k + 1] = u_ptr_[k] + int(urow[k].size()) + 1;
    u_idx_.resize(u_ptr_[n_]);
    for (int k = 0; k < n_; ++k) {
      int q = u_ptr_[k];
      for (int j : urow[k]) u_idx_[q++] = j;
      u_idx_[q] = k;  // diagonal last
    }
    // L columns: L(k, j) != 0 for j in urow[k], i.e. column j gets row k
    l_ptr_.assign(n_ + 1, 0);
    for (int k = 0; k < n_; ++k)
      for (int j : urow[k]) ++l_ptr_[j + 1];
    for (int j = 0; j < n_; ++j) l_ptr_[j + 1] += l_ptr_[j];
    l_idx_.resize(l_ptr_[n_]);
    {
      std::vector<int> fill(l_ptr_.begin(), l_ptr_.end() - 1);
      for (int k = 0; k < n_; ++k)
        for (int j : urow[k]) l_idx_[fill[j]++] = k;  // rows in increasing order
    }
    l_val_.assign(l_idx_.size(), T(0));
    u_val_.assign(u_idx_.size(), T(0));
    // scatter map from A's entries (in A's CSC order) to permuted (row, col)
    a_row_.clear();
    a_col_.clear();
    for (int col = 0; col < n_; ++col)
      for (typename Sparse::InnerIterator it(a, col); it; ++it) {
        a_row_.push_back(p_[it.row()]);
        a_col_.push_back(p_[col]);
      }
    // A entries grouped by permuted column for the numeric pass
    col_start_.assign(n_ + 1, 0);
    for (std::size_t e = 0; e < a_col_.size(); ++e) ++col_start_[a_col_[e] + 1];
    for (int j = 0; j < n_; ++j) col_start_[j + 1] += col_start_[j];
    col_entry_.resize(a_col_.size());
    {
      std::vector<int> fill(col_start_.begin(), col_start_.end() - 1);
      for (int e = 0; e < int(a_col_.size()); ++e) col_entry_[fill[a_col_[e]]++] = e;
    }
    x_.assign(n_, T(0));
    work_.assign(n_, T(0));
    analyzed_ = true;
  }

  // Numeric factorization of `a` (same pattern as analyzed). Returns false if
  // a pivot is non-finite or smaller than pivot_tol times the largest entry of
  // its column; the factors are then unusable.
  bool factorize(const Sparse& a, T pivot_tol = T(1e-10)) {
    const T* aval = a.valuePtr();
    T* x = x_.data();
    for (int j = 0; j < n_; ++j) {
      // scatter permuted column j of A into x (dense work vector)
      for (int q = u_ptr_[j]; q < u_ptr_[j + 1]; ++q) x[u_idx_[q]] = T(0);
      for (int q = l_ptr_[j]; q < l_ptr_[j + 1]; ++q) x[l_idx_[q]] = T(0);
      T colmax = T(0);
      for (int q = col_start_[j]; q < col_start_[j + 1]; ++q) {
        const int e = col_entry_[q];
        x[a_row_[e]] += aval[e];
        colmax = std::max(colmax, std::abs(aval[e]));
      }
      // left-looking: for each k in pattern(U(:, j)) in increasing order,
      // u_kj = x[k]; x -= L(:, k) u_kj
      for (int q = u_ptr_[j]; q < u_ptr_[j + 1] - 1; ++q) {
        const int k = u_idx_[q];
        const T ukj = x[k];
        u_val_[q] = ukj;
        for (int r = l_ptr_[k]; r < l_ptr_[k + 1]; ++r) x[l_idx_[r]] -= l_val_[r] * ukj;
      }
      const T pivot = x[j];
      u_val_[u_ptr_[j + 1] - 1] = pivot;
      if (!(std::abs(pivot) > pivot_tol * colmax) || !std::isfinite(pivot)) return false;
      const T inv = T(1) / pivot;
      for (int q = l_ptr_[j]; q < l_ptr_[j + 1]; ++q) l_val_[q] = x[l_idx_[q]] * inv;
    }
    return true;
  }

  // x = A^{-1} b
  void solve(const T* b, T* out) const {
    T* w = work_.data();
    for (int i = 0; i < n_; ++i) w[p_[i]] = b[i];
    // forward: L y = w (unit diagonal), column-oriented
    for (int j = 0; j < n_; ++j) {
      const T yj = w[j];
      for (int q = l_ptr_[j]; q < l_ptr_[j + 1]; ++q) w[l_idx_[q]] -= l_val_[q] * yj;
    }
    // backward: U z = y, column-oriented (diagonal is the last entry of each column)
    for (int j = n_ - 1; j >= 0; --j) {
      const int last = u_ptr_[j + 1] - 1;
      const T zj = w[j] / u_val_[last];
      w[j] = zj;
      for (int q = u_ptr_[j]; q < last; ++q) w[u_idx_[q]] -= u_val_[q] * zj;
    }
    for (int i = 0; i < n_; ++i) out[i] = w[p_[i]];
  }

  bool analyzed() const { return analyzed_; }
  int size() const { return n_; }
  std::size_t nnz_l() const { return l_idx_.size(); }
  std::size_t nnz_u() const { return u_idx_.size(); }

 private:
  int n_ = 0;
  bool analyzed_ = false;
  std::vector<int> p_, pinv_, parent_;
  std::vector<int> u_ptr_, u_idx_, l_ptr_, l_idx_;
  std::vector<T> u_val_, l_val_;
  std::vector<int> a_row_, a_col_, col_start_, col_entry_;
  std::vector<T> x_;
  mutable std::vector<T> work_;
};

}  // namespace ekv::linalg
