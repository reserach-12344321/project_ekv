#pragma once
// Block-triangular LU for a sparse matrix whose directed graph (row i depends
// on column j when A(i, j) != 0) splits into small strongly connected
// components. The Rosenbrock matrix W = C_ff/(h gamma) - A G of a feed-forward
// circuit is the motivating case: a gate's output depends on its inputs but
// not the other way round, so the only cycles are inside one cell (a NAND's
// output and intermediate node), and in topological order W is block lower
// triangular with 2 x 2 diagonal blocks. An LU on the symmetrized pattern
// (sparse_lu.hpp) cannot see this and fills in; this one has no fill at all:
// the factors are the dense LU of each diagonal block and the off-block
// entries of A as they are.
//
// analyze() runs Tarjan's algorithm once per pattern and orders the blocks so
// that every block depends only on earlier ones, level by level (a block's
// level is one more than the deepest block it depends on), so that consecutive
// blocks are independent and the processor overlaps their dependency chains:
// the sweep is latency-bound, not throughput-bound. factorize() refactorizes
// the diagonal blocks (partial pivoting inside a block, a pivot-size check that
// reports failure as in StaticSparseLU) and keeps the pivots' reciprocals;
// solve() is one forward sweep over the blocks. A matrix with a single
// component degenerates to a dense LU of the whole matrix, so the caller
// compares n_entries() with the alternatives' storage and picks the cheaper
// factorization.

#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ekv::linalg {

template <class T>
class BlockTriangularLU {
 public:
  using Sparse = Eigen::SparseMatrix<T>;

  // Symbolic analysis of the pattern of `a` (values ignored).
  void analyze(const Sparse& a) {
    n_ = int(a.cols());
    std::vector<std::vector<int>> adj(n_);  // row -> the columns it depends on
    for (int j = 0; j < n_; ++j)
      for (typename Sparse::InnerIterator it(a, j); it; ++it)
        if (int(it.row()) != j) adj[it.row()].push_back(j);
    // Tarjan's strongly connected components, iterative. A component is
    // emitted only after every component it depends on, which is the order
    // that makes the permuted matrix block lower triangular.
    std::vector<int> idx(n_, -1), low(n_, 0), stack;
    std::vector<char> on(n_, 0);
    std::vector<std::pair<int, int>> call;  // (node, next edge)
    int counter = 0;
    std::vector<std::vector<int>> sccs;  // in emission order: dependencies first
    std::vector<int> scc_of(n_, -1);
    for (int root = 0; root < n_; ++root) {
      if (idx[root] >= 0) continue;
      idx[root] = low[root] = counter++;
      stack.push_back(root);
      on[root] = 1;
      call.emplace_back(root, 0);
      while (!call.empty()) {
        const int v = call.back().first;
        int& pos = call.back().second;
        if (pos < int(adj[v].size())) {
          const int u = adj[v][pos++];
          if (idx[u] < 0) {
            idx[u] = low[u] = counter++;
            stack.push_back(u);
            on[u] = 1;
            call.emplace_back(u, 0);
          } else if (on[u]) {
            low[v] = std::min(low[v], idx[u]);
          }
        } else {
          if (low[v] == idx[v]) {
            sccs.emplace_back();
            int u;
            do {
              u = stack.back();
              stack.pop_back();
              on[u] = 0;
              scc_of[u] = int(sccs.size()) - 1;
              sccs.back().push_back(u);
            } while (u != v);
          }
          call.pop_back();
          if (!call.empty()) {
            const int p = call.back().first;
            low[p] = std::min(low[p], low[v]);
          }
        }
      }
    }
    // level of a component: one more than the deepest component it depends on. Emission order has
    // dependencies first, so one pass suffices. Blocks are then laid out level by level (stable), which
    // keeps the lower triangular form and puts independent blocks next to each other.
    const int nb = int(sccs.size());
    std::vector<int> level(nb, 0);
    for (int b = 0; b < nb; ++b)
      for (int v : sccs[b])
        for (int u : adj[v])
          if (scc_of[u] != b) level[b] = std::max(level[b], level[scc_of[u]] + 1);
    std::vector<int> order(nb);
    for (int b = 0; b < nb; ++b) order[b] = b;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return level[a] < level[b]; });
    perm_.clear();
    blk_start_.assign(1, 0);
    blk_of_.assign(n_, -1);
    n_levels_ = nb ? level[order.back()] + 1 : 0;
    for (int k = 0; k < nb; ++k) {
      for (int v : sccs[order[k]]) {
        blk_of_[v] = k;
        perm_.push_back(v);
      }
      blk_start_.push_back(int(perm_.size()));
    }
    pinv_.assign(n_, -1);
    for (int k = 0; k < n_; ++k) pinv_[perm_[k]] = k;
    // dense diagonal blocks: source index of each entry in A's value array
    dblk_ptr_.assign(nb + 1, 0);
    max_block_ = 0;
    for (int b = 0; b < nb; ++b) {
      const int k = blk_start_[b + 1] - blk_start_[b];
      dblk_ptr_[b + 1] = dblk_ptr_[b] + k * k;
      max_block_ = std::max(max_block_, k);
    }
    dsrc_.assign(dblk_ptr_[nb], -1);
    std::vector<std::vector<std::pair<int, int>>> rows(n_);  // off-block entries per permuted row: (col position, value index)
    for (int j = 0; j < n_; ++j) {
      for (typename Sparse::InnerIterator it(a, j); it; ++it) {
        const int i = int(it.row()), q = int(&it.value() - a.valuePtr());
        const int b = blk_of_[i];
        if (b == blk_of_[j]) {
          const int k = blk_start_[b + 1] - blk_start_[b];
          dsrc_[dblk_ptr_[b] + (pinv_[i] - blk_start_[b]) * k + (pinv_[j] - blk_start_[b])] = q;
        } else {
          rows[pinv_[i]].emplace_back(pinv_[j], q);  // blk_of_[j] < b by construction
        }
      }
    }
    row_ptr_.assign(n_ + 1, 0);
    col_pos_.clear();
    val_src_.clear();
    for (int r = 0; r < n_; ++r) {
      for (const auto& [c, q] : rows[r]) {
        col_pos_.push_back(c);
        val_src_.push_back(q);
      }
      row_ptr_[r + 1] = int(col_pos_.size());
    }
    off_val_.assign(col_pos_.size(), T(0));
    dfac_.assign(dblk_ptr_[nb], T(0));
    dpiv_.assign(n_, 0);
    dinv_.assign(n_, T(0));
    work_.assign(n_, T(0));
    analyzed_ = true;
  }

  // Numeric factorization of `a` (same pattern as analyzed). False if a pivot
  // is non-finite or smaller than pivot_tol times the largest entry of its
  // column within the block.
  bool factorize(const Sparse& a, T pivot_tol = T(1e-10)) {
    const T* v = a.valuePtr();
    for (std::size_t e = 0; e < val_src_.size(); ++e) off_val_[e] = v[val_src_[e]];
    const int nb = int(blk_start_.size()) - 1;
    for (int b = 0; b < nb; ++b) {
      const int k = blk_start_[b + 1] - blk_start_[b];
      T* M = dfac_.data() + dblk_ptr_[b];
      const int* src = dsrc_.data() + dblk_ptr_[b];
      int* piv = dpiv_.data() + blk_start_[b];
      for (int e = 0; e < k * k; ++e) M[e] = src[e] >= 0 ? v[src[e]] : T(0);
      for (int c = 0; c < k; ++c) {
        T colmax = T(0);
        int p = c;
        for (int r = c; r < k; ++r) {
          const T m = std::abs(M[r * k + c]);
          colmax = std::max(colmax, m);
          if (m > std::abs(M[p * k + c])) p = r;
        }
        piv[c] = p;
        if (p != c)
          for (int e = 0; e < k; ++e) std::swap(M[c * k + e], M[p * k + e]);
        const T d = M[c * k + c];
        if (!(std::abs(d) > pivot_tol * colmax) || !std::isfinite(d)) return false;
        const T inv = T(1) / d;
        dinv_[blk_start_[b] + c] = inv;
        for (int r = c + 1; r < k; ++r) {
          const T f = M[r * k + c] * inv;
          M[r * k + c] = f;
          if (f != T(0))
            for (int e = c + 1; e < k; ++e) M[r * k + e] -= f * M[c * k + e];
        }
      }
    }
    return true;
  }

  // x = A^{-1} b
  void solve(const T* b, T* x) const {
    T* y = work_.data();
    for (int i = 0; i < n_; ++i) y[pinv_[i]] = b[i];
    const int nb = int(blk_start_.size()) - 1;
    for (int bi = 0; bi < nb; ++bi) {
      const int s = blk_start_[bi], k = blk_start_[bi + 1] - s;
      for (int r = s; r < s + k; ++r) {
        T acc = y[r];
        for (int q = row_ptr_[r]; q < row_ptr_[r + 1]; ++q) acc -= off_val_[q] * y[col_pos_[q]];
        y[r] = acc;
      }
      const T* M = dfac_.data() + dblk_ptr_[bi];
      const int* piv = dpiv_.data() + s;
      const T* inv = dinv_.data() + s;
      T* z = y + s;
      if (k == 1) {
        z[0] *= inv[0];
      } else if (k == 2) {
        if (piv[0] == 1) std::swap(z[0], z[1]);
        z[1] = (z[1] - M[2] * z[0]) * inv[1];
        z[0] = (z[0] - M[1] * z[1]) * inv[0];
      } else {
        for (int c = 0; c < k; ++c) {
          if (piv[c] != c) std::swap(z[c], z[piv[c]]);
          for (int r = c + 1; r < k; ++r) z[r] -= M[r * k + c] * z[c];
        }
        for (int c = k - 1; c >= 0; --c) {
          T acc = z[c];
          for (int e = c + 1; e < k; ++e) acc -= M[c * k + e] * z[e];
          z[c] = acc * inv[c];
        }
      }
    }
    for (int i = 0; i < n_; ++i) x[i] = y[pinv_[i]];
  }

  bool analyzed() const { return analyzed_; }
  int size() const { return n_; }
  int n_blocks() const { return int(blk_start_.size()) - 1; }
  int max_block() const { return max_block_; }
  int n_levels() const { return n_levels_; }  // depth of the block dependency graph
  // Stored factor entries: the dense diagonal blocks plus the off-block entries. Comparable with
  // nnz(L) + nnz(U) of a sparse LU or n^2 of a dense one, which is how a caller chooses.
  std::size_t n_entries() const { return std::size_t(dblk_ptr_.empty() ? 0 : dblk_ptr_.back()) + col_pos_.size(); }

 private:
  int n_ = 0, max_block_ = 0, n_levels_ = 0;
  bool analyzed_ = false;
  std::vector<int> perm_, pinv_, blk_start_, blk_of_;
  std::vector<int> row_ptr_, col_pos_, val_src_;
  std::vector<int> dblk_ptr_, dsrc_, dpiv_;
  std::vector<T> off_val_, dfac_, dinv_;
  mutable std::vector<T> work_;
};

}  // namespace ekv::linalg
