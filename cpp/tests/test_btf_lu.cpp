#include "doctest.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

#include "ekv/linalg/btf_lu.hpp"
#include "ekv/linalg/sparse_lu.hpp"

using ekv::linalg::BlockTriangularLU;
using Sparse = Eigen::SparseMatrix<double>;

// A block lower triangular matrix with the given diagonal block sizes (dense, diagonally dominant
// blocks; a few entries below the blocks), rows and columns then scrambled by a random permutation.
static Sparse scrambled_block_triangular(const std::vector<int>& sizes, int extra_per_row, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  const int n = std::accumulate(sizes.begin(), sizes.end(), 0);
  std::vector<int> block(n);
  std::vector<std::vector<int>> members;
  for (int b = 0, i = 0; b < int(sizes.size()); ++b) {
    members.emplace_back();
    for (int k = 0; k < sizes[b]; ++k, ++i) { block[i] = b; members.back().push_back(i); }
  }
  std::vector<Eigen::Triplet<double>> t;
  std::vector<double> diag(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j : members[block[i]]) {                           // dense diagonal block
      if (j == i) continue;
      const double a = val(rng);
      t.emplace_back(i, j, a);
      diag[i] += std::abs(a);
    }
    if (block[i] > 0) {                                          // dependencies on earlier blocks only
      std::uniform_int_distribution<int> col(0, members[block[i] - 1].back());
      for (int e = 0; e < extra_per_row; ++e) t.emplace_back(i, col(rng), val(rng));
    }
  }
  for (int i = 0; i < n; ++i) t.emplace_back(i, i, diag[i] + 1.0);
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  std::shuffle(p.begin(), p.end(), rng);
  std::vector<Eigen::Triplet<double>> scrambled;
  for (const auto& e : t) scrambled.emplace_back(p[e.row()], p[e.col()], e.value());
  Sparse a(n, n);
  a.setFromTriplets(scrambled.begin(), scrambled.end());
  a.makeCompressed();
  return a;
}

TEST_CASE("block-triangular LU finds the blocks under a scrambled order and solves exactly") {
  for (unsigned seed : {1u, 2u, 3u, 4u}) {
    std::mt19937 rng(seed);
    std::vector<int> sizes;
    for (int b = 0; b < 40; ++b) sizes.push_back(1 + int(rng() % 4));
    Sparse a = scrambled_block_triangular(sizes, 3, seed);
    const int n = int(a.cols());
    BlockTriangularLU<double> lu;
    lu.analyze(a);
    // every generated block is a strongly connected component (dense blocks) and nothing joins them
    CHECK(lu.n_blocks() == int(sizes.size()));
    CHECK(lu.max_block() == *std::max_element(sizes.begin(), sizes.end()));
    CHECK(lu.n_levels() >= 1);
    CHECK(lu.n_levels() <= int(sizes.size()));
    REQUIRE(lu.factorize(a));
    Eigen::VectorXd b = Eigen::VectorXd::Random(n), x(n);
    lu.solve(b.data(), x.data());
    CHECK((a * x - b).norm() / b.norm() < 1e-12);
    // refactorize with new values on the same pattern
    Sparse a2 = a;
    for (int k = 0; k < a2.nonZeros(); ++k) a2.valuePtr()[k] *= 1.0 + 0.1 * ((k * 7919) % 13) / 13.0;
    REQUIRE(lu.factorize(a2));
    lu.solve(b.data(), x.data());
    CHECK((a2 * x - b).norm() / b.norm() < 1e-12);
    // agrees with the static sparse LU
    ekv::linalg::StaticSparseLU<double> ref;
    ref.analyze(a2);
    REQUIRE(ref.factorize(a2));
    Eigen::VectorXd xr(n);
    ref.solve(b.data(), xr.data());
    CHECK((x - xr).norm() / xr.norm() < 1e-12);
    // no fill: the factors hold exactly the block entries and the off-block entries of A
    std::size_t expect = std::size_t(a.nonZeros());
    for (int s : sizes) expect += std::size_t(s * s);
    for (int i = 0; i < n; ++i) expect -= 1;        // the diagonal is counted in the blocks
    std::size_t in_block = 0;
    for (int s : sizes) in_block += std::size_t(s * (s - 1));   // off-diagonal in-block entries of A
    CHECK(lu.n_entries() == expect - in_block);
  }
}

TEST_CASE("a strongly connected matrix is one dense block and still solves") {
  std::mt19937 rng(7);
  const int n = 12;
  std::vector<Eigen::Triplet<double>> t;
  for (int i = 0; i < n; ++i) {
    t.emplace_back(i, i, 5.0);
    t.emplace_back(i, (i + 1) % n, 1.0);     // a ring: every node reaches every other
    t.emplace_back(i, (i + 5) % n, 0.5);
  }
  Sparse a(n, n);
  a.setFromTriplets(t.begin(), t.end());
  a.makeCompressed();
  BlockTriangularLU<double> lu;
  lu.analyze(a);
  CHECK(lu.n_blocks() == 1);
  CHECK(lu.max_block() == n);
  CHECK(lu.n_levels() == 1);
  CHECK(lu.n_entries() == std::size_t(n * n));
  REQUIRE(lu.factorize(a));
  Eigen::VectorXd b = Eigen::VectorXd::Random(n), x(n);
  lu.solve(b.data(), x.data());
  CHECK((a * x - b).norm() / b.norm() < 1e-12);
}

TEST_CASE("a zero pivot inside a block is reported") {
  std::vector<Eigen::Triplet<double>> t = {{0, 0, 1.0}, {1, 1, 0.0}, {1, 0, 2.0}};
  Sparse a(2, 2);
  a.setFromTriplets(t.begin(), t.end());
  a.makeCompressed();
  BlockTriangularLU<double> lu;
  lu.analyze(a);
  CHECK(lu.n_blocks() == 2);
  CHECK_FALSE(lu.factorize(a));
}

TEST_CASE("blocks are laid out by dependency level, independent blocks adjacent") {
  // two independent chains a0 -> a1 -> a2 and b0 -> b1 -> b2 (row depends on column), 1 x 1 blocks
  std::vector<Eigen::Triplet<double>> t;
  for (int i = 0; i < 6; ++i) t.emplace_back(i, i, 2.0);
  t.emplace_back(1, 0, 0.5); t.emplace_back(2, 1, 0.5);   // chain a: nodes 0, 1, 2
  t.emplace_back(4, 3, 0.5); t.emplace_back(5, 4, 0.5);   // chain b: nodes 3, 4, 5
  Sparse a(6, 6);
  a.setFromTriplets(t.begin(), t.end());
  a.makeCompressed();
  BlockTriangularLU<double> lu;
  lu.analyze(a);
  CHECK(lu.n_blocks() == 6);
  CHECK(lu.n_levels() == 3);
  REQUIRE(lu.factorize(a));
  Eigen::VectorXd b = Eigen::VectorXd::Random(6), x(6);
  lu.solve(b.data(), x.data());
  CHECK((a * x - b).norm() / b.norm() < 1e-14);
}
