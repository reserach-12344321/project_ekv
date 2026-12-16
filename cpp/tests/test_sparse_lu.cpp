#include "doctest.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <random>
#include <vector>

#include "ekv/linalg/sparse_lu.hpp"

using ekv::linalg::StaticSparseLU;
using Sparse = Eigen::SparseMatrix<double>;

// Random structurally symmetric, diagonally dominant matrix with unsymmetric values.
static Sparse random_matrix(int n, int extra_per_row, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_int_distribution<int> col(0, n - 1);
  std::vector<Eigen::Triplet<double>> t;
  std::vector<double> diag(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int e = 0; e < extra_per_row; ++e) {
      int j = col(rng);
      if (j == i) continue;
      double a = val(rng), b = val(rng);
      t.emplace_back(i, j, a);
      t.emplace_back(j, i, b);  // symmetric pattern, different value
      diag[i] += std::abs(a);
      diag[j] += std::abs(b);
    }
  }
  for (int i = 0; i < n; ++i) t.emplace_back(i, i, diag[i] + 1.0);
  Sparse a(n, n);
  a.setFromTriplets(t.begin(), t.end());
  a.makeCompressed();
  return a;
}

TEST_CASE("static sparse LU solves random structurally symmetric systems") {
  for (int n : {1, 2, 7, 50, 400}) {
    for (unsigned seed : {1u, 2u, 3u}) {
      Sparse a = random_matrix(n, 3, seed);
      StaticSparseLU<double> lu;
      lu.analyze(a);
      REQUIRE(lu.factorize(a));
      Eigen::VectorXd b = Eigen::VectorXd::Random(n), x(n);
      lu.solve(b.data(), x.data());
      double res = (a * x - b).norm() / b.norm();
      CHECK(res < 1e-12);
      // refactorize with new values on the same pattern
      Sparse a2 = a;
      for (int k = 0; k < a2.nonZeros(); ++k) a2.valuePtr()[k] *= 1.0 + 0.1 * ((k * 7919) % 13) / 13.0;
      for (int i = 0; i < n; ++i) a2.coeffRef(i, i) += 5.0;
      REQUIRE(lu.factorize(a2));
      lu.solve(b.data(), x.data());
      CHECK((a2 * x - b).norm() / b.norm() < 1e-12);
      // agrees with Eigen's pivoting LU
      Eigen::SparseLU<Sparse> ref;
      ref.compute(a2);
      Eigen::VectorXd xr = ref.solve(b);
      CHECK((x - xr).norm() / xr.norm() < 1e-10);
    }
  }
}

TEST_CASE("static sparse LU reports a bad pivot") {
  Sparse a(2, 2);
  std::vector<Eigen::Triplet<double>> t{{0, 0, 0.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}};
  a.setFromTriplets(t.begin(), t.end());
  a.makeCompressed();
  StaticSparseLU<double> lu;
  lu.analyze(a);
  CHECK_FALSE(lu.factorize(a));  // zero pivot without pivoting
}

TEST_CASE("static sparse LU, float") {
  Sparse ad = random_matrix(60, 2, 9);
  Eigen::SparseMatrix<float> a = ad.cast<float>();
  StaticSparseLU<float> lu;
  lu.analyze(a);
  REQUIRE(lu.factorize(a));
  Eigen::VectorXf b = Eigen::VectorXf::Random(60), x(60);
  lu.solve(b.data(), x.data());
  CHECK((a * x - b).norm() / b.norm() < 1e-5f);
}
