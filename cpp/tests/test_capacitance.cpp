#include "doctest.h"

#include <vector>

#include "ekv/circuit/capacitance.hpp"

using ekv::circuit::CapacitanceSolver;
using ekv::circuit::Topology;

namespace {
// 3 free nodes (0,1,2), 2 regulated (3,4). Caps: 0-3 (1), 1-3 (2), 2-4 (3), 0-1 (0.5), 1-2 (0.25)
Topology coupled() {
  Topology t;
  t.n_free = 3;
  t.n_reg = 2;
  t.cap_nodes = {0, 3, 1, 3, 2, 4, 0, 1, 1, 2};
  return t;
}
}  // namespace

TEST_CASE("dense and sparse factorizations agree and invert C_ff") {
  Topology t = coupled();
  std::vector<double> cap{1, 2, 3, 0.5, 0.25};
  CapacitanceSolver<double> dense, sparse;
  REQUIRE(dense.factorize(t, cap.data(), 128));
  REQUIRE(sparse.factorize(t, cap.data(), 0));
  CHECK(dense.mode() == CapacitanceSolver<double>::Mode::dense);
  CHECK(sparse.mode() == CapacitanceSolver<double>::Mode::sparse);
  std::vector<double> rhs{0.3, -1.2, 2.0}, v1(3), v2(3), back(3);
  dense.solve(rhs.data(), v1.data());
  sparse.solve(rhs.data(), v2.data());
  for (int i = 0; i < 3; ++i) CHECK(v1[i] == doctest::Approx(v2[i]).epsilon(1e-13));
  dense.multiply(v1.data(), back.data());
  for (int i = 0; i < 3; ++i) CHECK(back[i] == doctest::Approx(rhs[i]).epsilon(1e-13));
  // C_ff by hand: diag = [1+0.5, 2+0.5+0.25, 3+0.25]
  std::vector<double> e{1.0, 0.0, 0.0}, col(3);
  dense.multiply(e.data(), col.data());
  CHECK(col[0] == doctest::Approx(1.5));
  CHECK(col[1] == doctest::Approx(-0.5));
  CHECK(col[2] == doctest::Approx(0.0));
  // mutual: C_fr v_reg with v_reg = (a, b): node0: -1 a, node1: -2 a, node2: -3 b
  std::vector<double> vr{2.0, -1.0}, m(3);
  dense.mutual(vr.data(), m.data());
  CHECK(m[0] == doctest::Approx(-2.0));
  CHECK(m[1] == doctest::Approx(-4.0));
  CHECK(m[2] == doctest::Approx(3.0));
}

TEST_CASE("diagonal fast path and error reporting") {
  Topology t;
  t.n_free = 2;
  t.n_reg = 1;
  t.cap_nodes = {0, 2, 1, 2};
  std::vector<double> cap{2.0, 4.0};
  CapacitanceSolver<double> s;
  REQUIRE(s.factorize(t, cap.data()));
  CHECK(s.mode() == CapacitanceSolver<double>::Mode::diagonal);
  std::vector<double> rhs{1.0, 1.0}, v(2);
  s.solve(rhs.data(), v.data());
  CHECK(v[0] == doctest::Approx(0.5));
  CHECK(v[1] == doctest::Approx(0.25));
  std::vector<double> bad{2.0, -1.0};
  CHECK_FALSE(s.factorize(t, bad.data()));
  CHECK(s.error().find("positive") != std::string::npos);
  Topology floating;
  floating.n_free = 2;
  floating.n_reg = 1;
  floating.cap_nodes = {0, 2};
  std::vector<double> one{1.0};
  CHECK_FALSE(s.factorize(floating, one.data()));
  CHECK(s.error().find("singular") != std::string::npos);
}

TEST_CASE("float instantiation") {
  Topology t = coupled();
  std::vector<float> cap{1, 2, 3, 0.5f, 0.25f};
  CapacitanceSolver<float> s;
  REQUIRE(s.factorize(t, cap.data(), 128));
  std::vector<float> rhs{1.f, 1.f, 1.f}, v(3), back(3);
  s.solve(rhs.data(), v.data());
  s.multiply(v.data(), back.data());
  for (int i = 0; i < 3; ++i) CHECK(back[i] == doctest::Approx(1.f).epsilon(1e-5));
}
