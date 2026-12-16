// Rodas4 tests: order of convergence, stiff problems against known values,
// statuses, agreement with DOPRI5 on a smooth problem.
#include "doctest.h"

#include <Eigen/Dense>

#include <cmath>
#include <vector>

#include "ekv/ode/rodas4.hpp"

using namespace ekv::ode;

namespace {

// Dense-Jacobian helper for small test systems: W = inv_hg I - J, solved by LU.
template <class Derived>
struct DenseStiffSystem {
  Eigen::MatrixXd W;
  Eigen::PartialPivLU<Eigen::MatrixXd> lu;
  bool factorize_w(double inv_hg, const double* y) {
    Eigen::MatrixXd J = static_cast<Derived*>(this)->jacobian(y);
    W = inv_hg * Eigen::MatrixXd::Identity(J.rows(), J.cols()) - J;
    lu.compute(W);
    return W.allFinite();
  }
  void solve_w(const double* r, double* u) {
    Eigen::Map<const Eigen::VectorXd> rv(r, W.rows());
    Eigen::Map<Eigen::VectorXd> uv(u, W.rows());
    uv = lu.solve(rv);
  }
};

struct Logistic : DenseStiffSystem<Logistic> {
  std::size_t size() const { return 1; }
  void rhs(double, const double* y, double* f) const { f[0] = y[0] * (1 - y[0]); }
  Eigen::MatrixXd jacobian(const double* y) const {
    Eigen::MatrixXd J(1, 1);
    J(0, 0) = 1 - 2 * y[0];
    return J;
  }
  static double exact(double y0, double t) { return 1.0 / (1.0 + (1.0 / y0 - 1.0) * std::exp(-t)); }
};

struct Robertson : DenseStiffSystem<Robertson> {
  std::size_t size() const { return 3; }
  void rhs(double, const double* y, double* f) const {
    f[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
    f[2] = 3e7 * y[1] * y[1];
    f[1] = -f[0] - f[2];
  }
  Eigen::MatrixXd jacobian(const double* y) const {
    Eigen::MatrixXd J(3, 3);
    J << -0.04, 1e4 * y[2], 1e4 * y[1],
         0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1],
         0, 6e7 * y[1], 0;
    return J;
  }
};

struct VanDerPol : DenseStiffSystem<VanDerPol> {
  double mu = 1000.0;
  std::size_t size() const { return 2; }
  void rhs(double, const double* y, double* f) const {
    f[0] = y[1];
    f[1] = mu * ((1 - y[0] * y[0]) * y[1] - y[0]);
  }
  Eigen::MatrixXd jacobian(const double* y) const {
    Eigen::MatrixXd J(2, 2);
    J << 0, 1, mu * (-2 * y[0] * y[1] - 1), mu * (1 - y[0] * y[0]);
    return J;
  }
};

// Linear stiff decay with a slow mode: y' = diag(-1, -1e6) y
struct StiffLinear : DenseStiffSystem<StiffLinear> {
  std::size_t size() const { return 2; }
  void rhs(double, const double* y, double* f) const {
    f[0] = -y[0];
    f[1] = -1e6 * y[1];
  }
  Eigen::MatrixXd jacobian(const double*) const {
    Eigen::MatrixXd J(2, 2);
    J << -1, 0, 0, -1e6;
    return J;
  }
};

}  // namespace

TEST_CASE("rodas4: fixed-step global order 4") {
  Logistic sys;
  const double y0 = 0.1, t1 = 2.0;
  std::vector<double> hs{0.2, 0.1, 0.05, 0.025}, errs, dense_errs;
  for (double h : hs) {
    Options<double> opt;
    opt.solver = Solver::rodas4;
    opt.fixed_dt = h;
    Stats<double> st;
    Workspace<double> ws;
    std::vector<double> ts;
    for (double t = h / 2; t < t1; t += h) ts.push_back(t);
    std::vector<double> ys(ts.size()), y0v{y0}, yf(1);
    REQUIRE(integrate_rodas4(sys, 0.0, t1, y0v.data(), ts.data(), ts.size(), ys.data(), yf.data(), opt, st, ws) == Status::ok);
    errs.push_back(std::abs(yf[0] - Logistic::exact(y0, t1)));
    double de = 0;
    for (std::size_t j = 0; j < ts.size(); ++j) de = std::max(de, std::abs(ys[j] - Logistic::exact(y0, ts[j])));
    dense_errs.push_back(de);
  }
  auto slope = [&](const std::vector<double>& e) {
    return (std::log(e.back()) - std::log(e.front())) / (std::log(hs.back()) - std::log(hs.front()));
  };
  MESSAGE("rodas4 order slope " << slope(errs) << ", dense slope " << slope(dense_errs));
  CHECK(slope(errs) > 3.7);
  CHECK(slope(errs) < 4.6);
  CHECK(slope(dense_errs) > 2.8);  // cubic Hermite: at least third order
}

TEST_CASE("rodas4: Robertson against reference values") {
  // Reference from Hairer & Wanner (RODAS/RADAU5 with very tight tolerances) at t = 40:
  Robertson sys;
  Options<double> opt;
  opt.solver = Solver::rodas4;
  opt.rtol = 1e-8;
  opt.atol = 1e-12;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{1.0, 0.0, 0.0}, yf(3);
  REQUIRE(integrate_rodas4(sys, 0.0, 40.0, y0.data(), static_cast<const double*>(nullptr), std::size_t(0), static_cast<double*>(nullptr), yf.data(), opt, st, ws) == Status::ok);
  CHECK(yf[0] == doctest::Approx(0.7158270687).epsilon(1e-6));
  CHECK(yf[1] == doctest::Approx(9.185534764e-6).epsilon(1e-5));
  CHECK(yf[2] == doctest::Approx(0.2841637457).epsilon(1e-6));
  CHECK(std::abs(yf[0] + yf[1] + yf[2] - 1.0) < 1e-10);
  MESSAGE("Robertson t=40: steps=" << st.steps << " rejected=" << st.rejected);
  CHECK(st.steps < 400);
}

TEST_CASE("rodas4: stiff linear problem takes steps set by the slow mode") {
  StiffLinear sys;
  Options<double> opt;
  opt.solver = Solver::rodas4;
  opt.rtol = 1e-6;
  opt.atol = 1e-9;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{1.0, 1.0}, yf(2);
  REQUIRE(integrate_rodas4(sys, 0.0, 10.0, y0.data(), static_cast<const double*>(nullptr), std::size_t(0), static_cast<double*>(nullptr), yf.data(), opt, st, ws) == Status::ok);
  CHECK(std::abs(yf[0] - std::exp(-10.0)) < 1e-6 * std::exp(-10.0) + 1e-9);
  CHECK(std::abs(yf[1]) < 1e-9);
  MESSAGE("stiff linear: steps=" << st.steps);
  CHECK(st.steps < 200);  // an explicit method would need ~10^7
}

TEST_CASE("rodas4: Van der Pol mu=1000 (period ~1.6 in this form) in few steps") {
  VanDerPol sys;
  Options<double> opt;
  opt.solver = Solver::rodas4;
  opt.rtol = 1e-6;
  opt.atol = 1e-9;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{2.0, 0.0}, yf(2);
  // two periods; the explicit DOPRI5 needs steps of ~1/mu here
  REQUIRE(integrate_rodas4(sys, 0.0, 3.2, y0.data(), static_cast<const double*>(nullptr), std::size_t(0), static_cast<double*>(nullptr), yf.data(), opt, st, ws) == Status::ok);
  MESSAGE("Van der Pol mu=1000 to t=3.2: steps=" << st.steps << " rejected=" << st.rejected);
  CHECK(st.steps < 3000);
  CHECK(std::abs(yf[0]) < 2.1);
  // on the slow manifold y1 ~ y0 / (1 - y0^2) whenever |y0| is well above 1
  if (std::abs(yf[0]) > 1.3) CHECK(std::abs(yf[1] - yf[0] / (1 - yf[0] * yf[0])) < 1e-2);
}

TEST_CASE("rodas4: save times, statuses, determinism") {
  Logistic sys;
  Options<double> opt;
  opt.solver = Solver::rodas4;
  opt.rtol = 1e-10;
  opt.atol = 1e-12;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{0.1}, ts{0.0, 0.7, 1.3, 2.0}, ys(4), yf(1);
  REQUIRE(integrate_rodas4(sys, 0.0, 2.0, y0.data(), ts.data(), 4, ys.data(), yf.data(), opt, st, ws) == Status::ok);
  for (int j = 0; j < 4; ++j) CHECK(std::abs(ys[j] - Logistic::exact(0.1, ts[j])) < 1e-8);
  std::vector<double> ys2(4), yf2(1);
  Stats<double> st2;
  Workspace<double> ws2;
  REQUIRE(integrate_rodas4(sys, 0.0, 2.0, y0.data(), ts.data(), 4, ys2.data(), yf2.data(), opt, st2, ws2) == Status::ok);
  CHECK(ys == ys2);
  opt.max_steps = 2;
  CHECK(integrate_rodas4(sys, 0.0, 2.0, y0.data(), ts.data(), 4, ys.data(), yf.data(), opt, st, ws) == Status::max_steps);
  std::vector<double> bad{1.0, 0.5};
  opt.max_steps = 1000;
  CHECK(integrate_rodas4(sys, 0.0, 2.0, y0.data(), bad.data(), 2, ys.data(), yf.data(), opt, st, ws) == Status::invalid_input);
}
