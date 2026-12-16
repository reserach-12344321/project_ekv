// Standalone integrator tests (A1, A2, A4, A5, A7, A8).
#include "doctest.h"

#include <cmath>
#include <vector>

#include "ekv/ode/dopri5.hpp"

using namespace ekv::ode;

namespace {

struct Decay {
  double lambda;
  std::size_t size() const { return 1; }
  void rhs(double, const double* y, double* dydt) const { dydt[0] = -lambda * y[0]; }
};

// Smooth nonlinear problem with a known solution: y' = y (1 - y) (logistic),
// y(t) = 1 / (1 + (1/y0 - 1) e^{-t}).
struct Logistic {
  std::size_t size() const { return 1; }
  void rhs(double, const double* y, double* dydt) const { dydt[0] = y[0] * (1 - y[0]); }
  static double exact(double y0, double t) { return 1.0 / (1.0 + (1.0 / y0 - 1.0) * std::exp(-t)); }
};

struct Oscillator {
  std::size_t size() const { return 2; }
  void rhs(double, const double* y, double* dydt) const {
    dydt[0] = y[1];
    dydt[1] = -y[0];
  }
};

struct VanDerPol {
  double mu;
  std::size_t size() const { return 2; }
  void rhs(double, const double* y, double* dydt) const {
    dydt[0] = y[1];
    dydt[1] = mu * ((1 - y[0] * y[0]) * y[1] - y[0]);
  }
};

struct BlowsUp {
  std::size_t size() const { return 1; }
  void rhs(double t, const double* y, double* dydt) const { dydt[0] = t > 0.5 ? std::nan("") : y[0]; }
};

template <class Sys>
double solve_final(Sys& sys, double t0, double t1, std::vector<double> y0, Options<double> opt, Stats<double>& st) {
  Workspace<double> ws;
  std::vector<double> yf(sys.size());
  Status s = integrate(sys, t0, t1, y0.data(), yf.data(), opt, st, ws);
  REQUIRE(s == Status::ok);
  return yf[0];
}

}  // namespace

TEST_CASE("A1: error and step count scale with rtol on exponential decay") {
  Decay sys{1.5};
  const double t1 = 4.0, exact = std::exp(-1.5 * t1);
  std::vector<double> rtols{1e-3, 1e-6, 1e-9, 1e-12};
  std::vector<double> steps;
  for (double rtol : rtols) {
    Options<double> opt;
    opt.rtol = rtol;
    opt.atol = rtol * 1e-3;
    Stats<double> st;
    double yf = solve_final(sys, 0.0, t1, {1.0}, opt, st);
    CHECK(std::abs(yf - exact) / exact < 100 * rtol);
    steps.push_back(double(st.steps));
  }
  // slope of log(steps) vs log(rtol) should be about -1/5
  double slope = (std::log(steps.back()) - std::log(steps.front())) / (std::log(rtols.back()) - std::log(rtols.front()));
  CHECK(slope < -0.2 + 0.15);
  CHECK(slope > -0.2 - 0.15);
}

TEST_CASE("A2: fixed-step global order 5; dense output error also O(h^5)") {
  // The 4th-order interpolant has local error O(h^5); it does not accumulate,
  // so the error observed at interior points scales like the global error.
  Logistic sys;
  const double y0 = 0.1, t1 = 2.0;
  std::vector<double> hs{0.2, 0.1, 0.05, 0.025};
  std::vector<double> errs, dense_errs;
  for (double h : hs) {
    Options<double> opt;
    opt.fixed_dt = h;
    Stats<double> st;
    Workspace<double> ws;
    // dense output sampled at odd multiples of h/2 (never on a step boundary)
    std::vector<double> ts;
    for (double t = h / 2; t < t1; t += h) ts.push_back(t);
    std::vector<double> ys(ts.size()), y0v{y0}, yf(1);
    REQUIRE(integrate(sys, 0.0, t1, y0v.data(), ts.data(), ts.size(), ys.data(), yf.data(), opt, st, ws) == Status::ok);
    errs.push_back(std::abs(yf[0] - Logistic::exact(y0, t1)));
    double de = 0;
    for (std::size_t j = 0; j < ts.size(); ++j) de = std::max(de, std::abs(ys[j] - Logistic::exact(y0, ts[j])));
    dense_errs.push_back(de);
  }
  auto slope = [&](const std::vector<double>& e) {
    return (std::log(e.back()) - std::log(e.front())) / (std::log(hs.back()) - std::log(hs.front()));
  };
  CHECK(slope(errs) > 4.7);
  CHECK(slope(errs) < 5.5);
  CHECK(slope(dense_errs) > 4.7);
  CHECK(slope(dense_errs) < 5.5);
}

TEST_CASE("A4: save-time handling") {
  Oscillator sys;
  Options<double> opt;
  opt.rtol = 1e-10;
  opt.atol = 1e-12;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{1.0, 0.0}, yf(2);

  SUBCASE("endpoints, duplicates and a fine interior grid") {
    std::vector<double> ts{0.0, 0.0, 0.5};
    for (int j = 1; j <= 2000; ++j) ts.push_back(0.5 + j * 5e-3);  // up to 10.5 (2000*5e-3=10)
    ts.push_back(10.5);
    ts.push_back(10.5);
    std::vector<double> ys(ts.size() * 2);
    REQUIRE(integrate(sys, 0.0, 10.5, y0.data(), ts.data(), ts.size(), ys.data(), yf.data(), opt, st, ws) == Status::ok);
    for (std::size_t j = 0; j < ts.size(); ++j) {
      CHECK(std::abs(ys[2 * j] - std::cos(ts[j])) < 1e-8);
      CHECK(std::abs(ys[2 * j + 1] + std::sin(ts[j])) < 1e-8);
    }
    CHECK(std::abs(yf[0] - std::cos(10.5)) < 1e-8);
    CHECK(st.steps < 2000);  // the fine grid did not force tiny steps
  }
  SUBCASE("no save times, only the final state") {
    REQUIRE(integrate(sys, 0.0, 3.0, y0.data(), yf.data(), opt, st, ws) == Status::ok);
    CHECK(std::abs(yf[0] - std::cos(3.0)) < 1e-8);
  }
  SUBCASE("t0 == t1") {
    std::vector<double> ts{0.0};
    std::vector<double> ys(2);
    REQUIRE(integrate(sys, 0.0, 0.0, y0.data(), ts.data(), 1, ys.data(), yf.data(), opt, st, ws) == Status::ok);
    CHECK(ys[0] == 1.0);
    CHECK(yf[0] == 1.0);
    CHECK(st.rhs_calls == 0);
  }
  SUBCASE("invalid save times are rejected before integrating") {
    std::vector<double> bad1{1.0, 0.5}, bad2{-1.0}, bad3{4.0};
    std::vector<double> ys(4);
    CHECK(integrate(sys, 0.0, 3.0, y0.data(), bad1.data(), 2, ys.data(), yf.data(), opt, st, ws) == Status::invalid_input);
    CHECK(integrate(sys, 0.0, 3.0, y0.data(), bad2.data(), 1, ys.data(), yf.data(), opt, st, ws) == Status::invalid_input);
    CHECK(integrate(sys, 0.0, 3.0, y0.data(), bad3.data(), 1, ys.data(), yf.data(), opt, st, ws) == Status::invalid_input);
    CHECK(integrate(sys, 3.0, 0.0, y0.data(), yf.data(), opt, st, ws) == Status::invalid_input);
    CHECK(st.rhs_calls == 0);
  }
}

TEST_CASE("A5: failure statuses") {
  Options<double> opt;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> yf(2);
  SUBCASE("max_steps returns partial output") {
    Oscillator sys;
    opt.max_steps = 5;
    std::vector<double> y0{1.0, 0.0}, ts{0.0, 100.0}, ys(4, -7.0);
    CHECK(integrate(sys, 0.0, 100.0, y0.data(), ts.data(), 2, ys.data(), yf.data(), opt, st, ws) == Status::max_steps);
    CHECK(ys[0] == 1.0);   // t0 written
    CHECK(ys[2] == -7.0);  // t1 untouched
    CHECK(st.t_reached > 0.0);
    CHECK(st.t_reached < 100.0);
  }
  SUBCASE("NaN in the right-hand side") {
    BlowsUp sys;
    std::vector<double> y0{1.0};
    CHECK(integrate(sys, 0.0, 1.0, y0.data(), yf.data(), opt, st, ws) == Status::non_finite);
  }
  SUBCASE("non-finite initial state") {
    Oscillator sys;
    std::vector<double> y0{std::nan(""), 0.0};
    CHECK(integrate(sys, 0.0, 1.0, y0.data(), yf.data(), opt, st, ws) == Status::non_finite);
  }
}

TEST_CASE("A7: stiff Van der Pol completes (characterization)") {
  VanDerPol sys{100.0};
  Options<double> opt;
  opt.rtol = 1e-6;
  opt.atol = 1e-9;
  Stats<double> st;
  Workspace<double> ws;
  std::vector<double> y0{2.0, 0.0}, yf(2);
  CHECK(integrate(sys, 0.0, 50.0, y0.data(), yf.data(), opt, st, ws) == Status::ok);
  MESSAGE("Van der Pol mu=100, t=50: steps=" << st.steps << " rejected=" << st.rejected);
}

TEST_CASE("A8: determinism") {
  Logistic sys;
  Options<double> opt;
  Stats<double> st1, st2;
  Workspace<double> ws1, ws2;
  std::vector<double> y0{0.1}, ts{0.3, 1.7, 2.9}, ys1(3), ys2(3), yf1(1), yf2(1);
  REQUIRE(integrate(sys, 0.0, 3.0, y0.data(), ts.data(), 3, ys1.data(), yf1.data(), opt, st1, ws1) == Status::ok);
  REQUIRE(integrate(sys, 0.0, 3.0, y0.data(), ts.data(), 3, ys2.data(), yf2.data(), opt, st2, ws2) == Status::ok);
  CHECK(ys1 == ys2);
  CHECK(yf1 == yf2);
  CHECK(st1.steps == st2.steps);
}

TEST_CASE("float32 instantiation works") {
  auto sys = make_system<float>(1, [](float, const float* y, float* d) { d[0] = -y[0]; });
  Options<float> opt;
  opt.rtol = 1e-4f;
  opt.atol = 1e-6f;
  Stats<float> st;
  Workspace<float> ws;
  std::vector<float> y0{1.0f}, yf(1);
  REQUIRE(integrate(sys, 0.0f, 2.0f, y0.data(), yf.data(), opt, st, ws) == Status::ok);
  CHECK(std::abs(yf[0] - std::exp(-2.0f)) < 1e-3f);
}
