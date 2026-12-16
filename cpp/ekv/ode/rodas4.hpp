#pragma once
// Rodas4: a 6-stage Rosenbrock method of order 4(3), stiffly accurate and
// L-stable (Hairer & Wanner, "Solving ODEs II", RODAS coefficients). Written
// for autonomous systems y' = f(y) (no df/dt terms). Dense output is cubic
// Hermite from (y, f) at both ends of the step, which is third-order accurate.
//
// Each step: one Jacobian evaluation and factorization of W = I/(h gamma) - J,
// six right-hand sides and six linear solves, no Newton iteration.
//
// System interface (duck-typed):
//   std::size_t size() const;
//   void rhs(T t, const T* y, T* f);
//   bool factorize_w(T inv_h_gamma, const T* y);   // W = inv_h_gamma * I - J(y); false on failure
//   void solve_w(const T* r, T* u);                // u = W^{-1} r
//
// The system may represent W in any equivalent form. For a mass-matrix problem
// M y' = g(y) written as y' = M^{-1} g(y), the circuit system solves
// (M/(h gamma) - dg/dy) w = r and returns u = M w, which is the same W^{-1} r
// without ever forming M^{-1}.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "ekv/ode/dopri5.hpp"  // detail::all_finite, error_norm, initial_step
#include "ekv/ode/types.hpp"

namespace ekv::ode {

namespace detail {

template <class T>
struct Rodas4Coefficients {
  static constexpr T gamma = T(0.25);
  static constexpr T a21 = T(1.544);
  static constexpr T a31 = T(0.9466785280815826), a32 = T(0.2557011698983284);
  static constexpr T a41 = T(3.314825187068521), a42 = T(2.896124015972201), a43 = T(0.9986419139977817);
  static constexpr T a51 = T(1.221224509226641), a52 = T(6.019134481288629), a53 = T(12.53708332932087),
                     a54 = T(-0.687886036105895);
  static constexpr T c21 = T(-5.6688);
  static constexpr T c31 = T(-2.430093356833875), c32 = T(-0.2063599157091915);
  static constexpr T c41 = T(-0.1073529058151375), c42 = T(-9.594562251023355), c43 = T(-20.47028614809616);
  static constexpr T c51 = T(7.496443313967647), c52 = T(-10.24680431464352), c53 = T(-33.99990352819905),
                     c54 = T(11.7089089320616);
  static constexpr T c61 = T(8.083246795921522), c62 = T(-7.981132988064893), c63 = T(-31.52159432874371),
                     c64 = T(16.31930543123136), c65 = T(-6.058818238834054);
};

// Cubic Hermite interpolation on [t, t+h] at t + theta h.
template <class T>
inline void hermite_eval(const T* y0, const T* y1, const T* f0, const T* f1, T h, std::size_t n, T theta, T* out) {
  const T t2 = theta * theta, t3 = t2 * theta;
  const T h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + theta, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
  for (std::size_t i = 0; i < n; ++i) out[i] = h00 * y0[i] + h10 * h * f0[i] + h01 * y1[i] + h11 * h * f1[i];
}

}  // namespace detail

template <class T, class System, class Sink>
Status integrate_rodas4_sink(System& sys, T t0, T t1, const T* y0, const T* save_times, std::size_t n_save,
                             Sink&& sink, T* y_final, const Options<T>& opt, Stats<T>& stats, Workspace<T>& ws) {
  using C = detail::Rodas4Coefficients<T>;
  const std::size_t n = sys.size();
  stats = Stats<T>{};
  stats.t_reached = t0;

  if (!(t1 >= t0) || !(opt.rtol > T(0)) || !(opt.atol >= T(0))) return stats.status = Status::invalid_input;
  for (std::size_t j = 0; j < n_save; ++j) {
    if (!(save_times[j] >= t0) || !(save_times[j] <= t1)) return stats.status = Status::invalid_input;
    if (j > 0 && !(save_times[j] >= save_times[j - 1])) return stats.status = Status::invalid_input;
  }
  if (!detail::all_finite(y0, n)) return stats.status = Status::non_finite;

  ws.resize(n);
  std::vector<T>& y = ws.y;
  std::copy(y0, y0 + n, y.begin());
  T* f0 = ws.k7.data();  // f(y) at the start of the step
  T* k1 = ws.k1.data();
  T* k2 = ws.k2.data();
  T* k3 = ws.k3.data();
  T* k4 = ws.k4.data();
  T* k5 = ws.k5.data();
  T* k6 = ws.k6.data();
  T* ys = ws.y_stage.data();
  T* yn = ws.y_new.data();
  T* fs = ws.y_err.data();  // stage f values
  T* fn = ws.f_new.data();
  T* r = ws.rhs.data();
  T t = t0;
  std::size_t next_save = 0;

  while (next_save < n_save && save_times[next_save] == t0) {
    sink(next_save, static_cast<const T*>(y.data()));
    ++next_save;
  }
  if (t0 == t1) {
    if (y_final) {
      for (std::size_t i = 0; i < n; ++i) y_final[i] = y[i];
    }
    return stats.status = Status::ok;
  }

  sys.rhs(t, y.data(), f0);
  ++stats.rhs_calls;
  if (!detail::all_finite(f0, n)) return stats.status = Status::non_finite;

  const bool fixed = opt.fixed_dt > T(0);
  T h;
  if (fixed) {
    h = opt.fixed_dt;
  } else if (opt.dt0 > T(0)) {
    h = std::min(opt.dt0, opt.max_dt);
  } else {
    h = detail::initial_step(sys, t, y.data(), f0, T(1), opt.max_dt, opt.atol, opt.rtol, ys, fs, stats, T(4));
  }
  h = std::min(h, t1 - t0);

  const T eps = std::numeric_limits<T>::epsilon();
  const T facc1 = T(1) / opt.min_factor, facc2 = T(1) / opt.max_factor;
  T h_acc = h, err_acc = T(1);  // Gustafsson predictive controller memory
  bool have_acc = false, last_rejected = false;
  std::int64_t attempts = 0;

  while (t < t1) {
    if (attempts++ >= opt.max_steps) return stats.status = Status::max_steps;
    if (h < T(16) * eps * std::max(std::abs(t), T(1))) return stats.status = Status::step_underflow;
    bool last_step = false;
    if (t + h * T(1.01) >= t1) {
      h = t1 - t;
      last_step = true;
    }

    if (!sys.factorize_w(T(1) / (h * C::gamma), y.data())) {
      // singular or non-finite W: retry with a much smaller step
      h *= T(0.25);
      ++stats.rejected;
      last_rejected = true;
      continue;
    }
    const T inv_h = T(1) / h;

    // stage 1
    sys.solve_w(f0, k1);
    // stage 2
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + C::a21 * k1[i];
    sys.rhs(t, ys, fs);
    for (std::size_t i = 0; i < n; ++i) r[i] = fs[i] + inv_h * C::c21 * k1[i];
    sys.solve_w(r, k2);
    // stage 3
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + C::a31 * k1[i] + C::a32 * k2[i];
    sys.rhs(t, ys, fs);
    for (std::size_t i = 0; i < n; ++i) r[i] = fs[i] + inv_h * (C::c31 * k1[i] + C::c32 * k2[i]);
    sys.solve_w(r, k3);
    // stage 4
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + C::a41 * k1[i] + C::a42 * k2[i] + C::a43 * k3[i];
    sys.rhs(t, ys, fs);
    for (std::size_t i = 0; i < n; ++i) r[i] = fs[i] + inv_h * (C::c41 * k1[i] + C::c42 * k2[i] + C::c43 * k3[i]);
    sys.solve_w(r, k4);
    // stage 5
    for (std::size_t i = 0; i < n; ++i)
      ys[i] = y[i] + C::a51 * k1[i] + C::a52 * k2[i] + C::a53 * k3[i] + C::a54 * k4[i];
    sys.rhs(t, ys, fs);
    for (std::size_t i = 0; i < n; ++i)
      r[i] = fs[i] + inv_h * (C::c51 * k1[i] + C::c52 * k2[i] + C::c53 * k3[i] + C::c54 * k4[i]);
    sys.solve_w(r, k5);
    // stage 6 (embedded solution is ys = y5 + k5)
    for (std::size_t i = 0; i < n; ++i) ys[i] += k5[i];
    sys.rhs(t, ys, fs);
    for (std::size_t i = 0; i < n; ++i)
      r[i] = fs[i] + inv_h * (C::c61 * k1[i] + C::c62 * k2[i] + C::c63 * k3[i] + C::c64 * k4[i] + C::c65 * k5[i]);
    sys.solve_w(r, k6);
    for (std::size_t i = 0; i < n; ++i) yn[i] = ys[i] + k6[i];
    stats.rhs_calls += 5;

    if (!detail::all_finite(yn, n)) return stats.status = Status::non_finite;
    const T err = fixed ? T(0) : detail::error_norm(k6, y.data(), yn, n, opt.atol, opt.rtol);
    if (!std::isfinite(err)) return stats.status = Status::non_finite;

    T fac = std::max(facc2, std::min(facc1, std::pow(err, T(0.25)) / opt.safety));
    if (err <= T(1)) {
      sys.rhs(t + h, yn, fn);
      ++stats.rhs_calls;
      if (!detail::all_finite(fn, n)) return stats.status = Status::non_finite;
      const T t_new = last_step ? t1 : t + h;
      while (next_save < n_save && save_times[next_save] <= t_new) {
        if (save_times[next_save] == t_new) {
          sink(next_save, static_cast<const T*>(yn));
        } else {
          detail::hermite_eval(y.data(), yn, f0, fn, h, n, (save_times[next_save] - t) / h, ys);
          sink(next_save, static_cast<const T*>(ys));
        }
        ++next_save;
      }
      if (!fixed && have_acc) {
        T fac_gus = (h_acc / h) * std::pow(err * err / err_acc, T(0.25)) / opt.safety;
        fac_gus = std::max(facc2, std::min(facc1, fac_gus));
        fac = std::max(fac, fac_gus);
      }
      have_acc = true;
      h_acc = h;
      err_acc = std::max(T(1e-2), err);
      T h_new = fixed ? h : h / fac;
      if (last_rejected) h_new = std::min(h_new, h);
      last_rejected = false;
      std::copy(yn, yn + n, y.begin());
      std::swap(ws.k7, ws.f_new);
      f0 = ws.k7.data();
      fn = ws.f_new.data();
      t = t_new;
      ++stats.steps;
      stats.last_dt = h;
      stats.t_reached = t;
      h = std::min(h_new, opt.max_dt);
    } else {
      h = h / fac;
      last_rejected = true;
      ++stats.rejected;
    }
  }

  stats.t_reached = t;
  if (y_final) {
    for (std::size_t i = 0; i < n; ++i) y_final[i] = y[i];
  }
  return stats.status = Status::ok;
}

template <class T, class System>
Status integrate_rodas4(System& sys, T t0, T t1, const T* y0, const T* save_times, std::size_t n_save, T* y_save,
                        T* y_final, const Options<T>& opt, Stats<T>& stats, Workspace<T>& ws) {
  const std::size_t n = sys.size();
  auto sink = [&](std::size_t j, const T* y) {
    T* out = y_save + j * n;
    for (std::size_t i = 0; i < n; ++i) out[i] = y[i];
  };
  return integrate_rodas4_sink<T, System>(sys, t0, t1, y0, save_times, n_save, sink, y_final, opt, stats, ws);
}

// Dispatch on opt.solver. Systems used with rodas4 must provide factorize_w/solve_w.
template <class T, class System, class Sink>
Status integrate_any_sink(System& sys, T t0, T t1, const T* y0, const T* save_times, std::size_t n_save, Sink&& sink,
                          T* y_final, const Options<T>& opt, Stats<T>& stats, Workspace<T>& ws) {
  if (opt.solver == Solver::rodas4)
    return integrate_rodas4_sink<T, System>(sys, t0, t1, y0, save_times, n_save, sink, y_final, opt, stats, ws);
  return integrate_sink<T, System>(sys, t0, t1, y0, save_times, n_save, sink, y_final, opt, stats, ws);
}

}  // namespace ekv::ode
