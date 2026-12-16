#pragma once
// Dormand–Prince 5(4) explicit Runge–Kutta with FSAL, PI step-size control and
// fourth-order dense output. The driver integrates y' = f(t, y) from t0 to t1
// and writes the solution at a sorted list of save times using the dense
// output, so the step sequence is never constrained by the save grid.
//
// System interface (duck-typed):
//   std::size_t size() const;
//   void rhs(T t, const T* y, T* dydt);   // dydt has size() entries
//
// Coefficients follow Hairer, Nørsett & Wanner, "Solving ODEs I", and the
// dense output of Hairer's DOPRI5 code.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "ekv/ode/types.hpp"

namespace ekv::ode {

namespace detail {

template <class T>
struct Dopri5Coefficients {
  static constexpr T c2 = T(1) / 5, c3 = T(3) / 10, c4 = T(4) / 5, c5 = T(8) / 9;
  static constexpr T a21 = T(1) / 5;
  static constexpr T a31 = T(3) / 40, a32 = T(9) / 40;
  static constexpr T a41 = T(44) / 45, a42 = T(-56) / 15, a43 = T(32) / 9;
  static constexpr T a51 = T(19372) / 6561, a52 = T(-25360) / 2187, a53 = T(64448) / 6561,
                     a54 = T(-212) / 729;
  static constexpr T a61 = T(9017) / 3168, a62 = T(-355) / 33, a63 = T(46732) / 5247,
                     a64 = T(49) / 176, a65 = T(-5103) / 18656;
  static constexpr T a71 = T(35) / 384, a73 = T(500) / 1113, a74 = T(125) / 192,
                     a75 = T(-2187) / 6784, a76 = T(11) / 84;
  // error = y5 - y4 coefficients
  static constexpr T e1 = T(71) / 57600, e3 = T(-71) / 16695, e4 = T(71) / 1920,
                     e5 = T(-17253) / 339200, e6 = T(22) / 525, e7 = T(-1) / 40;
  // dense output
  static constexpr T d1 = T(-12715105075.0) / 11282082432.0, d3 = T(87487479700.0) / 32700410799.0,
                     d4 = T(-10690763975.0) / 1880347072.0, d5 = T(701980252875.0) / 199316789632.0,
                     d6 = T(-1453857185.0) / 822651844.0, d7 = T(69997945.0) / 29380423.0;
};

template <class T>
inline bool all_finite(const T* v, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(v[i])) return false;
  }
  return true;
}

// RMS of err_i / (atol + rtol * max(|y0_i|, |y1_i|)).
template <class T>
inline T error_norm(const T* err, const T* y0, const T* y1, std::size_t n, T atol, T rtol) {
  if (n == 0) return T(0);
  T sum = T(0);
  for (std::size_t i = 0; i < n; ++i) {
    const T sk = atol + rtol * std::max(std::abs(y0[i]), std::abs(y1[i]));
    const T r = err[i] / sk;
    sum += r * r;
  }
  return std::sqrt(sum / T(n));
}

// Hairer's initial step heuristic (HINIT).
template <class T, class System>
T initial_step(System& sys, T t0, const T* y0, const T* f0, T direction, T max_dt, T atol, T rtol,
               T* y1, T* f1, Stats<T>& stats, T order = T(5)) {
  const std::size_t n = sys.size();
  T dnf = T(0), dny = T(0);
  for (std::size_t i = 0; i < n; ++i) {
    const T sk = atol + rtol * std::abs(y0[i]);
    dnf += (f0[i] / sk) * (f0[i] / sk);
    dny += (y0[i] / sk) * (y0[i] / sk);
  }
  T h = (dnf <= T(1e-10) || dny <= T(1e-10)) ? T(1e-6) : std::sqrt(dny / dnf) * T(0.01);
  h = std::min(h, max_dt);
  // one explicit Euler step to estimate the second derivative
  for (std::size_t i = 0; i < n; ++i) y1[i] = y0[i] + direction * h * f0[i];
  sys.rhs(t0 + direction * h, y1, f1);
  ++stats.rhs_calls;
  T der2 = T(0);
  for (std::size_t i = 0; i < n; ++i) {
    const T sk = atol + rtol * std::abs(y0[i]);
    const T d = (f1[i] - f0[i]) / sk;
    der2 += d * d;
  }
  der2 = std::sqrt(der2) / h;
  const T der12 = std::max(std::abs(der2), std::sqrt(dnf));
  T h1;
  if (der12 <= T(1e-15)) {
    h1 = std::max(T(1e-6), std::abs(h) * T(1e-3));
  } else {
    h1 = std::pow(T(0.01) / der12, T(1) / order);
  }
  // Never start below the driver's step-underflow threshold (16 ulp of t): the
  // degenerate defaults above are absolute numbers that float32 cannot resolve.
  // A settled system (f0 == 0) then simply grows the step from this floor.
  const T floor = T(64) * std::numeric_limits<T>::epsilon() * std::max(std::abs(t0), T(1));
  return std::max(std::min({T(100) * h, h1, max_dt}), floor);
}

}  // namespace detail

// Evaluate the dense output of the last accepted step at t_old + theta * h.
template <class T>
inline void dense_eval(const Workspace<T>& ws, const T* y_old, std::size_t n, T theta, T* out) {
  const T theta1 = T(1) - theta;
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = y_old[i] + theta * (ws.rcont2[i] + theta1 * (ws.rcont3[i] + theta * (ws.rcont4[i] + theta1 * ws.rcont5[i])));
  }
}

// Integrate from t0 to t1 (t1 >= t0). For each save time j (sorted, within
// [t0, t1]) the solution is handed to `sink(j, y)` where y points at n values
// valid only during the call. y(t1) is written to y_final (may be null).
// Returns the status, with details in `stats`. Save times reached before a
// failure are still delivered; later ones are not.
template <class T, class System, class Sink>
Status integrate_sink(System& sys, T t0, T t1, const T* y0, const T* save_times, std::size_t n_save,
                      Sink&& sink, T* y_final, const Options<T>& opt, Stats<T>& stats, Workspace<T>& ws) {
  using C = detail::Dopri5Coefficients<T>;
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
  T* k1 = ws.k1.data();
  T* k2 = ws.k2.data();
  T* k3 = ws.k3.data();
  T* k4 = ws.k4.data();
  T* k5 = ws.k5.data();
  T* k6 = ws.k6.data();
  T* k7 = ws.k7.data();
  T* ys = ws.y_stage.data();
  T* yn = ws.y_new.data();
  T* ye = ws.y_err.data();

  std::vector<T>& y = ws.y;
  std::copy(y0, y0 + n, y.begin());
  T t = t0;
  std::size_t next_save = 0;

  // save times equal to t0
  while (next_save < n_save && save_times[next_save] == t0) {
    sink(next_save, y.data());
    ++next_save;
  }
  if (t0 == t1) {
    if (y_final) {
      for (std::size_t i = 0; i < n; ++i) y_final[i] = y[i];
    }
    return stats.status = Status::ok;
  }

  sys.rhs(t, y.data(), k1);
  ++stats.rhs_calls;
  if (!detail::all_finite(k1, n)) return stats.status = Status::non_finite;

  const bool fixed = opt.fixed_dt > T(0);
  T h;
  if (fixed) {
    h = opt.fixed_dt;
  } else if (opt.dt0 > T(0)) {
    h = std::min(opt.dt0, opt.max_dt);
  } else {
    h = detail::initial_step(sys, t, y.data(), k1, T(1), opt.max_dt, opt.atol, opt.rtol, ws.y_stage.data(),
                             ws.k2.data(), stats);
  }
  h = std::min(h, t1 - t0);

  const T eps = std::numeric_limits<T>::epsilon();
  const T expo1 = T(0.2) - opt.beta * T(0.75);
  const T facc1 = T(1) / opt.min_factor;  // max shrink factor (as divisor)
  const T facc2 = T(1) / opt.max_factor;  // max growth factor (as divisor)
  T facold = T(1e-4);
  bool last_rejected = false;
  std::int64_t attempts = 0;

  while (t < t1) {
    if (attempts++ >= opt.max_steps) return stats.status = Status::max_steps;
    if (h < T(16) * eps * std::max(std::abs(t), T(1))) return stats.status = Status::step_underflow;
    bool last_step = false;
    if (t + h * T(1.01) >= t1) {
      h = t1 - t;
      last_step = true;
    }

    // stages
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + h * C::a21 * k1[i];
    sys.rhs(t + C::c2 * h, ys, k2);
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + h * (C::a31 * k1[i] + C::a32 * k2[i]);
    sys.rhs(t + C::c3 * h, ys, k3);
    for (std::size_t i = 0; i < n; ++i) ys[i] = y[i] + h * (C::a41 * k1[i] + C::a42 * k2[i] + C::a43 * k3[i]);
    sys.rhs(t + C::c4 * h, ys, k4);
    for (std::size_t i = 0; i < n; ++i)
      ys[i] = y[i] + h * (C::a51 * k1[i] + C::a52 * k2[i] + C::a53 * k3[i] + C::a54 * k4[i]);
    sys.rhs(t + C::c5 * h, ys, k5);
    for (std::size_t i = 0; i < n; ++i)
      ys[i] = y[i] + h * (C::a61 * k1[i] + C::a62 * k2[i] + C::a63 * k3[i] + C::a64 * k4[i] + C::a65 * k5[i]);
    sys.rhs(t + h, ys, k6);
    for (std::size_t i = 0; i < n; ++i)
      yn[i] = y[i] + h * (C::a71 * k1[i] + C::a73 * k3[i] + C::a74 * k4[i] + C::a75 * k5[i] + C::a76 * k6[i]);
    sys.rhs(t + h, yn, k7);
    stats.rhs_calls += 6;
    for (std::size_t i = 0; i < n; ++i)
      ye[i] = h * (C::e1 * k1[i] + C::e3 * k3[i] + C::e4 * k4[i] + C::e5 * k5[i] + C::e6 * k6[i] + C::e7 * k7[i]);

    if (!detail::all_finite(yn, n) || !detail::all_finite(k7, n)) return stats.status = Status::non_finite;

    T err = fixed ? T(0) : detail::error_norm(ye, y.data(), yn, n, opt.atol, opt.rtol);
    if (!std::isfinite(err)) return stats.status = Status::non_finite;

    // step-size proposal (Hairer's PI controller)
    T h_new = h;
    if (!fixed) {
      const T fac11 = std::pow(err, expo1);
      T fac = fac11 / std::pow(facold, opt.beta);
      fac = std::max(facc2, std::min(facc1, fac / opt.safety));
      h_new = h / fac;
    }

    if (err <= T(1)) {
      // accept: dense output coefficients for [t, t+h]
      for (std::size_t i = 0; i < n; ++i) {
        const T dy = yn[i] - y[i];
        const T bspl = h * k1[i] - dy;
        ws.rcont2[i] = dy;
        ws.rcont3[i] = bspl;
        ws.rcont4[i] = dy - h * k7[i] - bspl;
        ws.rcont5[i] = h * (C::d1 * k1[i] + C::d3 * k3[i] + C::d4 * k4[i] + C::d5 * k5[i] + C::d6 * k6[i] + C::d7 * k7[i]);
      }
      const T t_new = last_step ? t1 : t + h;
      while (next_save < n_save && save_times[next_save] <= t_new) {
        if (save_times[next_save] == t_new) {
          sink(next_save, static_cast<const T*>(yn));
        } else {
          dense_eval(ws, y.data(), n, (save_times[next_save] - t) / h, ys);  // ys is free after the stages
          sink(next_save, static_cast<const T*>(ys));
        }
        ++next_save;
      }
      facold = std::max(err, T(1e-4));
      std::copy(yn, yn + n, y.begin());
      std::swap(ws.k1, ws.k7);  // FSAL
      k1 = ws.k1.data();
      k7 = ws.k7.data();
      t = t_new;
      ++stats.steps;
      stats.last_dt = h;
      stats.t_reached = t;
      if (last_rejected) h_new = std::min(h_new, h);
      last_rejected = false;
    } else {
      h_new = h / std::min(facc1, std::pow(err, expo1) / opt.safety);
      last_rejected = true;
      ++stats.rejected;
    }
    h = std::min(h_new, opt.max_dt);
  }

  stats.t_reached = t;
  if (y_final) {
    for (std::size_t i = 0; i < n; ++i) y_final[i] = y[i];
  }
  return stats.status = Status::ok;
}

// Pointer output: writes y(save_times[j]) into y_save + j * n.
template <class T, class System>
Status integrate(System& sys, T t0, T t1, const T* y0, const T* save_times, std::size_t n_save,
                 T* y_save, T* y_final, const Options<T>& opt, Stats<T>& stats, Workspace<T>& ws) {
  const std::size_t n = sys.size();
  auto sink = [&](std::size_t j, const T* y) {
    T* out = y_save + j * n;
    for (std::size_t i = 0; i < n; ++i) out[i] = y[i];
  };
  return integrate_sink<T, System>(sys, t0, t1, y0, save_times, n_save, sink, y_final, opt, stats, ws);
}

// Overload without save times: only the final state is produced.
template <class T, class System>
Status integrate(System& sys, T t0, T t1, const T* y0, T* y_final, const Options<T>& opt, Stats<T>& stats,
                 Workspace<T>& ws) {
  return integrate<T, System>(sys, t0, t1, y0, static_cast<const T*>(nullptr), std::size_t(0),
                              static_cast<T*>(nullptr), y_final, opt, stats, ws);
}

// Convenience: a System built from a callable f(t, y, dydt).
template <class T, class F>
struct CallableSystem {
  std::size_t n;
  F f;
  std::size_t size() const { return n; }
  void rhs(T t, const T* y, T* dydt) { f(t, y, dydt); }
};

template <class T, class F>
CallableSystem<T, F> make_system(std::size_t n, F f) {
  return CallableSystem<T, F>{n, std::move(f)};
}

}  // namespace ekv::ode
