#pragma once
// Common types for the standalone ODE integrator. Nothing here knows about circuits.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ekv::ode {

enum class Status : std::int32_t {
  ok = 0,
  max_steps = 1,       // step budget exhausted before reaching t1
  step_underflow = 2,  // step size fell below the resolution of t
  non_finite = 3,      // the right-hand side or the solution became NaN/inf
  invalid_input = 4,   // e.g. unsorted or out-of-range save times, t1 < t0
  // Circuit-level codes share the same space so one status array describes a batch.
  capacitance_error = 5,  // C_ff not positive definite for this simulation's capacitances
};

enum class Solver : std::int32_t {
  dopri5 = 0,  // explicit Dormand-Prince 5(4), for non-stiff problems
  rodas4 = 1,  // Rosenbrock Rodas4 (order 4(3), L-stable), for stiff problems
};

template <class T>
struct Options {
  Solver solver = Solver::dopri5;
  T rtol = T(1e-6);
  T atol = T(1e-9);
  T dt0 = T(0);          // initial step; 0 = choose automatically
  T fixed_dt = T(0);     // > 0 disables step-size control (testing / order checks)
  T max_dt = std::numeric_limits<T>::infinity();
  std::int64_t max_steps = 1'000'000;  // attempted steps (accepted + rejected)
  T safety = T(0.9);
  T min_factor = T(0.2);  // smallest allowed step shrink per step
  T max_factor = T(10);   // largest allowed step growth per step
  T beta = T(0.04);       // PI controller stabilization (Hairer's DOPRI5 default)
};

template <class T>
struct Stats {
  Status status = Status::ok;
  std::int64_t steps = 0;     // accepted steps
  std::int64_t rejected = 0;  // rejected steps
  std::int64_t rhs_calls = 0;
  T last_dt = T(0);
  T t_reached = T(0);
};

// Reusable scratch space so repeated solves do not allocate. Shared by both
// methods (each uses what it needs).
template <class T>
struct Workspace {
  std::vector<T> y, k1, k2, k3, k4, k5, k6, k7, y_stage, y_new, y_err;
  std::vector<T> rcont2, rcont3, rcont4, rcont5;  // dense output coefficients
  std::vector<T> f_new, rhs;                       // Rosenbrock: f(y_new), stage right-hand side

  void resize(std::size_t n) {
    for (auto* v : {&y, &k1, &k2, &k3, &k4, &k5, &k6, &k7, &y_stage, &y_new, &y_err,
                    &rcont2, &rcont3, &rcont4, &rcont5, &f_new, &rhs}) {
      v->resize(n);
    }
  }
};

}  // namespace ekv::ode
