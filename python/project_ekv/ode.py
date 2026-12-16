"""Python access to the standalone integrator for arbitrary right-hand sides.

`integrate` calls back into Python for every evaluation, so it is meant for
tests and small problems, not for the circuit simulations (those run entirely
in C++).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from . import _core

Status = _core.Status
Solver = _core.Solver

SOLVERS = {"dopri5": int(Solver.dopri5), "rodas4": int(Solver.rodas4)}


def solver_code(solver) -> int:
    if isinstance(solver, str):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {sorted(SOLVERS)}, got {solver!r}")
        return SOLVERS[solver]
    return int(solver)


@dataclass
class OdeResult:
    """Output of `integrate`.

    Attributes:
        status: A `Status`; `Status.ok` on success.
        ys: `(n_save, n)` solution at the save times.
        y_final: `(n,)` solution at the time reached.
        steps: Accepted steps.
        rejected: Rejected steps.
        rhs_calls: Evaluations of `f`.
        t_reached: The time reached; `t1` on success.
    """
    status: Status
    ys: np.ndarray          # (n_save, n)
    y_final: np.ndarray     # (n,)
    steps: int
    rejected: int
    rhs_calls: int
    t_reached: float

    @property
    def ok(self) -> bool:
        """True if the integration succeeded."""
        return self.status == Status.ok


def integrate(f: Callable[[float, np.ndarray], np.ndarray], t0: float, t1: float, y0: Sequence[float],
              save_times: Optional[Sequence[float]] = None, *, solver: str = "dopri5",
              jac: Optional[Callable[[float, np.ndarray], np.ndarray]] = None, rtol: float = 1e-6,
              atol: float = 1e-9, dt0: float = 0.0, fixed_dt: float = 0.0, max_dt: float = np.inf,
              max_steps: int = 1_000_000, dtype=np.float64) -> OdeResult:
    """Integrate an arbitrary ODE `y' = f(t, y)` from t0 to t1 with the library's integrators.

    Exported as `project_ekv.integrate_ode`. It calls back into Python for
    every evaluation, so it is meant for tests and small problems; circuit
    simulations run entirely in C++ through `simulate`.

    Args:
        f: Right-hand side, `f(t, y) -> dy/dt`, with `y` and the result of shape `(n,)`.
        t0: Start time.
        t1: End time, `>= t0`.
        y0: Initial state, shape `(n,)`.
        save_times: Sorted times within `[t0, t1]` at which to report the
            solution (from the dense output, so they never constrain the
            steps). Defaults to none.
        solver: `"dopri5"` (explicit Dormand-Prince 5(4)) or `"rodas4"`
            (Rosenbrock, for stiff problems; needs `jac`).
        jac: Jacobian, `jac(t, y) -> (n, n)` dense array. Required for `"rodas4"`.
        rtol: Relative error tolerance per step.
        atol: Absolute error tolerance per step.
        dt0: Initial step size; 0 chooses one automatically.
        fixed_dt: If > 0, take fixed steps of this size with no error
            control (for testing and order checks).
        max_dt: Largest allowed step.
        max_steps: Most steps attempted (accepted plus rejected) before
            failing with status `max_steps`.
        dtype: Working precision, `np.float64` or `np.float32`.

    Returns:
        An `OdeResult`. Numerical failures are reported in its `status`,
        not raised.

    Raises:
        ValueError: If `t1 < t0`, `save_times` are unsorted or out of range,
            the solver is unknown, or `"rodas4"` is given without `jac`.
        TypeError: If `dtype` is unsupported.
    """
    code = solver_code(solver)
    if code == SOLVERS["rodas4"] and jac is None:
        raise ValueError("solver 'rodas4' needs a jac callable")
    dtype = np.dtype(dtype)
    if dtype == np.float64:
        fn = _core.integrate_callable_f64
    elif dtype == np.float32:
        fn = _core.integrate_callable_f32
    else:
        raise TypeError(f"dtype must be float32 or float64, got {dtype}")
    y0a = np.ascontiguousarray(np.asarray(y0, dtype=dtype).reshape(-1))
    ts = np.ascontiguousarray(np.asarray([] if save_times is None else save_times, dtype=dtype).reshape(-1))
    if ts.size and (np.any(np.diff(ts) < 0) or ts[0] < t0 or ts[-1] > t1):
        raise ValueError("save_times must be sorted and within [t0, t1]")
    if t1 < t0:
        raise ValueError("t1 must be >= t0")

    def wrapped(t, y):
        return np.ascontiguousarray(np.asarray(f(t, np.asarray(y)), dtype=dtype).reshape(-1))

    def wrapped_jac(t, y):
        return np.ascontiguousarray(np.asarray(jac(t, np.asarray(y)), dtype=dtype))

    r = fn(wrapped, wrapped_jac if jac is not None else None, code, dtype.type(t0), dtype.type(t1), y0a, ts,
           dtype.type(rtol), dtype.type(atol), dtype.type(dt0), dtype.type(fixed_dt), dtype.type(max_dt),
           int(max_steps))
    return OdeResult(status=Status(r["status"]), ys=r["ys"], y_final=r["y_final"], steps=r["steps"],
                     rejected=r["rejected"], rhs_calls=r["rhs_calls"], t_reached=r["t_reached"])
