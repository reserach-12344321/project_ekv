"""How a simulation is integrated: the solver settings."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ode import solver_code


@dataclass(frozen=True)
class SolverSpec:
    """The integration settings of a simulation: everything that decides the numbers.

    `SolverSpec()` gives the library defaults; a simulation always takes one
    explicitly, so the tolerances of every run are visible where it is made.
    How many threads run the batch is not part of it (`simulate`'s
    `n_threads`): it never changes a result.

    Args:
        solver: `"rodas4"` (Rosenbrock, stiff; the default) or `"dopri5"`
            (Dormand-Prince, explicit). Which is faster depends on the
            circuit: Rodas4 when much of the run is spent near a settled
            state, where an explicit solver is held to small steps for
            stability; Dormand-Prince while the circuit is switching, where
            its steps are cheaper.
        rtol: Relative error tolerance per step, > 0.
        atol: Absolute error tolerance per step, in charge units, > 0.
        dt0: Initial step size, >= 0; 0 chooses one automatically.
        max_dt: Largest allowed step, > 0; `inf` for unlimited.
        max_steps: Most steps allowed in one segment before a simulation
            fails with status `max_steps`, >= 1.
        dtype: Working precision, `"float64"` or `"float32"` (a NumPy dtype
            is accepted and stored by name).
        dense_threshold: Up to this many free nodes, dense LU is a candidate
            for the solver's linear systems (the factorization storing the
            fewest entries is chosen), >= 0.

    Raises:
        ValueError: If a setting is out of range or the solver or dtype is unknown.

    Example:
        >>> SolverSpec(rtol=1e-4, atol=1e-7).dtype
        'float64'
    """
    solver: str = "rodas4"
    rtol: float = 1e-6
    atol: float = 1e-9
    dt0: float = 0.0
    max_dt: float = math.inf
    max_steps: int = 1_000_000
    dtype: str = "float64"
    dense_threshold: int = 32

    def __post_init__(self):
        solver_code(self.solver)                                   # raises for an unknown solver
        dtype = np.dtype(self.dtype)
        if dtype not in (np.float64, np.float32):
            raise ValueError(f"dtype must be float64 or float32, got {dtype}")
        object.__setattr__(self, "dtype", dtype.name)
        for name in ("rtol", "atol", "dt0", "max_dt"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (self.rtol > 0 and math.isfinite(self.rtol)) or not (self.atol > 0 and math.isfinite(self.atol)):
            raise ValueError(f"rtol and atol must be positive and finite, got {self.rtol}, {self.atol}")
        if not (self.dt0 >= 0 and math.isfinite(self.dt0)):
            raise ValueError(f"dt0 must be >= 0 and finite, got {self.dt0}")
        if not self.max_dt > 0:
            raise ValueError(f"max_dt must be > 0, got {self.max_dt}")
        for name, low in (("max_steps", 1), ("dense_threshold", 0)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {v!r}")
            object.__setattr__(self, name, int(v))
