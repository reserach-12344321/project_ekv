"""A SciPy implementation of the circuit equations, the baseline for `benchmark_vs_scipy.ipynb`.

This is what a careful Python user would write without project_ekv: the equations in vectorized
NumPy with an analytic Jacobian, integrated by `scipy.integrate.solve_ivp`, one sample per call,
spread over a `multiprocessing` pool. It lives in a module rather than the notebook because the
worker processes have to import it.
"""

from __future__ import annotations

import multiprocessing
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp


def circuit_arrays(cc, v_reg: np.ndarray) -> dict:
    """What the baseline needs to know about a compiled circuit, as plain arrays.

    Args:
        cc: A `project_ekv.CompiledCircuit` whose capacitors all join a free node to a regulated
            one (so the free-node capacitance matrix is diagonal).
        v_reg: The regulated-node voltages, shape (R,).
    """
    c_ff, _ = cc.capacitance_matrices()
    if np.any(c_ff != np.diag(np.diag(c_ff))):
        raise ValueError("this baseline assumes no capacitors between free nodes")
    return dict(n_free=cc.n_free, c=np.diag(c_ff).copy(), v_reg=np.asarray(v_reg, dtype=float),
                terminals=cc.transistor_terminals.astype(np.int64),   # (T, 4): source, drain, gate, body
                polarity=cc.transistor_polarity.astype(float),
                n=np.broadcast_to(cc.n, (cc.n_transistors,)).astype(float))


class CircuitODE:
    """The circuit equations for one sample, in the free-node voltages V_f.

    With every capacitor joining a free node to a fixed voltage, C_ff is diagonal and
    dV_f/dt = I_f(V) / c, where I_f is the transistor current into each free node. A transistor's
    current into its drain node is

        I_d = p * scale * exp(p (V_g - V_b) / n) * [exp(p (V_b - V_d)) - exp(p (V_b - V_s))],

    with p = +1 for NMOS and -1 for PMOS; the same current leaves through its source.
    """

    def __init__(self, circuit: dict, scale: np.ndarray):
        self.F = circuit["n_free"]
        self.c, self.v_reg = circuit["c"], circuit["v_reg"]
        self.term, self.p, self.n = circuit["terminals"], circuit["polarity"], circuit["n"]
        self.scale = scale                                         # (T,)
        F, T = self.F, len(self.p)
        s, d = self.term[:, 0], self.term[:, 1]
        # incidence matrix: transistor currents -> currents into the free nodes
        rows, cols, vals = [], [], []
        for node, sign in ((d, 1.0), (s, -1.0)):
            free = node < F
            rows.append(node[free])
            cols.append(np.flatnonzero(free))
            vals.append(np.full(free.sum(), sign))
        self.A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(F, T))
        # Jacobian entries: d(current into free node r) / d(voltage of terminal x, when x is free)
        jr, jc, jt, jx, js = [], [], [], [], []
        for x in range(4):
            for node, sign in ((d, 1.0), (s, -1.0)):
                t = np.flatnonzero((node < F) & (self.term[:, x] < F))
                jr.append(node[t])
                jc.append(self.term[t, x])
                jt.append(t)
                jx.append(np.full(t.size, x))
                js.append(np.full(t.size, sign))
        self.j_rows, self.j_cols = np.concatenate(jr), np.concatenate(jc)
        self.jt, self.jx = np.concatenate(jt), np.concatenate(jx)
        self.j_factor = np.concatenate(js) / self.c[self.j_rows]

    def _terms(self, v_free: np.ndarray):
        v = np.concatenate([v_free, self.v_reg])
        vs, vd, vg, vb = (v[self.term[:, k]] for k in range(4))
        g = self.scale * np.exp(self.p * (vg - vb) / self.n)
        return g, np.exp(self.p * (vb - vd)), np.exp(self.p * (vb - vs))

    def rhs(self, t: float, v_free: np.ndarray) -> np.ndarray:
        g, e_d, e_s = self._terms(v_free)
        return (self.A @ (self.p * g * (e_d - e_s))) / self.c

    def jac(self, t: float, v_free: np.ndarray) -> np.ndarray:
        g, e_d, e_s = self._terms(v_free)
        i_d = self.p * g * (e_d - e_s)
        d_i = np.stack([g * e_s,                                   # d I_d / d V_s
                        -g * e_d,                                  # d I_d / d V_d
                        i_d * self.p / self.n,                     # d I_d / d V_g
                        -i_d * self.p / self.n + g * (e_d - e_s)], -1)   # d I_d / d V_b
        data = d_i[self.jt, self.jx] * self.j_factor
        return sp.coo_matrix((data, (self.j_rows, self.j_cols)), shape=(self.F, self.F)).toarray()


def solve(circuit: dict, scale: np.ndarray, v0: np.ndarray, t_save: np.ndarray, rtol: float, atol: float,
          method: str = "LSODA") -> np.ndarray:
    """Integrate one sample from free-node voltages `v0` (F,). Returns the voltages at `t_save`, (len(t_save), F)."""
    ode = CircuitODE(circuit, scale)
    implicit = {"jac": ode.jac} if method in ("LSODA", "BDF", "Radau") else {}   # explicit methods take no Jacobian
    sol = solve_ivp(ode.rhs, (t_save[0], t_save[-1]), v0, method=method, t_eval=t_save, rtol=rtol, atol=atol,
                    **implicit)
    if not sol.success:
        raise RuntimeError(f"SciPy failed: {sol.message}")
    return sol.y.T


# ------------------------------------------------------------------ process pool
_setup = None


def _init_worker(setup):
    global _setup
    _setup = setup


def _solve_task(task):
    circuit, t_save = _setup
    scale, v0, rtol, atol, method = task
    return solve(circuit, scale, v0, t_save, rtol, atol, method)


def start_pool(n_workers: int, circuit: dict, t_save: np.ndarray):
    """A pool of `n_workers` spawned processes, each with single-threaded BLAS, warmed up so that every worker
    has started and imported everything before anything is timed. Returns the pool and its startup time."""
    single = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    saved = {k: os.environ.get(k) for k in single}
    os.environ.update(single)            # read by the spawned workers; this process has its libraries loaded
    try:
        t0 = time.perf_counter()
        pool = multiprocessing.get_context("spawn").Pool(
            n_workers, initializer=_init_worker, initargs=((circuit, t_save),))
        pool.map(time.sleep, [0.2] * n_workers, chunksize=1)   # one each: returns once every worker is up
        startup = time.perf_counter() - t0 - 0.2
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v
    return pool, startup


def solve_on_pool(pool, scale: np.ndarray, v0: np.ndarray, rtol: float, atol: float,
                  method: str = "LSODA") -> np.ndarray:
    """Every sample as its own task: `scale` (S, T), `v0` (S, F). Returns (S, len(t_save), F)."""
    tasks = [(s, v, rtol, atol, method) for s, v in zip(scale, v0)]
    return np.stack(pool.map(_solve_task, tasks, chunksize=1))
