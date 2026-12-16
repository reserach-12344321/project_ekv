"""Charge/voltage conversions and the `simulate` entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import _core
from .compiled import CompiledCircuit
from .parameter import Parameter
from .ode import solver_code
from .inputs import InputSchedule
from .primitives import Node, VoltageSource
from .save import SaveGroup, plan_recording
from .solver import SolverSpec

VoltagesLike = Union[Mapping[Node, Any], np.ndarray, Sequence[float]]

Status = _core.Status


def _core_class(dtype):
    dtype = np.dtype(dtype)
    if dtype == np.float64:
        return _core.CoreF64, dtype
    if dtype == np.float32:
        return _core.CoreF32, dtype
    raise TypeError(f"dtype must be float32 or float64, got {dtype}")


def make_core(cc: CompiledCircuit, dtype=np.float64):
    """A single-simulation core object, for inspecting a circuit's internals.

    Not part of the top-level `project_ekv` namespace: import it as
    `from project_ekv.simulate import make_core`. `simulate` does not use
    this; it is for tests and hand inspection of the
    pieces (`rhs`, `voltages`, `charges`, `node_currents`, `solve_w`, a
    single-segment `solve`). Set capacitances, parameters and regulated
    voltages on it before evaluating anything.

    Args:
        cc: The compiled circuit (its topology is copied into the core).
        dtype: `np.float64` (returns a `CoreF64`) or `np.float32` (`CoreF32`).

    Returns:
        A `_core.CoreF64` or `_core.CoreF32` for this topology.

    Raises:
        TypeError: If `dtype` is neither float32 nor float64.
    """
    cls, _ = _core_class(dtype)
    return cls(cc.n_free, cc.n_regulated, np.ascontiguousarray(cc.transistor_terminals, dtype=np.int32),
               np.ascontiguousarray(cc.transistor_polarity, dtype=np.int8),
               np.ascontiguousarray(cc.capacitor_nodes, dtype=np.int32))


# --------------------------------------------------------------------------- conversions
def _free_voltages_array(cc: CompiledCircuit, voltages: VoltagesLike) -> Tuple[np.ndarray, bool]:
    """Bring free-node voltages, given per node or as a vector, to one array.

    Args:
        cc: The compiled circuit.
        voltages: Either a `{Node: value}` mapping naming every free node
            exactly once (values: numbers, arrays, or Parameters with base
            shape `()`), or an array / Parameter (base shape `(F,)`) whose
            last axis holds all F free-node voltages in `cc.free_nodes` order.

    Returns:
        `(array, is_parameter)`: the float64 voltages of shape `B + (F,)`, and
        whether the input was a Parameter (for a mapping: whether every value was).

    Raises:
        ValueError: If a node is missing, regulated or foreign, or the shapes are wrong.
    """
    if isinstance(voltages, Mapping):
        mapping = cc.free_node_mapping
        for node in voltages:
            if node not in mapping:
                if node in cc.node_mapping:
                    raise ValueError(f"{node!r} is regulated; set its voltage through its VoltageSource")
                raise ValueError(f"{node!r} is not part of this circuit")
        values = []
        for node in cc.free_nodes:
            if node not in voltages:
                raise ValueError(f"no voltage given for free node {node!r}")
            v = voltages[node]
            if isinstance(v, Parameter) and v.base_shape != ():
                raise ValueError(f"voltage of {node!r} must have base_shape (), got {v.base_shape}")
            values.append(np.asarray(v, dtype=np.float64))
        batch = np.broadcast_shapes(*[v.shape for v in values])
        out = np.empty(batch + (cc.n_free,), dtype=np.float64)
        for i, v in enumerate(values):
            out[..., i] = v
        return out, all(isinstance(v, Parameter) for v in voltages.values())
    if isinstance(voltages, Parameter) and voltages.base_shape != (cc.n_free,):
        raise ValueError(f"voltages must have base_shape ({cc.n_free},), got {voltages.base_shape}")
    arr = np.asarray(voltages, dtype=np.float64)
    if arr.shape[-1:] != (cc.n_free,):
        raise ValueError(f"voltages must have last axis {cc.n_free}, got shape {arr.shape}")
    return arr, isinstance(voltages, Parameter)


def voltages_to_charges(cc: CompiledCircuit, sources: Mapping[VoltageSource, Parameter],
                        voltages: VoltagesLike) -> np.ndarray:
    """Convert free-node voltages to the charge state `q = C_ff V_f + C_fr V_r`.

    This is how initial conditions are made: the simulator's state is the
    free-node charge vector, so give the voltages you want at the start and
    pass the result as `initial_charges`. Everything broadcasts over batch axes.

    Args:
        cc: The compiled circuit (its capacitances may be batched).
        sources: `{VoltageSource: Parameter}` for every source of the circuit,
            each with base shape `()`: the source voltages the charges are
            computed against. For a run, those of its first segment:
            `inputs.segment(0)`.
        voltages: The free-node voltages, as a `{Node: value}` mapping naming
            every free node, or an array / Parameter with last axis F in
            `cc.free_nodes` order.

    Returns:
        Charges of shape `B + (F,)`. A Parameter with base shape `(F,)`,
        ready to be `initial_charges`, when `voltages` was a Parameter (or a
        mapping whose values are all Parameters); otherwise a plain array.

    Raises:
        ValueError: If a source or free node is missing or foreign, or the
            shapes do not broadcast.
        TypeError: If a source value is not a Parameter.

    Example:
        >>> q0 = voltages_to_charges(cc, inputs.segment(0), {out: P(3.5)})   # doctest: +SKIP
    """
    v_reg = cc.regulated_voltages(sources)
    v_free, is_param = _free_voltages_array(cc, voltages)
    c_ff, c_fr = cc.capacitance_matrices()
    q = np.einsum("...ij,...j->...i", c_ff, v_free) + np.einsum("...ij,...j->...i", c_fr, v_reg)
    return Parameter(q, (cc.n_free,)) if is_param else q


def charges_to_voltages(cc: CompiledCircuit, sources: Mapping[VoltageSource, Parameter],
                        charges: np.ndarray, nodes: Optional[Sequence[Node]] = None) -> np.ndarray:
    """Convert a charge state to free-node voltages, `V_f = C_ff^-1 (q - C_fr V_r)`.

    The full charge vector is needed even for a few nodes, because the
    voltage of each node depends on the charges of all nodes coupled to it.
    Everything broadcasts over batch axes.

    Args:
        cc: The compiled circuit (its capacitances may be batched).
        sources: `{VoltageSource: Parameter}` for every source of the circuit,
            each with base shape `()`.
        charges: Full charge states, last axis F in `cc.free_nodes` order: an
            array or a Parameter with base shape `(F,)` (for example
            `Result.final_charges`).
        nodes: Free nodes to return, in this order. Defaults to all free
            nodes in `cc.free_nodes` order.

    Returns:
        Voltages of shape `B + (len(nodes),)` (or `B + (F,)`). A Parameter
        with that base shape when `charges` was a Parameter, else a plain array.

    Raises:
        ValueError: If `charges` has the wrong last axis or base shape, a
            source is missing or foreign, or a node in `nodes` is not free.
        TypeError: If a source value is not a Parameter.
    """
    is_param = isinstance(charges, Parameter)
    if is_param and charges.base_shape != (cc.n_free,):
        raise ValueError(f"charges must have base_shape ({cc.n_free},), got {charges.base_shape}")
    q = np.asarray(charges, dtype=np.float64)
    if q.shape[-1:] != (cc.n_free,):
        raise ValueError(f"charges must have last axis {cc.n_free}, got shape {q.shape}")
    v_reg = cc.regulated_voltages(sources)
    c_ff, c_fr = cc.capacitance_matrices()
    rhs = q - np.einsum("...ij,...j->...i", c_fr, v_reg)
    batch = np.broadcast_shapes(c_ff.shape[:-2], rhs.shape[:-1])
    a = np.broadcast_to(c_ff, batch + c_ff.shape[-2:])
    b = np.broadcast_to(rhs, batch + rhs.shape[-1:])
    v = np.linalg.solve(a, b[..., None])[..., 0]
    if nodes is not None:
        v = v[..., cc.free_indices(nodes)]
    return Parameter(v, (v.shape[-1],)) if is_param else v


# --------------------------------------------------------------------------- simulate
@dataclass
class Result:
    """Output of `simulate`. Leading axes are the batch shape B.

    `result[group]` is the recording of one of the run's save groups: B
    followed by the shape the group's kind documents (for example
    `B + (len(times), len(nodes))` for a `VoltageSaveGroup`). Groups are
    matched by identity: index with the object passed in `save_items`.

    Outputs start as zeros. A simulation that fails stops there: save times
    it did not reach stay zero, and its `final_charges` hold the state at the
    end of its last completed segment (zeros if the first failed). Check
    `status` (or `ok`) before using the values.

    Attributes:
        saved: `{group: array}` for every group of the run's `save_items`,
            in that order; `result[group]` reads it.
        final_charges: `B + (F,)` full charge state at the end, a Parameter
            with base shape `(F,)`, ready to be the next run's `initial_charges`.
        status: `B` integer codes (see `Status`): 0 ok, 1 max_steps,
            2 step_underflow, 3 non_finite, 4 invalid_input, 5 capacitance_error.
        steps: `B` accepted steps, summed over segments.
        rejected: `B` rejected steps, summed over segments.
        rhs_calls: `B` right-hand-side evaluations, summed over segments.
        t_reached: `B` time reached; `times[-1]` on success.
        batch_shape: B.
        n_factorizations: Capacitance-matrix factorizations performed, summed
            over threads (a diagnostic: a thread refactorizes when it moves to
            a simulation with different capacitances).
    """
    saved: Dict[SaveGroup, np.ndarray]
    final_charges: Parameter          # base shape (F,): the next segment's initial charges
    status: np.ndarray
    steps: np.ndarray
    rejected: np.ndarray
    rhs_calls: np.ndarray
    t_reached: np.ndarray
    batch_shape: Tuple[int, ...]
    n_factorizations: int = 0

    def __getitem__(self, group: SaveGroup) -> np.ndarray:
        """The recording of `group`, one of the save groups this result was run with."""
        try:
            return self.saved[group]
        except (KeyError, TypeError):
            raise KeyError(f"{group!r} was not recorded in this run; groups are matched by identity, so index "
                           f"with the object passed in save_items") from None

    @property
    def ok(self) -> bool:
        """True if every simulation in the batch succeeded."""
        return bool(np.all(self.status == 0))

    @property
    def n_simulations(self) -> int:
        """The number of simulations, the product of `batch_shape`."""
        return int(np.prod(self.batch_shape, dtype=np.int64))


def _run_batch_shape(cc: CompiledCircuit, v_reg: np.ndarray, q0: np.ndarray) -> Tuple[int, ...]:
    """Broadcast of every batched quantity of a run (packed arrays)."""
    shapes = [cc.scale.shape[:-1], cc.n.shape[:-1], cc.capacitance.shape[:-1], v_reg.shape[:-1], q0.shape[:-1]]
    try:
        return tuple(np.broadcast_shapes(*shapes))
    except ValueError as exc:
        raise ValueError(f"batch shapes do not broadcast: scale {shapes[0]}, n {shapes[1]}, "
                         f"capacitance {shapes[2]}, sources {shapes[3]}, initial charges {shapes[4]}") from exc


def _table(packed: np.ndarray, B: Tuple[int, ...], dtype) -> Tuple[np.ndarray, np.ndarray]:
    """(rows x count) table and the (n_sims,) row index that broadcasts it over B.

    The table holds only the rows that actually exist (one per element of the
    parameter's own batch shape); the index array implements the zero-stride
    broadcast, so a kind that does not vary costs one row.
    """
    own = packed.shape[:-1]
    count = packed.shape[-1]
    rows_n = int(np.prod(own, dtype=np.int64))
    table = np.ascontiguousarray(packed.reshape(rows_n, count), dtype=dtype)
    rows = np.arange(table.shape[0], dtype=np.int64).reshape(own)
    index = np.ascontiguousarray(np.broadcast_to(rows, B).reshape(-1))
    return table, index


def _check_inputs(cc: CompiledCircuit, inputs: InputSchedule) -> InputSchedule:
    """Check that `inputs` is an InputSchedule giving every source of `cc`, and nothing else, a value."""
    if not isinstance(inputs, InputSchedule):
        raise TypeError(f"inputs must be an InputSchedule, got {type(inputs).__name__}")
    mapping = cc.source_mapping
    for src in inputs.values:
        if src not in mapping:
            raise ValueError(f"{src!r} is not a voltage source of this circuit")
    missing = [src for src in cc.sources if src not in inputs.values]
    if missing:
        raise ValueError(f"the inputs give no voltage for {missing[0]!r} (every source of the circuit needs one)")
    return inputs


def _regulated_voltage_schedule(cc: CompiledCircuit, inputs: InputSchedule) -> np.ndarray:
    """Pack the source voltages of a schedule into one voltage per segment and regulated node.

    Args:
        cc: The compiled circuit.
        inputs: A value for every source of `cc`.

    Returns:
        float64 array of shape `B + (K, R)`.

    Raises:
        ValueError: If a source is foreign or missing.
        TypeError: If `inputs` is not an InputSchedule.
    """
    _check_inputs(cc, inputs)
    K = inputs.n_segments
    values = [inputs.values[src] for src in cc.sources]
    batch = np.broadcast_shapes(*[v.batch_shape for v in values])
    out = np.empty(batch + (K, cc.n_sources), dtype=np.float64)
    for i, v in enumerate(values):
        out[..., :, i] = np.asarray(v)[..., None] if v.base_shape == () else np.asarray(v)
    return out[..., cc.regulated_source]


def _check_initial_charges(cc: CompiledCircuit, initial_charges: Any) -> Parameter:
    """Check that the initial charges are a Parameter with base shape (F,)."""
    if not isinstance(initial_charges, Parameter):
        raise TypeError(f"initial_charges must be a Parameter (got {type(initial_charges).__name__}); "
                        f"wrap it: Parameter(q0, ({cc.n_free},))")
    if initial_charges.base_shape != (cc.n_free,):
        raise ValueError(f"initial_charges must have base_shape ({cc.n_free},), got {initial_charges.base_shape}")
    return initial_charges


def simulate(cc: CompiledCircuit, initial_charges: Parameter, inputs: InputSchedule,
             save_items: Sequence[SaveGroup], solver: SolverSpec, *, n_threads: int = 0) -> Result:
    """Simulate a batch of circuits driven by piecewise-constant source voltages.

    The circuit starts from `initial_charges` at `inputs.times[0]` and runs to
    `inputs.times[-1]`. Within each segment of the schedule every source
    holds a constant voltage; at each boundary the voltages switch while the
    free-node charges carry over unchanged (inside the compiled core, so
    input steps conserve charge). Every element of the batch shape B, the
    broadcast of all Parameters' batch axes (component parameters, source
    values, initial charges), is one independent simulation; simulations run
    in parallel, one per thread.

    Args:
        cc: The compiled circuit; its parameters may carry batch axes.
        initial_charges: Free-node charges at `inputs.times[0]`, a Parameter
            with base shape `(F,)` (see `voltages_to_charges`).
        inputs: The source voltages over time, with a value for every
            source of the circuit.
        save_items: The save groups, everything to record; the recording of
            each is `result[group]`. May be empty (the final charges are
            always returned); an object may appear only once. Snapshot groups
            (`VoltageSaveGroup`, `ChargeSaveGroup`) never affect the
            integration; source groups (`EnergySaveGroup` and the other
            delivered-charge and per-segment kinds) add states under error
            control, so a run with any of them takes its own step sequence.
        solver: The integration settings.
        n_threads: Threads to run simulations on; 0 uses the OpenMP default.
            Results do not depend on it.

    Returns:
        A `Result` whose arrays lead with the batch shape B. Check
        `Result.status` (or `Result.ok`): numerical failures are reported
        per simulation, not raised. A failed simulation skips its remaining
        segments, and `t_reached` says where it stopped. Step counters are
        summed over segments.

    Raises:
        ValueError: If a source of the circuit has no value or a value
            belongs to a foreign source, a save group's times are outside
            the schedule, a saved node is not free, a saved source is
            foreign, a group is listed twice, the initial charges have the
            wrong base shape, or batch shapes do not broadcast.
        TypeError: If `inputs`, `solver` or `initial_charges` has the wrong
            type, or `save_items` is not a list of SaveGroups.

    Example:
        An input stepping from 0 to 3.5 at t = 20, for every Monte Carlo
        sample of the circuit::

            inputs = InputSchedule([0.0, 20.0, 40.0],
                                   {vdd: P(3.5), vss: P(0.0), vin: P(np.array([0.0, 3.5]), (2,))})
            q0 = voltages_to_charges(cc, inputs.segment(0), {out: P(3.5)})
            v_out = VoltageSaveGroup(np.linspace(0.0, 40.0, 81), [out])
            energy = SegmentEnergySaveGroup([vdd])
            res = simulate(cc, q0, inputs, [v_out, energy], SolverSpec(rtol=1e-4, atol=1e-7))
            res[v_out].shape     # B + (81, 1)
            res[energy].shape    # B + (2, 1)
    """
    if not isinstance(solver, SolverSpec):
        raise TypeError(f"solver must be a SolverSpec, got {type(solver).__name__}")
    _, dt = _core_class(solver.dtype)
    _check_inputs(cc, inputs)
    bounds = np.ascontiguousarray(inputs.times, dtype=dt)
    K = inputs.n_segments
    plan = plan_recording(cc, save_items, bounds, dt)
    # segment of each save entry: right-continuous at boundaries, last segment owns times[-1]
    ts = plan.times
    seg = np.clip(np.searchsorted(bounds, ts, side="right") - 1, 0, K - 1) if ts.size else np.zeros(0, dtype=np.int64)
    seg_start = np.ascontiguousarray(np.searchsorted(seg, np.arange(K + 1), side="left"), dtype=np.int64)

    v_reg = _regulated_voltage_schedule(cc, inputs)               # B_v + (K, R)
    v_reg_flat = v_reg.reshape(v_reg.shape[:-2] + (K * cc.n_regulated,))
    q0 = np.asarray(_check_initial_charges(cc, initial_charges))
    B = _run_batch_shape(cc, v_reg_flat, q0)

    fn = _core.run_batch_f64 if dt == np.float64 else _core.run_batch_f32
    tables = [_table(x, B, dt) for x in (cc.scale, cc.n, cc.capacitance, v_reg_flat, q0)]
    recorders = [(r.quantity, r.per_segment, r.index, r.column_start, K if r.per_segment else r.times.size)
                 for r in plan.recorders]
    r = fn(cc.n_free, cc.n_regulated, np.ascontiguousarray(cc.transistor_terminals, dtype=np.int32),
           np.ascontiguousarray(cc.transistor_polarity, dtype=np.int8),
           np.ascontiguousarray(cc.capacitor_nodes, dtype=np.int32),
           *[a for tab in tables for a in tab], bounds, ts, seg_start, plan.entry_recorder, plan.entry_row,
           recorders, plan.recorded_nodes, solver_code(solver.solver), dt.type(solver.rtol), dt.type(solver.atol),
           dt.type(solver.dt0), dt.type(solver.max_dt), solver.max_steps, solver.dense_threshold, int(n_threads))
    saved = {g: out.reshape(B + rec.shape) for g, rec, out in zip(plan.groups, plan.recorders, r["recorded"])}
    return Result(saved=saved, final_charges=Parameter(r["final_charges"].reshape(B + (cc.n_free,)), (cc.n_free,)),
                  status=r["status"].reshape(B), steps=r["steps"].reshape(B), rejected=r["rejected"].reshape(B),
                  rhs_calls=r["rhs_calls"].reshape(B), t_reached=r["t_reached"].reshape(B), batch_shape=B,
                  n_factorizations=int(r["n_factorizations"]))
