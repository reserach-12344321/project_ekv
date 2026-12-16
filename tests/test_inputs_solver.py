"""`InputSchedule` (what drives a run) and `SolverSpec` (how it is integrated)."""

import copy
import math

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P


def test_input_schedule_construction_and_segments():
    a, b = ekv.VoltageSource([ekv.Node()]), ekv.VoltageSource([ekv.Node()])
    steps = P(np.array([[0.0, 3.0, 0.0], [3.0, 0.0, 3.0]]), (3,))          # batch (2,), 3 segments
    inputs = ekv.InputSchedule([0, 1, 2.5, 4], {a: P(3.5), b: steps})
    assert inputs.n_segments == 3 and inputs.times.dtype == np.float64 and not inputs.times.flags.writeable
    assert list(inputs.values) == [a, b] and inputs.values[b] is steps
    seg = inputs.segment(1)
    assert seg[a] is inputs.values[a] and seg[b].base_shape == () and seg[b].tolist() == [3.0, 0.0]
    assert inputs.segment(-1)[b].tolist() == [0.0, 3.0]
    with pytest.raises(IndexError):
        inputs.segment(3)
    with pytest.raises(AttributeError):
        inputs.times = [0.0, 1.0]
    # the tree functions see the values and nothing else; rebuilding keeps the sources as keys
    assert ekv.batch_shape(inputs) == (2,) and len(ekv.parameters(inputs)) == 2
    part = ekv.map_parameters(inputs, lambda p: P(np.asarray(p)[..., 1:, :], p.base_shape) if p.batch_shape else p)
    assert isinstance(part, ekv.InputSchedule) and list(part.values) == [a, b] and part.values[b].shape == (1, 3)
    assert part.times is inputs.times and inputs.values[b].shape == (2, 3)            # originals untouched
    assert copy.deepcopy(inputs).n_segments == 3


def test_input_schedule_validation():
    a = ekv.VoltageSource([ekv.Node()])
    with pytest.raises(ValueError, match="at least two"):
        ekv.InputSchedule([0.0], {a: P(0.0)})
    with pytest.raises(ValueError, match="at least two"):
        ekv.InputSchedule([[0.0, 1.0]], {a: P(0.0)})
    with pytest.raises(ValueError, match="non-decreasing"):
        ekv.InputSchedule([0.0, 2.0, 1.0], {a: P(0.0)})
    with pytest.raises(ValueError, match="finite"):
        ekv.InputSchedule([0.0, np.inf], {a: P(0.0)})
    with pytest.raises(TypeError, match="must be a Parameter"):
        ekv.InputSchedule([0.0, 1.0], {a: 0.0})
    with pytest.raises(ValueError, match="one value per segment"):
        ekv.InputSchedule([0.0, 1.0, 2.0], {a: P(np.zeros(3), (3,))})
    with pytest.raises(TypeError, match="keyed by VoltageSources"):
        ekv.InputSchedule([0.0, 1.0], {ekv.Node(): P(0.0)})
    with pytest.raises(TypeError, match="mapping"):
        ekv.InputSchedule([0.0, 1.0], [P(0.0)])
    ekv.InputSchedule([0.0, 0.0], {a: P(0.0)})                    # an empty segment is allowed


def test_solver_spec_defaults_and_validation():
    s = ekv.SolverSpec()
    assert (s.solver, s.rtol, s.atol, s.dt0, s.max_dt, s.max_steps, s.dtype, s.dense_threshold) == \
        ("rodas4", 1e-6, 1e-9, 0.0, math.inf, 1_000_000, "float64", 32)
    assert ekv.SolverSpec(dtype=np.float32).dtype == "float32" and ekv.SolverSpec(rtol=1).rtol == 1.0
    assert ekv.SolverSpec(rtol=1e-4) == ekv.SolverSpec(rtol=1e-4)      # a plain value: compares by contents
    with pytest.raises(ValueError, match="solver must be one of"):
        ekv.SolverSpec(solver="bdf")
    with pytest.raises(ValueError, match="dtype"):
        ekv.SolverSpec(dtype=np.float16)
    for bad in (dict(rtol=0.0), dict(atol=-1.0), dict(rtol=np.nan), dict(dt0=-1.0), dict(max_dt=0.0),
                dict(max_steps=0), dict(max_steps=2.5), dict(dense_threshold=-1), dict(max_steps=True)):
        with pytest.raises(ValueError):
            ekv.SolverSpec(**bad)
    with pytest.raises(AttributeError):
        s.rtol = 1e-3
