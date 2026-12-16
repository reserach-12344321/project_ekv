"""The C++ multi-segment runner: equivalence with Python stitching, boundary
semantics, failure handling, batching over schedules, serialization."""

import os

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P

from conftest import saves, through_files, volts_of, charges_of
from project_ekv import _core


def chain(n_stages, vdd=3.0):
    power, ground, inp = ekv.Node("p"), ekv.Node("g"), ekv.Node("in")
    nodes = [ekv.Node(f"s{i}") for i in range(n_stages)]
    comps, prev = [], inp
    for i, out in enumerate(nodes):
        comps += [ekv.PMOS(power, out, prev, power, scale=P(0.7)), ekv.NMOS(ground, out, prev, ground),
                  ekv.Capacitor([out, ground], P(1.0)), ekv.Capacitor([out, inp], P(0.2))]  # coupling to the input
        prev = out
    vdd_s, vss_s, vin_s = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([comps, vdd_s, vss_s, vin_s])
    return cc, vdd_s, vss_s, vin_s, nodes


def test_schedule_equals_python_stitching_bit_for_bit():
    cc, vdd_s, vss_s, vin_s, nodes = chain(4)
    levels = np.array([3.0, 0.0, 3.0, 0.0])
    times = np.array([0.0, 5.0, 12.0, 20.0, 30.0])
    save_times = np.linspace(0, 30, 61)
    q0 = ekv.voltages_to_charges(cc, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}, {n: P((3.0 if i % 2 == 0 else 0.0)) for i, n in enumerate(nodes)})
    sched = ekv.simulate(cc, q0, ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels, (4,))}),
                         saves(save_times, nodes), ekv.SolverSpec(rtol=1e-8, atol=1e-11))
    assert sched.ok and charges_of(sched).shape == (61, 4)
    # Python outer loop with the same segment membership rule for save times
    seg = np.clip(np.searchsorted(times, save_times, side="right") - 1, 0, 3)
    q = q0
    chunks_q, chunks_v, steps = [], [], 0
    for k in range(4):
        ts = save_times[seg == k]
        r = ekv.simulate(cc, q,
                         ekv.InputSchedule([times[k], times[k + 1]], {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels[k])}),
                         saves(ts, nodes), ekv.SolverSpec(rtol=1e-8, atol=1e-11))
        assert r.ok
        chunks_q.append(charges_of(r)); chunks_v.append(volts_of(r)); steps += int(r.steps); q = r.final_charges
    assert np.array_equal(charges_of(sched), np.concatenate(chunks_q))
    assert np.array_equal(volts_of(sched), np.concatenate(chunks_v))
    assert np.array_equal(sched.final_charges, q)
    assert int(sched.steps) == steps
    # the input actually did something: stage 1 is low late in the first segment (input high)
    # and high late in the second (input low)
    assert volts_of(sched)[9, 0] < 0.5 and volts_of(sched)[23, 0] > 2.5


def test_boundary_save_times_are_right_continuous():
    """With a coupling capacitor to the input, the voltage jumps at a switch
    while the charge is continuous; the boundary sample reports the post-switch
    voltage."""
    cc, vdd_s, vss_s, vin_s, nodes = chain(1)
    q0 = ekv.voltages_to_charges(cc, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}, {nodes[0]: P(3.0)})
    times = [0.0, 1.0, 2.0]
    r = ekv.simulate(cc, q0,
                     ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.array([0.0, 3.0]), (2,))}),
                     saves([0.5, 1.0, 1.5, 2.0], nodes), ekv.SolverSpec())
    assert r.ok
    before = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}),
                          saves([1.0], nodes), ekv.SolverSpec())
    # charge at the boundary is the end of segment 1 (continuous)
    assert np.allclose(charges_of(r)[1], charges_of(before)[0])
    # the voltage reported at t = 1 is the post-switch value: jump of C_c dV / C_total = 0.2 * 3 / 1.2
    v_pre = volts_of(before)[0, 0]
    assert abs(volts_of(r)[1, 0] - (v_pre + 0.2 * 3.0 / 1.2)) < 1e-9
    assert abs(volts_of(r)[3, 0] - ekv.charges_to_voltages(cc, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(3.0)}, r.final_charges)[0]) < 1e-12


def test_failure_mid_schedule_skips_remaining_segments():
    cc, vdd_s, vss_s, vin_s, nodes = chain(2)
    q0 = np.zeros((3, 2))
    q0[1] = np.nan  # second simulation fails in segment 1 immediately
    inputs = ekv.InputSchedule([0.0, 1.0, 2.0, 3.0],
                               {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.array([0.0, 3.0, 0.0]), (3,))})
    r = ekv.simulate(cc, P(q0, (2,)), inputs, saves([0.5, 1.5, 2.5], nodes), ekv.SolverSpec())
    assert r.status.tolist() == [0, int(_core.Status.non_finite), 0]
    assert r.t_reached[1] == 0.0 and r.t_reached[0] == 3.0
    tiny = ekv.simulate(cc, P(np.zeros(2), (2,)), inputs, saves([], nodes), ekv.SolverSpec(max_steps=3))
    assert int(tiny.status) == int(_core.Status.max_steps) and float(tiny.t_reached) < 1.0


def test_batched_schedules_match_individual_runs():
    cc, vdd_s, vss_s, vin_s, nodes = chain(3)
    rng = np.random.default_rng(0)
    levels = rng.uniform(0, 3, size=(5, 3))          # 5 schedules of 3 segments
    times = [0.0, 4.0, 8.0, 12.0]
    ts = np.linspace(0, 12, 13)
    q0 = P(np.zeros(3), (3,))
    batch = ekv.simulate(cc, q0, ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels, (3,))}),
                         saves(ts, nodes), ekv.SolverSpec())
    assert batch.batch_shape == (5,) and batch.ok
    for i in range(5):
        single = ekv.simulate(cc, q0,
                              ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels[i], (3,))}),
                              saves(ts, nodes), ekv.SolverSpec())
        assert np.array_equal(volts_of(single), volts_of(batch)[i])
    with pytest.raises(ValueError, match="one value per segment"):
        ekv.simulate(cc, q0, ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.zeros(4), (4,))}),
                     saves(ts, nodes), ekv.SolverSpec())
    with pytest.raises(TypeError, match="must be a Parameter"):
        ekv.simulate(cc, q0, ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: np.zeros(3)}),
                     saves(ts, nodes), ekv.SolverSpec())
    with pytest.raises(ValueError, match="non-decreasing"):
        ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 2.0, 1.0], {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}),
                     saves([], nodes), ekv.SolverSpec())
    with pytest.raises(ValueError, match="at least two"):
        ekv.simulate(cc, q0, ekv.InputSchedule([0.0], {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}),
                     saves([], nodes), ekv.SolverSpec())


def test_schedule_serialization_round_trip(tmp_path):
    cc, vdd_s, vss_s, vin_s, nodes = chain(2)
    inputs = ekv.InputSchedule([0.0, 3.0, 6.0], {vdd_s: P(3.0), vss_s: P(0.0),
                                                 vin_s: P(np.array([[0.0, 3.0], [3.0, 0.0]]), (2,))})   # batch (2,), 2 segments
    q0, items, solver = P(np.zeros(2), (2,)), saves([1.0, 3.0, 6.0], [nodes[1]]), ekv.SolverSpec()
    cc2, q02, inputs2, items2, solver2 = through_files(tmp_path, cc, q0, inputs, items, solver)
    assert inputs2.n_segments == 2 and inputs2.values[cc2.sources[2]].shape == (2, 2)
    direct = ekv.simulate(cc, q0, inputs, items, solver)
    loaded = ekv.simulate(cc2, q02, inputs2, items2, solver2)
    assert np.array_equal(volts_of(direct), volts_of(loaded)) and direct.batch_shape == loaded.batch_shape == (2,)
