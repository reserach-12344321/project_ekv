"""B7/B8/F1/F2: batch runner behaviour."""

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P

from conftest import saves, volts_of, charges_of
from project_ekv import _core


def inverter_batch(rng, n_scale=7, n_cap=3):
    power, ground, inp, out = (ekv.Node(x) for x in ("p", "g", "in", "out"))
    circ = [ekv.PMOS(power, out, inp, power, scale=P(rng.uniform(0.3, 2.0, size=n_scale))),
            ekv.NMOS(ground, out, inp, ground),
            ekv.Capacitor([out, ground], P(rng.uniform(0.5, 2.0, size=(n_cap, 1))))]
    vdd, vss, vin = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([circ, vdd, vss, vin])
    return cc, {vdd: P(3.0), vss: P(0.0), vin: P(0.0)}, out


def test_F1_thread_count_does_not_change_results(rng):
    cc, srcs, out = inverter_batch(rng, n_scale=40, n_cap=5)
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0)})
    ts = np.linspace(0, 3, 7)
    r1 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]), ekv.SolverSpec(), n_threads=1)
    r8 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]), ekv.SolverSpec(), n_threads=8)
    assert r1.ok and r8.ok and r1.batch_shape == (5, 40)
    assert np.array_equal(charges_of(r1), charges_of(r8)) and np.array_equal(volts_of(r1), volts_of(r8))
    assert np.array_equal(r1.final_charges, r8.final_charges) and np.array_equal(r1.steps, r8.steps)


def test_B8_factorization_reuse(rng):
    cc, srcs, out = inverter_batch(rng, n_scale=50, n_cap=1)
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0)})
    r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], srcs), saves([1.0], [out]), ekv.SolverSpec(), n_threads=4)
    assert r.ok and r.n_factorizations <= 4  # at most one per thread
    cc2, srcs2, out2 = inverter_batch(rng, n_scale=1, n_cap=6)
    r2 = ekv.simulate(cc2, ekv.voltages_to_charges(cc2, srcs2, {out2: P(0.0)}), ekv.InputSchedule([0.0, 1.0], srcs2),
                      saves([1.0], [out2]), ekv.SolverSpec(), n_threads=1)
    assert r2.ok and r2.n_factorizations == 6


def test_F2_failures_are_isolated(rng):
    cc, srcs, out = inverter_batch(rng, n_scale=6, n_cap=1)
    q0 = np.zeros((6, 1))
    q0[2, 0] = np.nan
    q0 = P(q0, (1,))
    r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], srcs), saves([0.5, 1.0], [out]), ekv.SolverSpec())
    assert r.batch_shape == (1, 6)  # capacitance batch (1,) x scale batch (6,)
    assert r.status[0].tolist() == [0, 0, int(_core.Status.non_finite), 0, 0, 0]
    assert not r.ok
    good = ekv.simulate(cc, P(np.zeros((6, 1)), (1,)), ekv.InputSchedule([0.0, 1.0], srcs), saves([0.5, 1.0], [out]),
                        ekv.SolverSpec())
    for j in (0, 1, 3, 4, 5):
        assert np.array_equal(charges_of(r)[0, j], charges_of(good)[0, j])
    tiny = ekv.simulate(cc, P(np.zeros((6, 1)), (1,)), ekv.InputSchedule([0.0, 1.0], srcs), saves([0.5, 1.0], [out]),
                        ekv.SolverSpec(max_steps=2))
    assert np.all(tiny.status == int(_core.Status.max_steps)) and np.all(tiny.t_reached < 1.0)


def test_capacitance_error_status_per_simulation():
    """A non-SPD capacitance row cannot arise from positive capacitors, so the
    per-simulation code is exercised through the core directly."""
    g, f = ekv.Node(), ekv.Node()
    src = ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([src, ekv.Capacitor([f, g], P(1.0))])
    voltage = (0, False, np.array([0], np.int32), np.array([0, 1], np.int64), 1)   # node 0's voltage at 1 time
    r = _core.run_batch_f64(
        n_free=1, n_reg=1, terminals=np.zeros((0, 4), np.int32), polarity=np.zeros(0, np.int8),
        cap_nodes=np.array([[0, 1]], np.int32), scale=np.ones((1, 0)), scale_row=np.zeros(2, np.int64),
        n=np.ones((1, 0)), n_row=np.zeros(2, np.int64), capacitance=np.array([[1.0], [-1.0]]),
        cap_row=np.array([0, 1], np.int64), v_reg=np.zeros((1, 1)), v_reg_row=np.zeros(2, np.int64),
        q0=np.zeros((1, 1)), q0_row=np.zeros(2, np.int64), boundaries=np.array([0.0, 1.0]),
        save_times=np.array([1.0]), save_seg_start=np.array([0, 1], np.int64), entry_recorder=np.zeros(1, np.int32),
        entry_row=np.zeros(1, np.int64), recorders=[voltage], rec_nodes=np.zeros(0, np.int32), solver=0,
        rtol=1e-6, atol=1e-9, dt0=0.0, max_dt=np.inf, max_steps=1000, dense_threshold=128, n_threads=1)
    assert r["status"].tolist() == [0, int(_core.Status.capacitance_error)]
    assert r["recorded"][0].shape == (2, 1, 1) and r["recorded"][0][1, 0, 0] == 0.0


def test_broadcast_row_indices_cover_every_combination(rng):
    """Every (capacitance, scale, source) combination gets its own simulation."""
    power, ground, inp, out = (ekv.Node(x) for x in ("p", "g", "in", "out"))
    circ = [ekv.PMOS(power, out, inp, power, scale=P(np.array([0.5, 2.0]))), ekv.NMOS(ground, out, inp, ground),
            ekv.Capacitor([out, ground], P(np.array([[1.0], [3.0], [9.0]])))]
    vdd, vss, vin = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([circ, vdd, vss, vin])
    srcs = {vdd: P(3.0), vss: P(0.0), vin: P(np.array([0.0, 3.0]).reshape(2, 1, 1))}
    q0 = P(np.zeros(1), (1,))
    r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 0.3], srcs), saves([0.3], [out]), ekv.SolverSpec())
    assert r.batch_shape == (2, 3, 2)
    v = volts_of(r)[..., 0, 0]
    # input low -> output rises; larger cap -> slower; larger pmos scale -> faster
    assert np.all(v[0] > v[1])
    assert np.all(np.diff(v[0], axis=0) < 0)
    assert np.all(v[0, :, 1] > v[0, :, 0])


def test_float32_save_times_at_endpoints(rng):
    """Save times equal to t1 must survive the float32 conversion (regression)."""
    cc, srcs, out = inverter_batch(rng, n_scale=2, n_cap=1)
    t1 = 4.0 * 3.5 / np.exp(3.5) * 8 + 5.0
    r = ekv.simulate(cc, P(np.zeros(1), (1,)), ekv.InputSchedule([0.0, t1], srcs),
                     saves(np.linspace(0, t1, 7), [out]), ekv.SolverSpec(dtype=np.float32))
    assert r.ok and volts_of(r).dtype == np.float32


def test_rodas4_batch_matches_single_and_threads(rng):
    cc, srcs, out = inverter_batch(rng, n_scale=24, n_cap=3)
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0)})
    ts = np.linspace(0, 3, 7)
    r1 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]), ekv.SolverSpec(solver="rodas4"),
                      n_threads=1)
    r8 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]), ekv.SolverSpec(solver="rodas4"),
                      n_threads=8)
    assert r1.ok and r8.ok and np.array_equal(charges_of(r1), charges_of(r8)) and np.array_equal(r1.steps, r8.steps)
    explicit = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]),
                            ekv.SolverSpec(solver="dopri5", rtol=1e-10, atol=1e-13))
    assert np.max(np.abs(volts_of(r1) - volts_of(explicit))) < 1e-4
    with pytest.raises(ValueError, match="solver"):
        ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 3.0], srcs), saves(ts, [out]), ekv.SolverSpec(solver="bdf"))


@pytest.mark.parametrize("solver", ["dopri5", "rodas4"])
def test_float32_from_an_equilibrium_initial_state(solver):
    """f(q0) == 0 makes the initial-step heuristic fall back to an absolute default
    that float32 cannot resolve against the underflow threshold (regression)."""
    g, f, gate = ekv.Node(), ekv.Node(), ekv.Node()
    vss, vg = ekv.VoltageSource([g]), ekv.VoltageSource([gate])
    cc = ekv.CompiledCircuit([ekv.NMOS(g, f, gate, g), ekv.Capacitor([f, g], P(1.0)), vss, vg])
    for dt in (np.float32, np.float64):
        r = ekv.simulate(cc, P(np.zeros(1), (1,)), ekv.InputSchedule([0.0, 1.0], {vss: P(0.0), vg: P(2.0)}),
                         saves([1.0], [f]), ekv.SolverSpec(dtype=dt, solver=solver))
        assert r.ok and abs(float(volts_of(r)[0, 0])) < 1e-6
