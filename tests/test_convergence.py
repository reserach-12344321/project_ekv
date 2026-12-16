"""D1, D3: convergence on real circuits against SciPy on the NumPy reference RHS."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import project_ekv as ekv
from project_ekv import Parameter as P

from conftest import saves, volts_of
import reference


def inverter_chain(n_stages, vdd=3.0):
    power, ground, inp = ekv.Node("p"), ekv.Node("g"), ekv.Node("in")
    nodes = [ekv.Node(f"s{i}") for i in range(n_stages)]
    comps, prev = [], inp
    for i, out in enumerate(nodes):
        comps += [ekv.PMOS(power, out, prev, power, scale=P(0.7)), ekv.NMOS(ground, out, prev, ground, scale=P(1.0)),
                  ekv.Capacitor([out, ground], P(1.0 + 0.1 * i))]
        if i > 0:
            comps.append(ekv.Capacitor([out, nodes[i - 1]], P(0.2)))  # some coupling
        prev = out
    srcs = {ekv.VoltageSource([power]): P(vdd), ekv.VoltageSource([ground]): P(0.0), ekv.VoltageSource([inp]): P(vdd)}
    return ekv.CompiledCircuit([comps, list(srcs)]), srcs, nodes


@pytest.mark.parametrize("solver", ["dopri5", "rodas4"])
def test_D1_inverter_chain_convergence(solver):
    cc, srcs, nodes = inverter_chain(8)
    vdd = 3.0
    v0 = [0.0 if i % 2 else vdd for i in range(8)]  # settled for input 0; input is vdd, so an edge propagates
    q0 = ekv.voltages_to_charges(cc, srcs, {n: P(v) for n, v in zip(nodes, v0)})
    v_reg = cc.regulated_voltages(srcs)
    t1 = 12.0
    ts = np.linspace(0, t1, 25)

    def f(t, q):
        return reference.rhs(cc.transistor_terminals, cc.transistor_polarity, cc.scale, cc.n, cc.capacitor_nodes,
                             cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)

    ref = solve_ivp(f, (0, t1), q0, method="DOP853", rtol=1e-12, atol=1e-14, t_eval=ts)
    ref_v = ekv.charges_to_voltages(cc, srcs, ref.y.T)
    errs = []
    for rtol in (1e-4, 1e-6, 1e-8):
        r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, t1], srcs), saves(ts, cc.free_nodes),
                         ekv.SolverSpec(solver=solver, rtol=rtol, atol=rtol * 1e-3))
        assert r.ok
        err = np.max(np.abs(volts_of(r) - ref_v)) / vdd
        errs.append(err)
        assert err < (100 if solver == "dopri5" else 1000) * rtol
    assert errs[0] > errs[1] > errs[2]
    # the first stage switched low and the last stage moved
    assert ref_v[-1, 0] < 0.5 and abs(ref_v[-1, -1] - ref_v[0, -1]) > 1.0


def test_D3_long_time_stability_at_fixed_point():
    cc, srcs, nodes = inverter_chain(4)
    vdd = 3.0
    v0 = [0.0, vdd, 0.0, vdd]  # input high -> stage 1 low, alternating
    q0 = ekv.voltages_to_charges(cc, srcs, {n: P(v) for n, v in zip(nodes, v0)})
    settle = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 50.0], srcs), saves([], nodes),
                          ekv.SolverSpec(rtol=1e-10, atol=1e-13))
    long = ekv.simulate(cc, settle.final_charges, ekv.InputSchedule([0.0, 5000.0], srcs), saves([5000.0], nodes),
                        ekv.SolverSpec(rtol=1e-8, atol=1e-11))
    assert settle.ok and long.ok
    v_settled = ekv.charges_to_voltages(cc, srcs, settle.final_charges)
    assert np.max(np.abs(volts_of(long)[0] - v_settled)) < 1e-7


def test_rodas4_is_not_stability_limited_when_settled():
    """After the edge has passed, the explicit solver idles at its stability
    limit while the Rosenbrock solver takes steps set by accuracy alone."""
    cc, srcs, nodes = inverter_chain(8)
    vdd = 3.0
    v0 = [0.0 if i % 2 else vdd for i in range(8)]
    q0 = ekv.voltages_to_charges(cc, srcs, {n: P(v) for n, v in zip(nodes, v0)})
    settle = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 40.0], srcs), saves([], nodes),
                          ekv.SolverSpec(solver="rodas4", rtol=1e-10, atol=1e-13))
    assert settle.ok
    t1 = 400.0
    ex = ekv.simulate(cc, settle.final_charges, ekv.InputSchedule([0.0, t1], srcs), saves([t1], nodes[-1:]),
                      ekv.SolverSpec(solver="dopri5", rtol=1e-6, atol=1e-9))
    im = ekv.simulate(cc, settle.final_charges, ekv.InputSchedule([0.0, t1], srcs), saves([t1], nodes[-1:]),
                      ekv.SolverSpec(solver="rodas4", rtol=1e-6, atol=1e-9))
    assert ex.ok and im.ok
    assert int(im.steps) * 10 < int(ex.steps)
    assert abs(volts_of(im)[0, 0] - volts_of(ex)[0, 0]) < 1e-5
