"""C1-C7: closed-form circuit solutions as oracles. Each derivation is in the
test's docstring."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import project_ekv as ekv
from project_ekv.simulate import make_core
from project_ekv import Parameter as P

from conftest import saves, volts_of, charges_of

TIGHT = dict(rtol=1e-10, atol=1e-13)
SOLVERS = ["dopri5", "rodas4"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_C1_nmos_discharge(solver):
    """NMOS with source = body = 0, gate at V_g, drain on a capacitor C to ground.
    I_d = K (e^{-V} - 1) with K = scale e^{V_g/n}; q = C V, so
    C dV/dt = K (e^{-V} - 1). With y = e^V: dy/(1 - y) = (K/C) dt, hence
    e^{V(t)} - 1 = (e^{V0} - 1) e^{-K t / C}."""
    g, d, gate = ekv.Node(), ekv.Node(), ekv.Node()
    scale, n, vg, C, v0 = 1.7, 1.3, 2.2, 0.8, 3.0
    src = {ekv.VoltageSource([g]): P(0.0), ekv.VoltageSource([gate]): P(vg)}
    cc = ekv.CompiledCircuit([ekv.NMOS(g, d, gate, g, n=P(n), scale=P(scale)), ekv.Capacitor([d, g], P(C)), *src])
    ts = np.linspace(0, 2.0, 21)
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {d: P(v0)}), ekv.InputSchedule([0.0, 2.0], src),
                     saves(ts, [d]), ekv.SolverSpec(solver=solver, **TIGHT))
    K = scale * np.exp(vg / n)
    exact = np.log(1 + (np.exp(v0) - 1) * np.exp(-K * ts / C))
    assert r.ok and np.max(np.abs(volts_of(r)[:, 0] - exact)) < 1e-9


@pytest.mark.parametrize("solver", SOLVERS)
def test_C2_pmos_charge_up(solver):
    """PMOS with source = body = V_dd, gate at V_g, drain on C to ground.
    I_d = K (1 - e^{V - V_dd}) with K = scale e^{(V_dd - V_g)/n}. With
    z = e^{V_dd - V}: dz/dt = -(K/C)(z - 1), so
    e^{V_dd - V(t)} - 1 = (e^{V_dd - V0} - 1) e^{-K t / C}."""
    p, g, d, gate = (ekv.Node() for _ in range(4))
    scale, n, vdd, vg, C, v0 = 0.6, 1.1, 3.5, 1.0, 1.5, 0.2
    src = {ekv.VoltageSource([p]): P(vdd), ekv.VoltageSource([g]): P(0.0), ekv.VoltageSource([gate]): P(vg)}
    cc = ekv.CompiledCircuit([ekv.PMOS(p, d, gate, p, n=P(n), scale=P(scale)), ekv.Capacitor([d, g], P(C)), *src])
    ts = np.linspace(0, 3.0, 31)
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {d: P(v0)}), ekv.InputSchedule([0.0, 3.0], src),
                     saves(ts, [d]), ekv.SolverSpec(solver=solver, **TIGHT))
    K = scale * np.exp((vdd - vg) / n)
    exact = vdd - np.log(1 + (np.exp(vdd - v0) - 1) * np.exp(-K * ts / C))
    assert r.ok and np.max(np.abs(volts_of(r)[:, 0] - exact)) < 1e-9


@pytest.mark.parametrize("solver", SOLVERS)
def test_C3_diode_connected_inverter_stationary_point(solver):
    """PMOS(source = body = V_dd, gate = output) and NMOS(source = body = 0,
    gate = V_in) on one output node, unit scales and slopes.
    PMOS: e^{V_dd - V} - 1; NMOS: e^{V_in}(e^{-V} - 1). The sum vanishes at
    V* = log((e^{V_dd} + e^{V_in}) / (1 + e^{V_in}))."""
    p, g, inp, out = (ekv.Node() for _ in range(4))
    vdd, vin = 3.0, 1.0
    src = {ekv.VoltageSource([p]): P(vdd), ekv.VoltageSource([g]): P(0.0), ekv.VoltageSource([inp]): P(vin)}
    cc = ekv.CompiledCircuit([ekv.ThreeTerminalPMOS(p, out, out), ekv.ThreeTerminalNMOS(g, out, inp),
                              ekv.Capacitor([out, g], P(1.0)), *src])
    v_star = np.log((np.exp(vdd) + np.exp(vin)) / (1 + np.exp(vin)))
    core = make_core(cc)
    assert core.set_capacitance(cc.capacitance) == ""
    core.set_parameters(cc.scale, cc.n)
    core.set_regulated(cc.regulated_voltages(src))
    assert abs(core.rhs(core.charges(np.array([v_star])))[0]) < 1e-12
    for v0 in (0.0, vdd, 5.0, -1.0):
        r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {out: P(v0)}), ekv.InputSchedule([0.0, 40.0], src),
                         saves([40.0], [out]), ekv.SolverSpec(solver=solver, **TIGHT))
        assert r.ok and abs(volts_of(r)[0, 0] - v_star) < 1e-8


@pytest.mark.parametrize("solver", SOLVERS)
def test_C4_transmission_gate_dac_stationary_point(rng, solver):
    """Inputs U_i each through a PMOS (source U_i, drain out, gate G_p,i, body V_dd)
    and an NMOS (source U_i, drain out, gate G_n,i, body 0). Into the output:
      NMOS_i: w_n,i (e^{-V} - e^{-U_i}),        w_n,i = s_n,i e^{G_n,i / n_n,i}
      PMOS_i: w_p,i (e^{U_i - V_dd} - e^{V - V_dd}),  w_p,i = s_p,i e^{(V_dd - G_p,i) / n_p,i}
    With y = e^V, S_n = sum w_n, S_p = sum w_p, A = sum w_n,i e^{-U_i},
    B = sum w_p,i e^{U_i - V_dd}:  -(S_p / e^{V_dd}) y^2 + (B - A) y + S_n = 0,
    so y = [(B - A) + sqrt((B - A)^2 + 4 S_n S_p e^{-V_dd})] / (2 S_p e^{-V_dd})."""
    n_in, vdd = 6, 4.0
    p, g, out = ekv.Node(), ekv.Node(), ekv.Node()
    ins = [ekv.Node() for _ in range(n_in)]
    gp = [ekv.Node() for _ in range(n_in)]
    gn = [ekv.Node() for _ in range(n_in)]
    sp, sn = rng.uniform(0.1, 2, n_in), rng.uniform(0.1, 2, n_in)
    npp, nn = rng.uniform(1.02, 2, n_in), rng.uniform(1.02, 2, n_in)
    vgp, vgn = rng.uniform(0, 5, n_in), rng.uniform(0, 5, n_in)
    u = rng.uniform(0, 5, n_in)
    comps = [ekv.Capacitor([out, g], P(1.0))]
    for i in range(n_in):
        comps.append(ekv.PMOS(ins[i], out, gp[i], p, n=P(npp[i]), scale=P(sp[i])))
        comps.append(ekv.NMOS(ins[i], out, gn[i], g, n=P(nn[i]), scale=P(sn[i])))
    src = {ekv.VoltageSource([p]): P(vdd), ekv.VoltageSource([g]): P(0.0)}
    src.update({ekv.VoltageSource([x]): P(float(v)) for x, v in zip(ins + gp + gn, np.concatenate([u, vgp, vgn]))})
    cc = ekv.CompiledCircuit([comps, list(src)])
    w_n, w_p = sn * np.exp(vgn / nn), sp * np.exp((vdd - vgp) / npp)
    S_n, S_p = w_n.sum(), w_p.sum()
    A, B = (w_n * np.exp(-u)).sum(), (w_p * np.exp(u - vdd)).sum()
    a = S_p * np.exp(-vdd)
    y = ((B - A) + np.sqrt((B - A) ** 2 + 4 * S_n * a)) / (2 * a)
    v_star = np.log(y)
    core = make_core(cc)
    assert core.set_capacitance(cc.capacitance) == ""
    core.set_parameters(cc.scale, cc.n)
    core.set_regulated(cc.regulated_voltages(src))
    assert abs(core.rhs(core.charges(np.array([v_star])))[0]) < 1e-10 * (S_n + S_p)
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {out: P(0.0)}), ekv.InputSchedule([0.0, 30.0], src),
                     saves([30.0], [out]), ekv.SolverSpec(solver=solver, **TIGHT))
    assert r.ok and abs(volts_of(r)[0, 0] - v_star) < 1e-8


@pytest.mark.parametrize("solver", SOLVERS)
def test_C5_capacitive_divider_input_step(solver):
    """Free node f with C1 to the input and C2 to ground, no transistors.
    Charge is continuous across an input step dV (stitched segments), so f
    jumps by C1 dV / (C1 + C2) and then stays constant."""
    inp, g, f = ekv.Node(), ekv.Node(), ekv.Node()
    C1, C2, dv = 1.5, 2.5, 3.0
    vin, vss = ekv.VoltageSource([inp]), ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([vin, vss, ekv.Capacitor([f, inp], P(C1)), ekv.Capacitor([f, g], P(C2))])
    s0, s1 = {vin: P(0.0), vss: P(0.0)}, {vin: P(dv), vss: P(0.0)}
    q0 = ekv.voltages_to_charges(cc, s0, {f: P(0.0)})
    r0 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], s0), saves([1.0], [f]), ekv.SolverSpec(solver=solver))
    r1 = ekv.simulate(cc, r0.final_charges, ekv.InputSchedule([1.0, 2.0], s1), saves([1.0, 2.0], [f]),
                      ekv.SolverSpec(solver=solver))
    assert r0.ok and r1.ok
    assert np.array_equal(charges_of(r1)[0], charges_of(r0)[0])
    assert np.allclose(volts_of(r1)[:, 0], C1 * dv / (C1 + C2), rtol=1e-13)
    assert np.allclose(ekv.charges_to_voltages(cc, s1, r1.final_charges)[0], C1 * dv / (C1 + C2))


@pytest.mark.parametrize("solver", SOLVERS)
def test_C6_small_signal_coupled_rc(solver):
    """Two free nodes with self capacitances, a coupling capacitor and NMOS leaks
    (source = body = 0, gate at G_i): I_i = e^{G_i}(e^{-V_i} - 1) ~ -e^{G_i} V_i.
    For small amplitudes dq/dt = -G V with q = C V, so V(t) = expm(-C^{-1} G t) V0."""
    from scipy.linalg import expm
    g, f1, f2, g1, g2 = (ekv.Node() for _ in range(5))
    C = np.array([[1.0 + 0.4, -0.4], [-0.4, 2.0 + 0.4]])
    G = np.diag(np.exp([0.5, 1.5]))
    src = {ekv.VoltageSource([g]): P(0.0), ekv.VoltageSource([g1]): P(0.5), ekv.VoltageSource([g2]): P(1.5)}
    cc = ekv.CompiledCircuit([ekv.NMOS(g, f1, g1, g), ekv.NMOS(g, f2, g2, g), ekv.Capacitor([f1, g], P(1.0)),
                              ekv.Capacitor([f2, g], P(2.0)), ekv.Capacitor([f1, f2], P(0.4)), *src])
    amp = 1e-4
    v0 = amp * np.array([1.0, -0.6])
    ts = np.linspace(0, 3.0, 13)
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {f1: P(v0[0]), f2: P(v0[1])}),
                     ekv.InputSchedule([0.0, 3.0], src), saves(ts, [f1, f2]),
                     ekv.SolverSpec(solver=solver, rtol=1e-12, atol=1e-16))
    assert r.ok
    lin = np.array([expm(-np.linalg.solve(C, G) * t) @ v0 for t in ts])
    # nonlinearity is O(amp^2): relative deviation ~ amp/2
    assert np.max(np.abs(volts_of(r) - lin)) < 1e-4 * amp


@pytest.mark.parametrize("solver", SOLVERS)
def test_C7_two_node_nand_against_hand_written_ode(solver):
    """5-transistor NAND (P1: Vdd->out gate A; P2: Vdd->out gate B; N1: gnd->int
    gate B; N2: int->out gate A; P3: Vdd->int gate B), unit capacitors on out and
    int to ground, written out by hand in voltage form and integrated by SciPy."""
    p, g, a, b, out, mid = (ekv.Node(x) for x in ("p", "g", "a", "b", "out", "mid"))
    ap, an, vdd = 0.7, 1.0, 3.5
    comps = [ekv.PMOS(p, out, a, p, scale=P(ap)), ekv.PMOS(p, out, b, p, scale=P(ap)), ekv.NMOS(g, mid, b, g, scale=P(an)),
             ekv.NMOS(mid, out, a, g, scale=P(an)), ekv.PMOS(p, mid, b, p, scale=P(ap)),
             ekv.Capacitor([out, g], P(1.0)), ekv.Capacitor([mid, g], P(1.0))]
    vdd_s, vss_s, va_s, vb_s = (ekv.VoltageSource([x]) for x in (p, g, a, b))
    cc = ekv.CompiledCircuit([comps, vdd_s, vss_s, va_s, vb_s])

    def hand_rhs(va, vb):
        def f(t, v):
            vo, vm = v
            p1 = ap * np.exp(vdd - va) * (1 - np.exp(vo - vdd))         # PMOS s=Vdd, d=out, g=A, b=Vdd
            p2 = ap * np.exp(vdd - vb) * (1 - np.exp(vo - vdd))
            p3 = ap * np.exp(vdd - vb) * (1 - np.exp(vm - vdd))         # into mid
            n1 = an * np.exp(vb) * (np.exp(-vm) - 1)                     # NMOS s=0, d=mid, g=B: into mid
            n2 = an * np.exp(va) * (np.exp(-vo) - np.exp(-vm))          # NMOS s=mid, d=out, g=A, b=0: into out
            return np.array([p1 + p2 + n2, p3 + n1 - n2])
        return f

    ts = np.linspace(0, 20.0 / np.exp(vdd) * 10, 25)
    for (va, vb), (vo0, vm0) in [((0, 0), (0, 0)), ((0, vdd), (0, 0)), ((vdd, 0), (0, 0)), ((vdd, vdd), (vdd, vdd)),
                                 ((vdd, vdd), (0, 0)), ((0, 0), (vdd, vdd))]:
        src = {vdd_s: P(vdd), vss_s: P(0.0), va_s: P(va), vb_s: P(vb)}
        q0 = ekv.voltages_to_charges(cc, src, {out: P(vo0), mid: P(vm0)})
        r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, ts[-1]], src), saves(ts, [out, mid]),
                         ekv.SolverSpec(solver=solver, rtol=1e-10, atol=1e-12))
        ref = solve_ivp(hand_rhs(va, vb), (0, ts[-1]), [vo0, vm0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=ts)
        assert r.ok
        assert np.max(np.abs(volts_of(r) - ref.y.T)) < 1e-8
