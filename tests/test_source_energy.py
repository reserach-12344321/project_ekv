"""H1-H5: charge and energy delivered by voltage sources (`EnergySaveGroup` and its kin).

Per segment of fixed source voltages, the charge a source pushed into the
circuit through one of its nodes r is

    Q_r(t) = [plate_r(t) - plate_r(t_k)] - integral_{t_k}^{t} I_trans,into r dt

(plate_r: charge on the capacitor plates attached to r, a state function;
the integral is carried as an extra state by the integrator) and the energy
is V_r Q_r. Derivations of the closed forms are in the test docstrings.
"""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import project_ekv as ekv
from project_ekv.simulate import make_core
from project_ekv import Parameter as P
from project_ekv import _core
import reference
from conftest import charges_of, random_circuit, recording_of, saves, through_files, volts_of

TIGHT = dict(rtol=1e-10, atol=1e-13)


def source_items(times, nodes, sources):
    """`save_items` recording the nodes and, for `sources`, every delivered-charge and energy kind: at
    `times` and per segment (one group of each kind; read with the functions below)."""
    return saves(times, nodes) + [ekv.SourceChargeSaveGroup(times, sources), ekv.EnergySaveGroup(times, sources),
                                  ekv.SegmentSourceChargeSaveGroup(sources), ekv.SegmentEnergySaveGroup(sources)]


def delivered_charge(res):
    return recording_of(res, ekv.SourceChargeSaveGroup)


def delivered_energy(res):
    return recording_of(res, ekv.EnergySaveGroup)


def segment_charge(res):
    return recording_of(res, ekv.SegmentSourceChargeSaveGroup)


def segment_energy(res):
    return recording_of(res, ekv.SegmentEnergySaveGroup)
SOLVERS = ["dopri5", "rodas4"]


def ready_core(cc, sources, record_all=True, dtype=np.float64, dense_threshold=32):
    core = make_core(cc, dtype)
    assert core.set_capacitance(np.ascontiguousarray(cc.capacitance, dtype=dtype), dense_threshold) == ""
    core.set_parameters(np.ascontiguousarray(cc.scale, dtype=dtype), np.ascontiguousarray(cc.n, dtype=dtype))
    if record_all:
        core.set_recorded(np.arange(cc.n_regulated, dtype=np.int32))
    core.set_regulated(np.ascontiguousarray(cc.regulated_voltages(sources), dtype=dtype))
    return core


# ----------------------------------------------------------------------------- H1
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-13), (np.float32, 2e-5)])
def test_H1_augmented_rhs_and_plate_term_match_reference(rng, dtype, tol):
    """The recorded components of the right-hand side are the transistor
    currents into the regulated nodes; the plate term differs from the
    reference plate charge by a constant (the V_r part)."""
    for _ in range(30):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 7)), n_reg=int(rng.integers(1, 4)),
                                                n_transistors=int(rng.integers(0, 10)), n_extra_caps=int(rng.integers(0, 6)))
        smap = {s: P(rng.uniform(-1, 4)) for s in sources}
        v_reg = cc.regulated_voltages(smap)
        core = ready_core(cc, smap, dtype=dtype)
        assert core.size == cc.n_free + cc.n_regulated
        q = rng.uniform(-3, 8, size=cc.n_free)
        y = np.concatenate([q, rng.uniform(-5, 5, size=cc.n_regulated)])   # recorded values do not feed back
        got = core.rhs(np.ascontiguousarray(y, dtype=dtype))
        v_free = reference.charges_to_voltages(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)
        voltages = np.concatenate([v_free, v_reg])
        currents = reference.transistor_currents(cc.transistor_terminals, cc.transistor_polarity, cc.scale, cc.n, voltages)
        want = reference.node_currents(cc.transistor_terminals, currents, cc.n_nodes)
        scale = np.max(np.abs(want)) + 1e-30
        assert np.max(np.abs(got - want)) / scale < tol
        v1, v2 = rng.uniform(-2, 2, size=(2, cc.n_free))
        d_core = core.plate_term(np.ascontiguousarray(v1, dtype=dtype)) - core.plate_term(np.ascontiguousarray(v2, dtype=dtype))
        d_ref = (reference.regulated_plate_charges(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, v1, v_reg)
                 - reference.regulated_plate_charges(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, v2, v_reg))
        assert np.max(np.abs(d_core - d_ref)) / (np.max(np.abs(d_ref)) + 1e-30) < tol


# ----------------------------------------------------------------------------- H2
@pytest.mark.parametrize("dense_threshold", [128, 0])
def test_H2_augmented_jacobian_via_solve_w(rng, dense_threshold):
    """W = inv_hg I - J on the augmented state; W u == r for u = solve_w(r),
    with J from central finite differences of the augmented rhs."""
    for _ in range(8):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(2, 7)), n_reg=int(rng.integers(1, 4)),
                                                n_transistors=int(rng.integers(1, 10)), n_extra_caps=int(rng.integers(0, 5)))
        smap = {s: P(rng.uniform(-1, 3)) for s in sources}
        core = ready_core(cc, smap, dense_threshold=dense_threshold)
        n = core.size
        y = np.concatenate([rng.uniform(-2, 4, size=cc.n_free), np.zeros(cc.n_regulated)])
        J = np.zeros((n, n))
        h = 1e-6
        for j in range(n):
            e = np.zeros(n)
            e[j] = h
            J[:, j] = (core.rhs(y + e) - core.rhs(y - e)) / (2 * h)
        assert np.all(J[:, cc.n_free:] == 0)            # recorded states feed nothing back
        inv_hg = 3.7
        r = rng.normal(size=n)
        u = core.solve_w(inv_hg, y, r)
        W = inv_hg * np.eye(n) - J
        assert np.allclose(W @ u, r, rtol=1e-6, atol=1e-6 * np.max(np.abs(r)))


# ----------------------------------------------------------------------------- H3
def pmos_charge_up(cap_to):
    """PMOS with source = body = V_dd, gate at V_g, drain on C to `cap_to`
    ("ground" or "power"). V(t) = V_dd - log(1 + (e^{V_dd - V0} - 1) e^{-K t / C}),
    K = scale e^{(V_dd - V_g)/n}, independent of where the capacitor goes (B6)."""
    p, g, d, gate = ekv.Node("p"), ekv.Node("g"), ekv.Node("d"), ekv.Node("gate")
    scale, n, vdd, vg, C, v0 = 0.6, 1.1, 3.5, 1.0, 1.5, 0.2
    vdd_s, g_s, gate_s = ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([gate])
    src = {vdd_s: P(vdd), g_s: P(0.0), gate_s: P(vg)}
    other = {"ground": g, "power": p}[cap_to]
    cc = ekv.CompiledCircuit([ekv.PMOS(p, d, gate, p, n=P(n), scale=P(scale)), ekv.Capacitor([d, other], P(C)), *src])
    ts = np.linspace(0, 3.0, 31)
    K = scale * np.exp((vdd - vg) / n)
    exact = vdd - np.log(1 + np.expm1(vdd - v0) * np.exp(-K * ts / C))
    return cc, src, d, (vdd_s, g_s, gate_s), ts, exact, C, v0, vdd


@pytest.mark.parametrize("solver", SOLVERS)
def test_H3_pmos_charge_up_capacitor_to_ground(solver):
    """The charge that reaches the capacitor came out of V_dd through the PMOS:
    Q_vdd = C (V - V0), E_vdd = V_dd Q_vdd. The gate carries nothing. Ground
    takes the same charge off the other plate at zero volts: Q_g = -C (V - V0), E_g = 0."""
    cc, src, d, (vdd_s, g_s, gate_s), ts, exact, C, v0, vdd = pmos_charge_up("ground")
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {d: P(v0)}), ekv.InputSchedule([0.0, 3.0], src),
                     source_items(ts, [d], [vdd_s, gate_s, g_s]), ekv.SolverSpec(solver=solver, **TIGHT))
    assert r.ok and np.max(np.abs(volts_of(r)[:, 0] - exact)) < 1e-9
    assert delivered_charge(r).shape == (31, 3) and segment_charge(r).shape == (1, 3)
    q_exp = C * (exact - v0)
    assert np.max(np.abs(delivered_charge(r)[:, 0] - q_exp)) < 1e-8
    assert np.max(np.abs(delivered_energy(r)[:, 0] - vdd * q_exp)) < 1e-8
    assert np.all(delivered_charge(r)[:, 1] == 0) and np.all(delivered_energy(r)[:, 1] == 0)
    assert np.max(np.abs(delivered_charge(r)[:, 2] + q_exp)) < 1e-8
    assert np.all(delivered_energy(r)[:, 2] == 0)
    assert np.allclose(segment_charge(r)[0], delivered_charge(r)[-1], rtol=0, atol=1e-12)
    assert np.allclose(segment_energy(r)[0], delivered_energy(r)[-1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_H3_pmos_charge_up_capacitor_to_power(solver):
    """Same dynamics with the capacitor to V_dd: the charge loops out of V_dd
    through the PMOS and back into V_dd through the capacitor, so V_dd delivers
    nothing. This fails if the capacitor term is missing."""
    cc, src, d, (vdd_s, g_s, gate_s), ts, exact, C, v0, vdd = pmos_charge_up("power")
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {d: P(v0)}), ekv.InputSchedule([0.0, 3.0], src),
                     source_items(ts, [d], [vdd_s]), ekv.SolverSpec(solver=solver, **TIGHT))
    assert r.ok and np.max(np.abs(volts_of(r)[:, 0] - exact)) < 1e-9
    assert np.max(np.abs(delivered_charge(r))) < 1e-8 and np.max(np.abs(delivered_energy(r))) < 1e-8
    assert np.max(np.abs(segment_charge(r))) < 1e-8


@pytest.mark.parametrize("solver", SOLVERS)
def test_H3_nmos_discharge_ground_delivers_nothing(solver):
    """NMOS from ground to a capacitor to ground: the charge leaves the plate,
    goes through the transistor and returns to the other plate. Q_ground = 0."""
    g, d, gate = ekv.Node(), ekv.Node(), ekv.Node()
    g_s, gate_s = ekv.VoltageSource([g]), ekv.VoltageSource([gate])
    src = {g_s: P(0.0), gate_s: P(2.2)}
    cc = ekv.CompiledCircuit([ekv.NMOS(g, d, gate, g, n=P(1.3), scale=P(1.7)), ekv.Capacitor([d, g], P(0.8)), *src])
    ts = np.linspace(0, 2.0, 21)
    r = ekv.simulate(cc, ekv.voltages_to_charges(cc, src, {d: P(3.0)}), ekv.InputSchedule([0.0, 2.0], src),
                     source_items(ts, [d], [g_s, gate_s]), ekv.SolverSpec(solver=solver, **TIGHT))
    assert r.ok and volts_of(r)[-1, 0] < 0.1
    assert np.max(np.abs(delivered_charge(r))) < 1e-8 and np.all(delivered_energy(r) == 0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_H3_leak_transistor_between_rails(solver):
    """NMOS with source = body = ground, drain = V_dd, regulated gate: constant
    current I = scale e^{V_g/n} (1 - e^{-V_dd}) out of V_dd, so
    Q_vdd = I t, E_vdd = V_dd I t, Q_ground = -I t. A transistor with both source
    and drain regulated must be kept for this to work."""
    p, g, gate, f = ekv.Node("p"), ekv.Node("g"), ekv.Node("gate"), ekv.Node("f")
    scale, n, vdd, vg = 0.9, 1.4, 3.0, 1.5
    vdd_s, g_s, gate_s = ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([gate])
    src = {vdd_s: P(vdd), g_s: P(0.0), gate_s: P(vg)}
    cc = ekv.CompiledCircuit([ekv.NMOS(g, p, gate, g, n=P(n), scale=P(scale)), ekv.Capacitor([f, g], P(1.0)), *src])
    assert cc.n_transistors == 1
    ts = np.linspace(0, 5.0, 11)
    r = ekv.simulate(cc, P(np.zeros(1), (1,)), ekv.InputSchedule([0.0, 5.0], src),
                     source_items(ts, [f], [vdd_s, g_s, gate_s]), ekv.SolverSpec(solver=solver))
    I = scale * np.exp(vg / n) * (1 - np.exp(-vdd))
    assert r.ok
    assert np.allclose(delivered_charge(r)[:, 0], I * ts, rtol=1e-12, atol=1e-12)
    assert np.allclose(delivered_energy(r)[:, 0], vdd * I * ts, rtol=1e-12, atol=1e-12)
    assert np.allclose(delivered_charge(r)[:, 1], -I * ts, rtol=1e-12, atol=1e-12)
    assert np.all(delivered_energy(r)[:, 1] == 0) and np.all(delivered_charge(r)[:, 2] == 0)
    assert np.allclose(segment_charge(r)[0], [I * 5, -I * 5, 0], rtol=1e-12)


# ----------------------------------------------------------------------------- H4
def chain_with_leak(n_stages, vdd=3.0, couple=True):
    """Inverter chain with coupling capacitors to the input, a load capacitor to
    V_dd on stage 1, and a leak transistor between the rails gated by stage 0.
    With couple=False the coupling capacitors go to ground instead, so no
    capacitor touches the input, the only source that steps."""
    power, ground, inp = ekv.Node("p"), ekv.Node("g"), ekv.Node("in")
    nodes = [ekv.Node(f"s{i}") for i in range(n_stages)]
    comps, prev = [], inp
    for i, out in enumerate(nodes):
        comps += [ekv.PMOS(power, out, prev, power, scale=P(0.7)), ekv.NMOS(ground, out, prev, ground),
                  ekv.Capacitor([out, ground], P(1.0)), ekv.Capacitor([out, inp if couple else ground], P(0.2))]
        if i > 0:
            comps.append(ekv.Capacitor([out, nodes[i - 1]], P(0.15)))
        prev = out
    comps += [ekv.Capacitor([nodes[1], power], P(0.5)), ekv.NMOS(ground, power, nodes[0], ground, scale=P(0.3))]
    vdd_s, vss_s, vin_s = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([comps, vdd_s, vss_s, vin_s])
    return cc, (vdd_s, vss_s, vin_s), nodes


def switch_reference(cc, dv_reg, capacitance=None):
    """Charge per regulated node in an instantaneous step dv_reg of the regulated voltages, free charges held:
    S dv_reg with S = C_rr - C_rf C_ff^-1 C_fr the capacitance the regulated nodes see (the Schur complement
    of the full capacitance matrix, capacitors between regulated nodes included). Also returns S."""
    cap = cc.capacitance if capacitance is None else capacitance
    full = reference.capacitance_matrix(cc.capacitor_nodes, cap, cc.n_nodes)
    F = cc.n_free
    S = full[F:, F:] - full[F:, :F] @ np.linalg.solve(full[:F, :F], full[:F, F:])
    return S @ dv_reg, S


def oracle_segment(cc, q0, v_reg, t0, t1, t_eval):
    """SciPy DOP853 at 1e-12 on the reference equations with, appended to the
    state, the transistor current into every regulated node and the transistor
    dissipation, all integrated from t0. Returns (free voltages, delivered charge
    per regulated node, dissipation, stored energy) at t_eval followed by t1 if
    t_eval does not already end there, and q(t1)."""
    F, R = cc.n_free, cc.n_regulated
    args = (cc.transistor_terminals, cc.transistor_polarity, cc.scale, cc.n)
    cap = (cc.capacitor_nodes, cc.capacitance)

    def f(t, y):
        v_free = reference.charges_to_voltages(*cap, F, R, y[:F], v_reg)
        voltages = np.concatenate([v_free, v_reg])
        currents = reference.transistor_currents(*args, voltages)
        node = reference.node_currents(cc.transistor_terminals, currents, F + R)
        return np.concatenate([node, [reference.transistor_dissipation(*args, voltages)]])

    y0 = np.concatenate([q0, np.zeros(R + 1)])
    grid = np.append(t_eval, t1) if t_eval[-1] < t1 else np.asarray(t_eval)
    sol = solve_ivp(f, (t0, t1), y0, method="DOP853", rtol=1e-12, atol=1e-14, t_eval=grid)
    assert sol.success
    v0 = reference.charges_to_voltages(*cap, F, R, q0, v_reg)
    plate0 = reference.regulated_plate_charges(*cap, F, R, v0, v_reg)
    v_free, delivered, dissipation, stored = [], [], [], []
    for y in sol.y.T:
        v = reference.charges_to_voltages(*cap, F, R, y[:F], v_reg)
        v_free.append(v)
        delivered.append(reference.regulated_plate_charges(*cap, F, R, v, v_reg) - plate0 - y[F:F + R])
        dissipation.append(y[F + R])
        stored.append(reference.stored_energy(*cap, np.concatenate([v, v_reg])))
    return np.array(v_free), np.array(delivered), np.array(dissipation), np.array(stored), sol.y[:F, -1]


def test_H4_schedule_against_oracle_and_conservation():
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(3)
    vdd = 3.0
    levels = np.array([0.0, vdd, 0.0])
    times = np.array([0.0, 3.0, 6.0, 9.0])
    ts = np.linspace(0, 9, 37)                     # includes the boundaries 3 and 6
    K = len(times) - 1
    seg = np.clip(np.searchsorted(times, ts, side="right") - 1, 0, K - 1)
    srcs = {vdd_s: P(vdd), vss_s: P(0.0), vin_s: P(levels, (K,))}
    q0 = ekv.voltages_to_charges(cc, {vdd_s: P(vdd), vss_s: P(0.0), vin_s: P(0.0)},
                                 {n: P(vdd if i % 2 == 0 else 0.0) for i, n in enumerate(nodes)})
    order = [vin_s, vdd_s, vss_s]
    r = ekv.simulate(cc, q0, ekv.InputSchedule(times, srcs), source_items(ts, nodes, order),
                     ekv.SolverSpec(rtol=1e-9, atol=1e-12))
    assert r.ok and delivered_energy(r).shape == (37, 3) and segment_energy(r).shape == (K, 3)
    reg_src = cc.regulated_source
    col = {src: j for j, src in enumerate(order)}

    def per_source(per_node):   # (..., R) -> (..., 3) in `order`
        out = np.zeros(per_node.shape[:-1] + (3,))
        for s_idx, src in enumerate(cc.sources):
            out[..., col[src]] += per_node[..., reg_src == s_idx].sum(-1)
        return out

    q = np.asarray(q0)
    v_prev = None
    for k in range(K):
        v_reg = cc.regulated_voltages({vdd_s: P(vdd), vss_s: P(0.0), vin_s: P(levels[k])})
        rows = np.flatnonzero(seg == k)
        m = len(rows)
        v_free, delivered, D, U, q_end = oracle_segment(cc, q, v_reg, times[k], times[k + 1], ts[rows])
        # the switch that opens the segment (none for the first): charge S dv per node, delivered at the new voltage
        kick = np.zeros(cc.n_regulated) if v_prev is None else switch_reference(cc, v_reg - v_prev)[0]
        kick_q, kick_e = per_source(kick), per_source(kick * v_reg)
        q_ref, e_ref = kick_q + per_source(delivered), kick_e + per_source(delivered * v_reg)
        # the first save time of the segment is its start: it reads the switch alone
        assert np.max(np.abs(delivered_charge(r)[rows[0]] - kick_q)) < 1e-12
        assert np.max(np.abs(delivered_energy(r)[rows[0]] - kick_e)) < 1e-12
        assert (k == 0) == (np.abs(kick_q).max() == 0)       # the input steps at both boundaries and is coupled
        # per-source series and segment totals against the oracle
        assert np.max(np.abs(volts_of(r)[rows] - v_free[:m])) < 1e-7
        assert np.max(np.abs(delivered_charge(r)[rows] - q_ref[:m])) < 1e-6
        assert np.max(np.abs(delivered_energy(r)[rows] - e_ref[:m])) < 1e-6
        assert np.max(np.abs(segment_charge(r)[k] - q_ref[-1])) < 1e-6
        assert np.max(np.abs(segment_energy(r)[k] - e_ref[-1])) < 1e-6
        # conservation: total charge zero; within the segment, energy = stored-energy change + dissipation
        assert np.max(np.abs(delivered_charge(r)[rows].sum(1))) < 1e-6
        in_segment = delivered_energy(r)[rows].sum(1) - kick_e.sum()
        assert np.max(np.abs(in_segment - (U[:m] - U[0] + D[:m]))) < 1e-6
        assert abs(segment_energy(r)[k].sum() - kick_e.sum() - (U[-1] - U[0] + D[-1])) < 1e-6
        assert np.all(D[1:] >= D[:-1]) and D[-1] > 1e-3    # transistors only dissipate, and did
        # the same identity holds for the oracle's own numbers (checks the derivation)
        assert np.max(np.abs(e_ref.sum(1) - kick_e.sum() - (U - U[0] + D))) < 1e-9
        # the switch: its energy = stored-energy change across it + the loss 1/2 dv^T S dv
        if v_prev is not None:
            cap = (cc.capacitor_nodes, cc.capacitance)
            before = np.concatenate([reference.charges_to_voltages(*cap, cc.n_free, cc.n_regulated, q, v_prev), v_prev])
            dv = v_reg - v_prev
            S = switch_reference(cc, dv)[1]
            assert abs(kick_e.sum() - (U[0] - reference.stored_energy(*cap, before) + 0.5 * dv @ S @ dv)) < 1e-12
        q, v_prev = q_end, v_reg
    # V_dd pays in every segment (leak plus switching); ground never does
    assert np.all(segment_energy(r)[:, 1] > 1.0) and np.all(segment_energy(r)[:, 2] == 0)


# ----------------------------------------------------------------------------- H5
def h5_runs(couple):
    """A three-segment schedule and the same segments run one by one from the carried charges."""
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(2, couple=couple)
    levels, times = np.array([3.0, 0.0, 3.0]), np.array([0.0, 2.0, 5.0, 7.0])
    ts = np.linspace(0, 7, 15)                     # includes the boundaries 2 and 5
    q0 = P(np.zeros(cc.n_free), (cc.n_free,))
    sched = ekv.simulate(cc, q0, ekv.InputSchedule(times, {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels, (3,))}),
                         source_items(ts, nodes, [vdd_s, vin_s]), ekv.SolverSpec())
    assert sched.ok
    seg = np.clip(np.searchsorted(times, ts, side="right") - 1, 0, 2)
    singles, q = [], q0
    for k in range(3):
        rows = np.flatnonzero(seg == k)
        r = ekv.simulate(cc, q, ekv.InputSchedule([times[k], times[k + 1]],
                                                  {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(levels[k])}),
                         source_items(ts[rows], nodes, [vdd_s, vin_s]), ekv.SolverSpec())
        assert r.ok
        singles.append((rows, r))
        q = r.final_charges
    assert np.array_equal(sched.final_charges, q)
    return sched, singles, levels


def test_H5_segment_totals_equal_single_segment_runs_bit_for_bit():
    """No capacitor touches the input, the only source that steps (the others hold their voltage, and a
    load capacitor to V_dd is fine): every switch moves no charge, and the schedule records exactly what
    the segments run one by one record, bit for bit."""
    sched, singles, _ = h5_runs(couple=False)
    for k, (rows, r) in enumerate(singles):
        assert np.all(delivered_charge(sched)[rows[0]] == 0) and np.all(delivered_energy(sched)[rows[0]] == 0)
        assert np.array_equal(delivered_charge(sched)[rows], delivered_charge(r))
        assert np.array_equal(delivered_energy(sched)[rows], delivered_energy(r))
        assert np.array_equal(segment_charge(sched)[k], segment_charge(r)[0])
        assert np.array_equal(segment_energy(sched)[k], segment_energy(r)[0])


def test_H5_switch_charge_is_an_offset_on_the_single_segment_runs():
    """With the input coupled, each segment records the charge of the switch that opens it (read at the
    boundary save time) plus exactly what the segment run on its own records, bit for bit; the energy is
    the segment's voltage times that charge."""
    sched, singles, levels = h5_runs(couple=True)
    for k, (rows, r) in enumerate(singles):
        kick = delivered_charge(sched)[rows[0]]                     # the boundary save time: the switch alone
        assert (k == 0) == np.all(kick == 0)
        assert np.array_equal(delivered_charge(sched)[rows], kick + delivered_charge(r))
        assert np.array_equal(segment_charge(sched)[k], kick + segment_charge(r)[0])
        v = np.array([3.0, levels[k]])                              # V_dd and the input, one node each
        assert np.array_equal(delivered_energy(sched)[rows], v * delivered_charge(sched)[rows])
        assert np.array_equal(segment_energy(sched)[k], v * segment_charge(sched)[k])


def test_H5_one_source_with_two_nodes_equals_two_sources():
    def build(split):
        a, b, g, f, gate = (ekv.Node(x) for x in "abgfx")
        srcs = [ekv.VoltageSource([a]), ekv.VoltageSource([b])] if split else [ekv.VoltageSource([a, b])]
        g_s, gate_s = ekv.VoltageSource([g]), ekv.VoltageSource([gate])
        comps = [ekv.NMOS(a, f, gate, g), ekv.PMOS(b, f, gate, b), ekv.Capacitor([f, a], P(0.7)),
                 ekv.Capacitor([f, b], P(0.4)), ekv.Capacitor([f, g], P(1.0))]
        cc = ekv.CompiledCircuit([comps, srcs, g_s, gate_s])
        smap = {s: P(2.5) for s in srcs}
        smap.update({g_s: P(0.0), gate_s: P(1.0)})
        ts = np.linspace(0, 4, 9)
        return ekv.simulate(cc, P(np.zeros(1), (1,)), ekv.InputSchedule([0.0, 4.0], smap),
                            source_items(ts, [f], srcs), ekv.SolverSpec())
    one, two = build(False), build(True)
    assert one.ok and two.ok and np.array_equal(volts_of(one), volts_of(two))
    assert np.allclose(delivered_charge(one)[:, 0], delivered_charge(two).sum(1), rtol=1e-14, atol=1e-14)
    assert np.allclose(delivered_energy(one)[:, 0], delivered_energy(two).sum(1), rtol=1e-14, atol=1e-14)
    assert np.allclose(segment_energy(one)[0, 0], segment_energy(two)[0].sum(), rtol=1e-14)
    assert abs(delivered_charge(one)[-1, 0]) > 1e-3


def test_H5_batched_equals_individual_and_threads(rng):
    power, ground, inp, out = (ekv.Node(x) for x in ("p", "g", "in", "out"))
    scales = rng.uniform(0.3, 2.0, size=5)
    caps = rng.uniform(0.5, 2.0, size=(3, 1))
    circ = [ekv.PMOS(power, out, inp, power, scale=P(scales)), ekv.NMOS(ground, out, inp, ground),
            ekv.Capacitor([out, ground], P(caps)), ekv.Capacitor([out, power], P(0.3))]
    vdd, vss, vin = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([circ, vdd, vss, vin])
    srcs = {vdd: P(3.0), vss: P(0.0), vin: P(0.0)}
    q0 = P(rng.uniform(0, 3, size=(5, 1)), (1,))
    ts = np.linspace(0, 2, 6)
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 2.0], srcs), source_items(ts, [out], [vdd, vss]),
                       ekv.SolverSpec(), n_threads=1)
    res8 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 2.0], srcs), source_items(ts, [out], [vdd, vss]),
                        ekv.SolverSpec(), n_threads=8)
    assert res.ok and delivered_energy(res).shape == (3, 5, 6, 2) and segment_energy(res).shape == (3, 5, 1, 2)
    for g, g8 in zip(res.saved, res8.saved):
        assert type(g) is type(g8) and np.array_equal(res[g], res8[g8])
    for i in range(3):
        for j in range(5):
            single = ekv.CompiledCircuit([ekv.PMOS(power, out, inp, power, scale=P(scales[j])),
                                          ekv.NMOS(ground, out, inp, ground), ekv.Capacitor([out, ground], P(caps[i, 0])),
                                          ekv.Capacitor([out, power], P(0.3)), vdd, vss, vin])
            r1 = ekv.simulate(single, P(q0[j], (1,)), ekv.InputSchedule([0.0, 2.0], srcs),
                              source_items(ts, [out], [vdd, vss]), ekv.SolverSpec())
            assert np.array_equal(charges_of(r1), charges_of(res)[i, j])
            assert np.array_equal(delivered_energy(r1), delivered_energy(res)[i, j])
            assert np.array_equal(segment_charge(r1), segment_charge(res)[i, j])
    assert np.max(np.abs(delivered_charge(res).sum(-1))) < 1e-7      # vin carries no current: vdd + vss = 0


def test_H5_solvers_and_precisions_agree():
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(3)
    srcs = {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(3.0)}
    q0 = ekv.voltages_to_charges(cc, srcs, {n: P(3.0 if i % 2 == 0 else 0.0) for i, n in enumerate(nodes)})
    ts = np.linspace(0, 8, 17)
    ro = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 8.0], srcs), source_items(ts, nodes, [vdd_s]),
                      ekv.SolverSpec(solver="rodas4"))
    ex = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 8.0], srcs), source_items(ts, nodes, [vdd_s]),
                      ekv.SolverSpec(solver="dopri5", rtol=1e-10, atol=1e-13))
    f32 = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 8.0], srcs), source_items(ts, nodes, [vdd_s]),
                       ekv.SolverSpec(dtype=np.float32, rtol=1e-5, atol=1e-7))
    assert ro.ok and ex.ok and f32.ok and delivered_energy(f32).dtype == np.float32
    assert np.max(np.abs(delivered_energy(ro) - delivered_energy(ex))) < 1e-5 * np.max(np.abs(delivered_energy(ex)))
    assert np.max(np.abs(delivered_energy(f32) - delivered_energy(ex))) < 1e-3 * np.max(np.abs(delivered_energy(ex)))
    assert delivered_energy(ex)[-1, 0] > 1.0


def test_H5_inert_transistor_leaves_default_run_unchanged():
    def run(with_leak):
        power, ground, inp, out, gate = (ekv.Node(x) for x in ("p", "g", "in", "out", "gate"))
        comps = [ekv.PMOS(power, out, inp, power, scale=P(0.7)), ekv.NMOS(ground, out, inp, ground),
                 ekv.Capacitor([out, ground], P(1.0))]
        if with_leak:
            comps.append(ekv.NMOS(ground, power, gate, ground))
        srcs = {ekv.VoltageSource([power]): P(3.0), ekv.VoltageSource([ground]): P(0.0), ekv.VoltageSource([inp]): P(3.0),
                ekv.VoltageSource([gate]): P(2.0)}
        cc = ekv.CompiledCircuit([comps, list(srcs)])
        return ekv.simulate(cc, P(np.array([3.0]), (1,)), ekv.InputSchedule([0.0, 3.0], srcs),
                            saves(np.linspace(0, 3, 7), [out]), ekv.SolverSpec())
    a, b = run(False), run(True)
    assert a.ok and b.ok and np.array_equal(charges_of(a), charges_of(b)) and np.array_equal(a.steps, b.steps)


def test_H5_files_and_errors(tmp_path):
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(2)
    inputs = ekv.InputSchedule([0.0, 3.0, 6.0], {vdd_s: P(3.0), vss_s: P(0.0),
                                                 vin_s: P(np.array([[0.0, 3.0], [3.0, 0.0], [0.0, 0.0]]), (2,))})
    items = source_items([1.0, 3.0, 6.0], [nodes[1]], [vdd_s, vin_s])
    q0, solver = P(np.zeros(cc.n_free), (cc.n_free,)), ekv.SolverSpec()
    cc2, q02, inputs2, items2, solver2 = through_files(tmp_path, cc, q0, inputs, items, solver)
    spec_items = json.load(open(tmp_path / "save_items.json"))["save_items"]
    assert spec_items[-1] == {"kind": "segment_energy", "sources": [cc.source_mapping[vdd_s], cc.source_mapping[vin_s]]}
    direct = ekv.simulate(cc, q0, inputs, items, solver)
    loaded = ekv.simulate(cc2, q02, inputs2, items2, solver2)
    assert direct.ok and list(loaded.saved) == items2
    for g, g2 in zip(items, items2):
        assert np.array_equal(direct[g], loaded[g2]), g
    ekv.write_result(tmp_path / "res.npz", loaded)
    back = ekv.read_result(tmp_path / "res.npz", items2)
    for g in items2:
        assert np.array_equal(back[g], loaded[g]), g
    # errors
    smap = {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(0.0)}
    with pytest.raises(ValueError, match="not a voltage source"):
        ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], smap),
                     [ekv.EnergySaveGroup([], [ekv.VoltageSource([ekv.Node()])])], ekv.SolverSpec())
    with pytest.raises(ValueError, match="not a voltage source"):
        ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0], smap),
                     [ekv.SegmentEnergySaveGroup([ekv.VoltageSource([ekv.Node()])])], ekv.SolverSpec())
    with pytest.raises(ValueError, match="twice"):
        ekv.EnergySaveGroup([], [vdd_s, vdd_s])
    with pytest.raises(ValueError, match="twice"):
        ekv.SegmentSourceChargeSaveGroup([vin_s, vin_s])
    with pytest.raises(TypeError, match="sequence of VoltageSources"):
        ekv.EnergySaveGroup([1.0], vdd_s)
    with pytest.raises(TypeError, match="contain VoltageSources"):
        ekv.SegmentEnergySaveGroup([nodes[0]])
    json.dump({"format": "project_ekv/save_items/1", "save_items": [{"kind": "segment_energy", "sources": [7]}]},
              open(tmp_path / "bad.json", "w"))
    with pytest.raises(ValueError, match="out of range"):
        ekv.read_save_items(tmp_path / "bad.json", cc)


def test_H5_integral_items_share_one_step_sequence():
    """Every integral group of a run integrates the same recorded nodes: the
    union of their sources. Splitting the sources over several groups, or
    adding snapshot groups, changes nothing; recording a further source changes
    the step sequence (more states under error control) but not the physics."""
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(3)
    srcs = {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.array([0.0, 3.0]), (2,))}
    q0 = P(np.zeros(cc.n_free), (cc.n_free,))
    times, ts = [0.0, 4.0, 8.0], np.linspace(0, 8, 33)
    e_both = ekv.EnergySaveGroup(ts, [vdd_s, vss_s])
    one = ekv.simulate(cc, q0, ekv.InputSchedule(times, srcs), [e_both], ekv.SolverSpec())
    v, e_vdd, t_vss = ekv.VoltageSaveGroup(ts[::4], nodes), ekv.EnergySaveGroup(ts, [vdd_s]), ekv.SegmentEnergySaveGroup([vss_s])
    split = ekv.simulate(cc, q0, ekv.InputSchedule(times, srcs), [v, e_vdd, t_vss], ekv.SolverSpec())
    assert one.ok and split.ok and np.array_equal(one.steps, split.steps)
    assert np.array_equal(one[e_both][:, :1], split[e_vdd])
    plain = ekv.simulate(cc, q0, ekv.InputSchedule(times, srcs), [v], ekv.SolverSpec())
    extra = ekv.simulate(cc, q0, ekv.InputSchedule(times, srcs), [v, ekv.ChargeSaveGroup([3.0], nodes[:1])],
                         ekv.SolverSpec())
    assert np.array_equal(plain[v], extra[v])
    assert not np.array_equal(plain[v], split[v])            # integral states take part in error control
    assert np.max(np.abs(plain[v] - split[v])) < 1e-4


def test_H5_failed_simulation_leaves_source_outputs_untouched():
    cc, (vdd_s, vss_s, vin_s), nodes = chain_with_leak(2)
    q0 = np.zeros((3, cc.n_free))
    q0[1] = np.nan
    r = ekv.simulate(cc, P(q0, (cc.n_free,)),
                     ekv.InputSchedule([0.0, 1.0, 2.0], {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.array([0.0, 3.0]), (2,))}),
                     source_items([0.5, 1.5], nodes, [vdd_s]), ekv.SolverSpec())
    assert r.status.tolist() == [0, int(_core.Status.non_finite), 0]
    assert np.all(delivered_energy(r)[1] == 0) and np.all(segment_energy(r)[1] == 0)
    assert np.all(segment_energy(r)[[0, 2]] != 0)


# ----------------------------------------------------------------------------- H6
def coupled_node(C1=1.3, Cc=0.4, C3=0.25):
    """A free node f with C1 to ground and Cc to an input x, and C3 between x and the supply p (a capacitor
    between two regulated nodes). No transistors: f only moves when x steps."""
    f, g, x, p = ekv.Node("f"), ekv.Node("g"), ekv.Node("x"), ekv.Node("p")
    sg, sx, sp = ekv.VoltageSource([g]), ekv.VoltageSource([x]), ekv.VoltageSource([p])
    cc = ekv.CompiledCircuit([ekv.Capacitor([f, g], P(C1)), ekv.Capacitor([f, x], P(Cc)), ekv.Capacitor([x, p], P(C3)),
                              sg, sx, sp])
    return cc, f, (sx, sg, sp), (C1, Cc, C3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_H6_switch_closed_form(solver):
    """x steps 0 -> U, then U -> 2U through a zero-length segment. Each switch delivers, per source,
    dQ_x = (S + C3) dU with S = C1 Cc / (C1 + Cc) the series capacitance, dQ_g = -S dU, dQ_p = -C3 dU, at
    the voltage after the switch; the loss is (S + C3) dU^2 / 2."""
    cc, f, (sx, sg, sp), (C1, Cc, C3) = coupled_node()
    U, Vdd = 3.0, 2.5
    inputs = ekv.InputSchedule([0.0, 1.0, 1.0, 2.0], {sg: P(0.0), sp: P(Vdd), sx: P(np.array([0.0, U, 2 * U]), (3,))})
    q0 = ekv.voltages_to_charges(cc, inputs.segment(0), {f: P(0.7)})
    srcs = [sx, sg, sp]
    qs, es = ekv.SourceChargeSaveGroup([0.5, 1.0, 1.5], srcs), ekv.EnergySaveGroup([0.5, 1.0, 1.5], srcs)
    qt, et = ekv.SegmentSourceChargeSaveGroup(srcs), ekv.SegmentEnergySaveGroup(srcs)
    r = ekv.simulate(cc, q0, inputs, [qs, es, qt, et], ekv.SolverSpec(solver=solver))
    S = C1 * Cc / (C1 + Cc)
    dq = np.array([S + C3, -S, -C3]) * U                             # per switch, columns x, g, p
    assert r.ok
    # segment 0: nothing; segment 1 (zero length): the first switch; segment 2: the second switch, and no flow
    assert np.all(r[qt][0] == 0) and np.allclose(r[qt][1], dq, rtol=1e-14) and np.allclose(r[qt][2], dq, rtol=1e-14)
    assert np.allclose(r[et][1], np.array([U, 0.0, Vdd]) * dq, rtol=1e-14)
    assert np.allclose(r[et][2], np.array([2 * U, 0.0, Vdd]) * dq, rtol=1e-14)
    # the series: zero before the switches; on the boundary save time 1.0 (segment 2) and after it, the second switch
    assert np.all(r[qs][0] == 0) and np.allclose(r[qs][1:], dq, rtol=1e-14)
    assert np.all(r[es][:, 1] == 0)                                   # ground delivers no energy
    assert np.max(np.abs(r[qs].sum(1))) < 1e-15 and np.max(np.abs(r[qt].sum(1))) < 1e-15
    # energy of each switch = stored-energy change + (S + C3) dU^2 / 2
    cap = (cc.capacitor_nodes, cc.capacitance)
    v_f = [0.7, 0.7 + Cc / (C1 + Cc) * U, 0.7 + 2 * Cc / (C1 + Cc) * U]
    v_reg = [cc.regulated_voltages({sg: P(0.0), sx: P(k * U), sp: P(Vdd)}) for k in range(3)]
    stored = [reference.stored_energy(*cap, np.concatenate([[v_f[k]], v_reg[k]])) for k in range(3)]
    for k in (1, 2):
        assert abs(r[et][k].sum() - (stored[k] - stored[k - 1] + 0.5 * (S + C3) * U ** 2)) < 1e-12


def test_H6_switch_batched_and_threads():
    """Switches of different sizes per simulation equal the same simulations run alone, bit for bit."""
    cc, f, (sx, sg, sp), _ = coupled_node()
    steps = np.array([[0.0, 1.0], [0.0, -2.0], [1.5, 1.5], [3.0, 0.5]])          # batch (4,), 2 segments
    items = [ekv.SegmentEnergySaveGroup([sx, sg, sp]), ekv.SourceChargeSaveGroup([0.5, 1.5], [sx, sg, sp])]
    q0 = P(np.zeros(1), (1,))
    batch = {n: ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0, 2.0], {sg: P(0.0), sp: P(2.0), sx: P(steps, (2,))}),
                             items, ekv.SolverSpec(), n_threads=n) for n in (1, 4)}
    assert all(r.ok for r in batch.values())
    for g in items:
        assert np.array_equal(batch[1][g], batch[4][g])
    for i in range(4):
        alone = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 1.0, 2.0], {sg: P(0.0), sp: P(2.0), sx: P(steps[i], (2,))}),
                             items, ekv.SolverSpec())
        for g in items:
            assert np.array_equal(alone[g], batch[1][g][i])
    assert np.all(batch[1][items[0]][2, 1] == 0)                     # an input that does not change moves nothing


@pytest.mark.parametrize("dtype,dense_threshold,tol", [(np.float64, 128, 1e-12), (np.float64, 0, 1e-12),
                                                       (np.float32, 128, 2e-5)])
def test_H6_step_charges_match_the_schur_complement(rng, dtype, dense_threshold, tol):
    """The core's switch charge, a loop over the capacitors after one free solve, equals S dv with S the
    Schur complement of the full capacitance matrix, on random circuits (capacitors between two regulated
    nodes included), for dense, sparse and diagonal C_ff; and charges sum to zero over the regulated nodes."""
    seen_reg_reg = False
    for _ in range(30):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 7)), n_reg=int(rng.integers(1, 5)),
                                                n_transistors=int(rng.integers(0, 6)), n_extra_caps=int(rng.integers(0, 7)))
        seen_reg_reg |= bool(np.any(np.all(cc.capacitor_nodes >= cc.n_free, axis=1)))
        core = make_core(cc, dtype)
        assert core.set_capacitance(np.ascontiguousarray(cc.capacitance, dtype=dtype), dense_threshold) == ""
        dv = rng.normal(size=cc.n_regulated)
        got = core.step_charges(np.ascontiguousarray(dv, dtype=dtype))
        want, S = switch_reference(cc, dv)
        scale = np.max(np.abs(cc.capacitance)) * np.max(np.abs(dv))   # the size of the terms (the sum may be 0)
        assert np.max(np.abs(got - want)) / scale < tol
        assert abs(got.sum()) / scale < tol                          # charge conservation
        assert np.all(core.step_charges(np.zeros(cc.n_regulated, dtype=dtype)) == 0)
    assert seen_reg_reg


def test_H6_simultaneous_switches_on_random_circuits(rng):
    """Every source steps at once at the boundary of a two-segment run on random circuits: the boundary save
    time reads S dv per source and V_new S dv in energy, charges sum to zero, and the energies sum to the
    stored-energy change across the switch plus the loss dv^T S dv / 2 >= 0."""
    for _ in range(15):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 6)), n_reg=int(rng.integers(1, 4)),
                                                n_transistors=int(rng.integers(0, 6)), n_extra_caps=int(rng.integers(0, 6)))
        levels = rng.uniform(-1, 3, size=(len(sources), 2))
        inputs = ekv.InputSchedule([0.0, 0.7, 1.4], {s: P(levels[i], (2,)) for i, s in enumerate(sources)})
        q0 = ekv.voltages_to_charges(cc, inputs.segment(0), {n: P(rng.uniform(0, 3)) for n in free})
        qs, es = ekv.SourceChargeSaveGroup([0.7], sources), ekv.EnergySaveGroup([0.7], sources)
        q_at = ekv.ChargeSaveGroup([0.7], free)
        r = ekv.simulate(cc, q0, inputs, [qs, es, q_at], ekv.SolverSpec(rtol=1e-8, atol=1e-11))
        assert r.ok
        v_old = cc.regulated_voltages(inputs.segment(0))
        v_new = cc.regulated_voltages(inputs.segment(1))
        dq, S = switch_reference(cc, v_new - v_old)                  # per regulated node; one node per source here
        order = [cc.source_mapping[s] for s in sources]
        node_of = {int(cc.regulated_source[j]): j for j in range(cc.n_regulated)}
        want_q = np.array([dq[node_of[i]] for i in order])
        want_e = np.array([v_new[node_of[i]] * dq[node_of[i]] for i in order])
        scale = np.max(np.abs(want_e)) + 1.0
        assert np.max(np.abs(r[qs][0] - want_q)) < 1e-12 * scale and np.max(np.abs(r[es][0] - want_e)) < 1e-12 * scale
        assert abs(r[qs][0].sum()) < 1e-12 * scale
        cap = (cc.capacitor_nodes, cc.capacitance)
        q_b = r[q_at][0]                                             # the charges at the boundary (continuous)
        stored = [reference.stored_energy(*cap, np.concatenate(
            [reference.charges_to_voltages(*cap, cc.n_free, cc.n_regulated, q_b, v), v])) for v in (v_old, v_new)]
        dv = v_new - v_old
        loss = 0.5 * dv @ S @ dv
        assert loss >= -1e-12 and abs(r[es][0].sum() - (stored[1] - stored[0] + loss)) < 1e-9 * scale
