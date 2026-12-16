"""B4, B5, B6, B7 (single-segment): the compiled right-hand side against the
NumPy reference, conservation, invariances, and batch consistency."""

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv.simulate import make_core
from project_ekv import Parameter as P
import reference
from conftest import random_circuit, saves, volts_of, charges_of


def ready_core(cc, sources, dtype=np.float64, cap=None, scale=None, n=None):
    core = make_core(cc, dtype)
    err = core.set_capacitance(np.ascontiguousarray(cc.capacitance if cap is None else cap, dtype=dtype))
    assert err == ""
    core.set_parameters(np.ascontiguousarray(cc.scale if scale is None else scale, dtype=dtype),
                        np.ascontiguousarray(cc.n if n is None else n, dtype=dtype))
    core.set_regulated(np.ascontiguousarray(cc.regulated_voltages(sources), dtype=dtype))
    return core


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-13), (np.float32, 2e-5)])
def test_B4_rhs_matches_reference_on_random_circuits(rng, dtype, tol):
    for _ in range(30):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 7)), n_reg=int(rng.integers(1, 4)),
                                                n_transistors=int(rng.integers(0, 10)), n_extra_caps=int(rng.integers(0, 6)))
        smap = {s: P(rng.uniform(-1, 4)) for s in sources}
        v_reg = cc.regulated_voltages(smap)
        q = rng.uniform(-3, 8, size=cc.n_free)
        core = ready_core(cc, smap, dtype)
        got = core.rhs(np.ascontiguousarray(q, dtype=dtype))
        want = reference.rhs(cc.transistor_terminals, cc.transistor_polarity, cc.scale, cc.n,
                             cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)
        assert got.dtype == dtype
        scale = np.max(np.abs(want)) + 1e-30
        assert np.max(np.abs(got - want)) / scale < tol
        v = core.voltages(np.ascontiguousarray(q, dtype=dtype))
        v_want = reference.charges_to_voltages(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)
        assert np.max(np.abs(v - v_want)) / (np.max(np.abs(v_want)) + 1e-30) < tol
        back = core.charges(np.ascontiguousarray(v_want, dtype=dtype))
        assert np.max(np.abs(back - q)) / (np.max(np.abs(q)) + 1e-30) < tol


def test_B5_current_conservation(rng):
    for _ in range(20):
        cc, free, reg, sources = random_circuit(rng, n_free=4, n_reg=3, n_transistors=12)
        smap = {s: P(rng.uniform(-1, 4)) for s in sources}
        core = ready_core(cc, smap)
        v_free = rng.uniform(-1, 4, size=cc.n_free)
        currents = core.node_currents(v_free)
        assert currents.shape == (cc.n_nodes,)
        assert abs(currents.sum()) < 1e-12 * np.max(np.abs(currents))
        # free part equals the rhs at the corresponding charge
        q = core.charges(v_free)
        assert np.allclose(core.rhs(q), currents[:cc.n_free], rtol=1e-12, atol=1e-14)


def test_capacitance_modes_agree(rng):
    """Dense and sparse Cholesky give the same voltages; the diagonal fast path
    is used only without free-free coupling."""
    cc, free, reg, sources = random_circuit(rng, n_free=6, n_reg=2, n_transistors=3, n_extra_caps=5)
    smap = {s: P(1.0) for s in sources}
    dense = make_core(cc)
    sparse = make_core(cc)
    assert dense.set_capacitance(cc.capacitance, 128) == "" and sparse.set_capacitance(cc.capacitance, 0) == ""
    assert dense.capacitance_mode() == "dense" and sparse.capacitance_mode() == "sparse"
    for core in (dense, sparse):
        core.set_parameters(cc.scale, cc.n)
        core.set_regulated(cc.regulated_voltages(smap))
    q = rng.uniform(-2, 2, size=cc.n_free)
    assert np.allclose(dense.voltages(q), sparse.voltages(q), rtol=1e-13, atol=1e-13)
    assert np.allclose(dense.rhs(q), sparse.rhs(q), rtol=1e-12, atol=1e-13)
    g = ekv.Node()
    f = [ekv.Node() for _ in range(3)]
    plain = ekv.CompiledCircuit([ekv.VoltageSource([g]), [ekv.Capacitor([x, g], P(2.0)) for x in f]])
    core = make_core(plain)
    assert core.set_capacitance(plain.capacitance) == "" and core.capacitance_mode() == "diagonal"


def test_core_rejects_bad_capacitance_and_unset_state():
    g, f = ekv.Node(), ekv.Node()
    cc = ekv.CompiledCircuit([ekv.VoltageSource([g]), ekv.Capacitor([f, g], P(1.0))])
    core = make_core(cc)
    assert "positive" in core.set_capacitance(np.array([-1.0]))
    assert "positive" in core.set_capacitance(np.array([np.nan]))
    with pytest.raises(RuntimeError):
        core.rhs(np.zeros(1))
    assert core.set_capacitance(np.array([1.0])) == ""
    with pytest.raises(RuntimeError):
        core.rhs(np.zeros(1))
    core.set_regulated(np.zeros(1))
    assert core.rhs(np.zeros(1)).shape == (1,)
    with pytest.raises(ValueError):
        core.set_parameters(np.ones(2), np.ones(2))


def buffer_chain(n_stages, cap_to, scale_p=0.7, scale_n=1.0, order=None, split_caps=False):
    """Inverter chain; `cap_to` picks which regulated node the load capacitors go to."""
    power, ground, inp = ekv.Node("p"), ekv.Node("g"), ekv.Node("in")
    nodes = [ekv.Node(f"s{i}") for i in range(n_stages)]
    comps = []
    prev = inp
    for out in nodes:
        comps.append(ekv.PMOS(power, out, prev, power, scale=P(scale_p)))
        comps.append(ekv.NMOS(ground, out, prev, ground, scale=P(scale_n)))
        ref = {"ground": ground, "power": power}[cap_to]
        if split_caps:
            comps += [ekv.Capacitor([out, ref], P(0.25)), ekv.Capacitor([ref, out], P(0.75))]
        else:
            comps.append(ekv.Capacitor([out, ref], P(1.0)))
        prev = out
    if order is not None:
        comps = [comps[i] for i in order]
    srcs = {ekv.VoltageSource([power]): P(3.0), ekv.VoltageSource([ground]): P(0.0), ekv.VoltageSource([inp]): P(3.0)}
    return ekv.CompiledCircuit([comps, list(srcs)]), srcs, nodes


def run_chain(cc, srcs, nodes, v0):
    q0 = ekv.voltages_to_charges(cc, srcs, {n: P(v) for n, v in zip(nodes, v0)})
    ts = np.linspace(0, 8.0, 17)
    r = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 8.0], srcs), saves(ts, nodes), ekv.SolverSpec(rtol=1e-10, atol=1e-12))
    assert r.ok
    return volts_of(r)


def test_B6_invariances(rng):
    n = 4
    v0 = [3.0, 0.0, 3.0, 0.0]
    base = run_chain(*buffer_chain(n, "ground"), v0)
    # (a) component order
    perm = rng.permutation(3 * n).tolist()
    assert np.array_equal(run_chain(*buffer_chain(n, "ground", order=perm), v0), base)
    # (b) load capacitors to the other regulated node: same C_ff, different offset
    assert np.allclose(run_chain(*buffer_chain(n, "power"), v0), base, rtol=1e-10, atol=1e-10)
    # (c) each capacitor split into two in parallel
    assert np.allclose(run_chain(*buffer_chain(n, "ground", split_caps=True), v0), base, rtol=1e-10, atol=1e-10)
    # sanity: the chain actually switches
    assert base[-1, 0] < 0.5 and base[-1, 1] > 2.5


def test_B7_batched_equals_individual(rng):
    """Batched scales (5,), capacitances (3,1), sources (3,1) and initial charges (5,F)."""
    power, ground, inp, out = (ekv.Node(x) for x in ("p", "g", "in", "out"))
    scales = rng.uniform(0.3, 2.0, size=5)
    caps = rng.uniform(0.5, 2.0, size=(3, 1))
    vins = rng.uniform(0.0, 3.0, size=(3, 1))
    circ = [ekv.PMOS(power, out, inp, power, scale=P(scales)), ekv.NMOS(ground, out, inp, ground),
            ekv.Capacitor([out, ground], P(caps))]
    vdd, vss, vin = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([circ, vdd, vss, vin])
    srcs = {vdd: P(3.0), vss: P(0.0), vin: P(vins)}
    q0 = P(rng.uniform(0, 3, size=(5, 1)), (1,))
    ts = np.linspace(0, 2, 6)
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 2.0], srcs), saves(ts, [out]), ekv.SolverSpec())
    assert res.batch_shape == (3, 5) and charges_of(res).shape == (3, 5, 6, 1) and res.final_charges.shape == (3, 5, 1)
    assert res.ok
    for i in range(3):
        for j in range(5):
            single = ekv.CompiledCircuit([ekv.PMOS(power, out, inp, power, scale=P(scales[j])),
                                          ekv.NMOS(ground, out, inp, ground),
                                          ekv.Capacitor([out, ground], P(caps[i, 0])), vdd, vss, vin])
            r1 = ekv.simulate(single, P(q0[j], (1,)),
                              ekv.InputSchedule([0.0, 2.0], {vdd: P(3.0), vss: P(0.0), vin: P(vins[i, 0])}),
                              saves(ts, [out]), ekv.SolverSpec())
            assert np.array_equal(charges_of(r1), charges_of(res)[i, j])
            assert np.array_equal(volts_of(r1), volts_of(res)[i, j])
            assert np.array_equal(r1.final_charges, res.final_charges[i, j])
            assert r1.steps == res.steps[i, j]


def test_simulate_validation():
    g, f = ekv.Node(), ekv.Node()
    src = ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([src, ekv.Capacitor([f, g], P(1.0))])
    q0, inputs, solver = P(np.zeros(1), (1,)), ekv.InputSchedule([0.0, 1.0], {src: P(0.0)}), ekv.SolverSpec()
    run = lambda items, q0=q0, inputs=inputs, solver=solver: ekv.simulate(cc, q0, inputs, items, solver)
    with pytest.raises(ValueError, match="sorted"):
        run(saves([1.0, 0.5], [f]))
    with pytest.raises(ValueError, match="regulated"):
        run(saves([], [g]))
    with pytest.raises(TypeError, match=r"save_items\[0\] must be a SaveGroup"):
        run([([], [f])])
    with pytest.raises(TypeError, match="list of SaveGroups"):
        run({"v": ekv.VoltageSaveGroup([], [f])})
    with pytest.raises(TypeError, match="list of SaveGroups"):
        run(ekv.VoltageSaveGroup([], [f]))
    v = ekv.VoltageSaveGroup([], [f])
    with pytest.raises(ValueError, match="listed twice"):
        run([v, v])
    with pytest.raises(ValueError, match="within"):
        run(saves([0.5, 1.5], [f]))
    with pytest.raises(ValueError, match="base_shape"):
        run([], q0=P(np.zeros(2), (2,)))
    with pytest.raises(TypeError, match="must be a Parameter"):
        run([], q0=np.zeros(1))
    with pytest.raises(ValueError, match="broadcast"):
        run([], q0=P(np.zeros((3, 1)), (1,)), inputs=ekv.InputSchedule([0.0, 1.0], {src: P(np.zeros(2))}))
    with pytest.raises(TypeError, match="must be an InputSchedule"):
        run([], inputs={src: P(0.0)})
    with pytest.raises(TypeError, match="must be a SolverSpec"):
        run([], solver={"rtol": 1e-6})
    with pytest.raises(ValueError, match="no voltage for"):
        run([], inputs=ekv.InputSchedule([0.0, 1.0], {}))
    with pytest.raises(ValueError, match="not a voltage source of this circuit"):
        run([], inputs=ekv.InputSchedule([0.0, 1.0], {src: P(0.0), ekv.VoltageSource([ekv.Node()]): P(0.0)}))
    q = ekv.ChargeSaveGroup([], [f])
    r = run([q])
    assert list(r.saved) == [q] and r[q].shape == (0, 1) and r.ok
    with pytest.raises(KeyError, match="matched by identity"):
        r[ekv.ChargeSaveGroup([], [f])]                       # an equal-looking group is another recording
    r = run([])
    assert r.saved == {} and r.ok and r.final_charges.shape == (1,)


@pytest.mark.parametrize("dense_threshold", [128, 0])
def test_jacobian_via_solve_w_matches_finite_differences(rng, dense_threshold):
    """W = inv_hg I - J with J = d(rhs)/dq; check W u == r for u = solve_w(r),
    with J from central finite differences of the compiled rhs."""
    for _ in range(8):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(2, 7)), n_reg=2,
                                                n_transistors=int(rng.integers(1, 10)), n_extra_caps=int(rng.integers(0, 5)))
        smap = {s: P(rng.uniform(-1, 3)) for s in sources}
        core = make_core(cc)
        assert core.set_capacitance(cc.capacitance, dense_threshold) == ""
        core.set_parameters(cc.scale, cc.n)
        core.set_regulated(cc.regulated_voltages(smap))
        q = rng.uniform(-2, 4, size=cc.n_free)
        F = cc.n_free
        J = np.zeros((F, F))
        h = 1e-6
        for j in range(F):
            e = np.zeros(F)
            e[j] = h
            J[:, j] = (core.rhs(q + e) - core.rhs(q - e)) / (2 * h)
        inv_hg = 3.7
        r = rng.normal(size=F)
        u = core.solve_w(inv_hg, q, r)
        W = inv_hg * np.eye(F) - J
        assert np.allclose(W @ u, r, rtol=1e-6, atol=1e-6 * np.max(np.abs(r)))


# ---------------------------------------------------------------- unit-slope kernel and the W solver
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-13), (np.float32, 2e-5)])
def test_unit_slope_kernel_matches_reference(rng, dtype, tol):
    """With every n == 1 the core switches to per-node exponentials; the currents are the same function.
    One transistor with n != 1 keeps the general kernel."""
    for _ in range(30):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 7)), n_reg=int(rng.integers(1, 4)),
                                                n_transistors=int(rng.integers(1, 12)), n_extra_caps=int(rng.integers(0, 6)))
        smap = {s: P(rng.uniform(-1, 4)) for s in sources}
        v_reg = cc.regulated_voltages(smap)
        q = rng.uniform(-3, 8, size=cc.n_free)
        n_unit = np.ones(cc.n_transistors)
        core = ready_core(cc, smap, dtype, n=n_unit)
        assert core.unit_slope_kernel()
        got = core.rhs(np.ascontiguousarray(q, dtype=dtype))
        want = reference.rhs(cc.transistor_terminals, cc.transistor_polarity, cc.scale, n_unit,
                             cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)
        assert np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-30) < tol
        v_all = np.concatenate([core.voltages(np.ascontiguousarray(q, dtype=dtype)).astype(float), v_reg])
        cur = core.transistor_currents(np.ascontiguousarray(v_all, dtype=dtype))
        cur_want = reference.transistor_currents(cc.transistor_terminals, cc.transistor_polarity, cc.scale, n_unit, v_all)
        assert np.max(np.abs(cur - cur_want)) / (np.max(np.abs(cur_want)) + 1e-30) < tol
        # one slope off unity: the general kernel, same answer as the reference
        n_mixed = n_unit.copy(); n_mixed[rng.integers(cc.n_transistors)] = 1.3
        core = ready_core(cc, smap, dtype, n=n_mixed)
        assert not core.unit_slope_kernel()
        got = core.rhs(np.ascontiguousarray(q, dtype=dtype))
        want = reference.rhs(cc.transistor_terminals, cc.transistor_polarity, cc.scale, n_mixed,
                             cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, q, v_reg)
        assert np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-30) < tol


def test_evaluation_cache_follows_parameters_and_regulated_voltages(rng):
    """The transistor evaluation kept from the last right-hand side is dropped when anything it
    depends on changes, so a second rhs at the same charges sees the new parameters."""
    cc, free, reg, sources = random_circuit(rng, n_free=5, n_reg=2, n_transistors=8)
    smap = {s: P(rng.uniform(-1, 4)) for s in sources}
    core = ready_core(cc, smap)
    q = rng.uniform(-2, 4, size=cc.n_free)
    first = core.rhs(q)
    smap2 = {s: P(rng.uniform(-1, 4)) for s in sources}
    core.set_regulated(cc.regulated_voltages(smap2))
    want = reference.rhs(cc.transistor_terminals, cc.transistor_polarity, cc.scale, cc.n, cc.capacitor_nodes,
                         cc.capacitance, cc.n_free, cc.n_regulated, q, cc.regulated_voltages(smap2))
    assert np.allclose(core.rhs(q), want, rtol=1e-12, atol=1e-14) and not np.allclose(core.rhs(q), first)
    scale2 = cc.scale * rng.uniform(0.5, 2.0, size=cc.n_transistors)
    core.set_parameters(np.ascontiguousarray(scale2), np.ascontiguousarray(cc.n))
    want = reference.rhs(cc.transistor_terminals, cc.transistor_polarity, scale2, cc.n, cc.capacitor_nodes,
                         cc.capacitance, cc.n_free, cc.n_regulated, q, cc.regulated_voltages(smap2))
    assert np.allclose(core.rhs(q), want, rtol=1e-12, atol=1e-14)


def jacobian_fd(core, q, h=1e-6):
    F = q.size
    J = np.zeros((F, F))
    for j in range(F):
        e = np.zeros(F); e[j] = h
        J[:, j] = (core.rhs(q + e) - core.rhs(q - e)) / (2 * h)
    return J


@pytest.mark.parametrize("dense_threshold", [32, 0])
def test_w_solver_is_block_triangular_on_feed_forward_circuits(rng, dense_threshold):
    """A chain has a block lower triangular Jacobian (each stage depends on the one before), which the
    block-triangular LU factorizes without fill, so it is the one chosen whatever the dense threshold;
    the solve it gives is W^{-1} r."""
    cc, srcs, nodes = buffer_chain(12, "ground")
    core = make_core(cc)
    assert core.set_capacitance(cc.capacitance, dense_threshold) == ""
    core.set_parameters(cc.scale, cc.n)
    core.set_regulated(cc.regulated_voltages(srcs))
    assert core.w_solver() == "btf"
    q = ekv.voltages_to_charges(cc, srcs, {n: P(v) for n, v in zip(nodes, rng.uniform(0, 3, size=len(nodes)))})
    J = jacobian_fd(core, np.asarray(q, dtype=float))
    inv_hg = 2.3
    r = rng.normal(size=cc.n_free)
    u = core.solve_w(inv_hg, np.asarray(q, dtype=float), r)
    assert np.allclose((inv_hg * np.eye(cc.n_free) - J) @ u, r, rtol=1e-6, atol=1e-6 * np.max(np.abs(r)))


def test_w_solver_keeps_the_established_path_when_nothing_is_gained(rng):
    """Random circuits couple every node both ways, so their Jacobian is one strongly connected block
    and the block-triangular form has nothing to offer: a small circuit keeps the dense LU and a large
    threshold-excluded one the sparse LU. Either way W u == r."""
    cc, free, reg, sources = random_circuit(rng, n_free=6, n_reg=2, n_transistors=14, n_extra_caps=4)
    smap = {s: P(rng.uniform(-1, 3)) for s in sources}
    for dense_threshold, want in ((32, "dense"), (0, "sparse")):
        core = make_core(cc)
        assert core.set_capacitance(cc.capacitance, dense_threshold) == ""
        core.set_parameters(cc.scale, cc.n)
        core.set_regulated(cc.regulated_voltages(smap))
        assert core.w_solver() in (want, "btf")          # btf only if it stores strictly fewer entries
        q = rng.uniform(-2, 4, size=cc.n_free)
        J = jacobian_fd(core, q)
        r = rng.normal(size=cc.n_free)
        u = core.solve_w(1.7, q, r)
        assert np.allclose((1.7 * np.eye(cc.n_free) - J) @ u, r, rtol=1e-6, atol=1e-6 * np.max(np.abs(r)))
