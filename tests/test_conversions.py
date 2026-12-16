"""B3: charge <-> voltage conversions."""

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P
import reference
from conftest import random_circuit


def test_round_trip_random_circuits(rng):
    for _ in range(10):
        cc, free, reg, sources = random_circuit(rng, n_free=int(rng.integers(1, 6)), n_reg=2)
        smap = {s: P(rng.uniform(-2, 5)) for s in sources}
        v = rng.uniform(-2, 5, size=cc.n_free)
        q = ekv.voltages_to_charges(cc, smap, v)
        assert q.shape == (cc.n_free,)
        assert np.allclose(ekv.charges_to_voltages(cc, smap, q), v, rtol=1e-12, atol=1e-12)
        v_reg = cc.regulated_voltages(smap)
        q_ref = reference.voltages_to_charges(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated, v, v_reg)
        assert np.allclose(q, q_ref, rtol=1e-13)


def test_unit_self_capacitance_makes_charge_equal_voltage():
    """With C = 1 to a 0 V regulated node and no coupling, q == V numerically."""
    g = ekv.Node("g")
    free = [ekv.Node() for _ in range(3)]
    src = ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([src, [ekv.Capacitor([f, g], P(1.0)) for f in free]])
    v = np.array([0.3, -1.0, 2.5])
    assert np.array_equal(ekv.voltages_to_charges(cc, {src: P(0.0)}, v), v)


def test_dict_voltages_and_errors():
    p, g, f = ekv.Node("p"), ekv.Node("g"), ekv.Node("f")
    vdd, vss = ekv.VoltageSource([p]), ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([vdd, vss, ekv.Capacitor([f, g], P(2.0)), ekv.Capacitor([f, p], P(1.0))])
    smap = {vdd: P(3.0), vss: P(0.0)}
    q = ekv.voltages_to_charges(cc, smap, {f: P(1.0)})
    # q = (2 + 1) * 1.0 - 1 * 3.0 - 2 * 0.0
    assert np.allclose(q, [0.0])
    with pytest.raises(ValueError, match="no voltage given for free node"):
        ekv.voltages_to_charges(cc, smap, {})
    with pytest.raises(ValueError, match="regulated"):
        ekv.voltages_to_charges(cc, smap, {f: P(1.0), p: P(3.0)})
    with pytest.raises(ValueError, match="not part"):
        ekv.voltages_to_charges(cc, smap, {f: P(1.0), ekv.Node(): P(0.0)})
    with pytest.raises(ValueError, match="last axis"):
        ekv.voltages_to_charges(cc, smap, np.zeros(2))
    with pytest.raises(ValueError, match="last axis"):
        ekv.charges_to_voltages(cc, smap, np.zeros(2))


def test_batch_broadcasting_across_kinds(rng):
    """Capacitance batch (3,1), source batch (4,), free-voltage batch () -> (3,4,F)."""
    cc, free, reg, sources = random_circuit(rng, n_free=2, n_reg=2, n_transistors=0, batch=(3, 1))
    smap = {sources[0]: P(rng.uniform(0, 3, size=4)), sources[1]: P(0.0)}
    v = {free[0]: P(1.0), free[1]: P(-0.5)}
    q = ekv.voltages_to_charges(cc, smap, v)
    assert q.shape == (3, 4, 2)
    back = ekv.charges_to_voltages(cc, smap, q)
    assert back.shape == (3, 4, 2)
    assert np.allclose(back, [1.0, -0.5])
    sub = ekv.charges_to_voltages(cc, smap, q, nodes=[free[1]])
    assert sub.shape == (3, 4, 1) and np.allclose(sub, -0.5)
    # spot-check one element against the loop reference
    v_reg = cc.regulated_voltages(smap)  # (4, 2)
    q_ref = reference.voltages_to_charges(cc.capacitor_nodes, cc.capacitance[2, 0], 2, 2,
                                          np.array([1.0, -0.5]), v_reg[1])
    assert np.allclose(q[2, 1], q_ref)


def test_batched_free_voltages_dict(rng):
    cc, free, reg, sources = random_circuit(rng, n_free=2, n_reg=1, n_transistors=0)
    smap = {sources[0]: P(0.0)}
    q = ekv.voltages_to_charges(cc, smap, {free[0]: P(np.arange(5.0)), free[1]: P(0.0)})
    assert q.shape == (5, 2)
    assert np.allclose(ekv.charges_to_voltages(cc, smap, q)[:, 0], np.arange(5.0))
