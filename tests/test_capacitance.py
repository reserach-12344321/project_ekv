"""B2: the capacitance matrix, checked against hand-computed cases and the
loop reference."""

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P
import reference
from conftest import random_circuit


def test_hand_computed_four_node_example(rng):
    c0, cg = rng.uniform(0.5, 10, size=2)
    nodes = [ekv.Node(str(i)) for i in range(4)]
    caps = [ekv.Capacitor((nodes[0], nodes[1]), P(c0)), ekv.Capacitor((nodes[0], nodes[2]), P(c0)),
            ekv.Capacitor((nodes[0], nodes[3]), P(cg)), ekv.Capacitor((nodes[1], nodes[3]), P(cg)),
            ekv.Capacitor((nodes[2], nodes[3]), P(cg))]
    cc = ekv.CompiledCircuit([caps, ekv.VoltageSource([nodes[3]])])
    c_ff, c_fr = cc.capacitance_matrices()
    expected_ff = np.array([[2 * c0 + cg, -c0, -c0], [-c0, c0 + cg, 0], [-c0, 0, c0 + cg]])
    expected_fr = np.array([[-cg], [-cg], [-cg]])
    assert np.allclose(c_ff, expected_ff, rtol=1e-12)
    assert np.allclose(c_fr, expected_fr, rtol=1e-12)


def test_parallel_capacitors_add(rng):
    c1, c2 = rng.uniform(0.5, 10, size=2)
    f, r = ekv.Node(), ekv.Node()
    cc = ekv.CompiledCircuit([ekv.Capacitor([f, r], P(c1)), ekv.Capacitor([r, f], P(c2)), ekv.VoltageSource([r])])
    c_ff, c_fr = cc.capacitance_matrices()
    assert np.allclose(c_ff, [[c1 + c2]]) and np.allclose(c_fr, [[-(c1 + c2)]])


def test_laplacian_properties_and_reference_agreement(rng):
    for _ in range(20):
        cc, *_ = random_circuit(rng, n_free=int(rng.integers(1, 6)), n_reg=int(rng.integers(1, 4)),
                                n_transistors=0, n_extra_caps=int(rng.integers(0, 8)))
        c_ff, c_fr = cc.capacitance_matrices()
        assert np.allclose(c_ff, c_ff.T)
        # Laplacian: each row sums to zero over all nodes
        assert np.allclose(c_ff.sum(axis=1) + c_fr.sum(axis=1), 0.0)
        assert np.all(np.linalg.eigvalsh(c_ff) > 0)
        ref_ff, ref_fr = reference.free_blocks(cc.capacitor_nodes, cc.capacitance, cc.n_free, cc.n_regulated)
        # same numbers, possibly different summation order
        assert np.allclose(c_ff, ref_ff, rtol=1e-14, atol=0) and np.allclose(c_fr, ref_fr, rtol=1e-14, atol=0)


def test_batched_capacitance_matches_per_row_reference(rng):
    cc, *_ = random_circuit(rng, n_free=3, n_reg=2, n_transistors=0, n_extra_caps=3, batch=(2, 3))
    assert cc.capacitance.shape == (2, 3, cc.n_capacitors)
    c_ff, c_fr = cc.capacitance_matrices()
    assert c_ff.shape == (2, 3, 3, 3) and c_fr.shape == (2, 3, 3, 2)
    for i in range(2):
        for j in range(3):
            ref_ff, ref_fr = reference.free_blocks(cc.capacitor_nodes, cc.capacitance[i, j],
                                                   cc.n_free, cc.n_regulated)
            assert np.allclose(c_ff[i, j], ref_ff, rtol=1e-14, atol=0)
            assert np.allclose(c_fr[i, j], ref_fr, rtol=1e-14, atol=0)


def test_explicit_capacitance_argument_and_shape_check(rng):
    cc, *_ = random_circuit(rng, n_free=2, n_reg=1, n_transistors=0, n_extra_caps=1)
    c_ff, _ = cc.capacitance_matrices(np.ones(cc.n_capacitors))
    ref_ff, _ = reference.free_blocks(cc.capacitor_nodes, np.ones(cc.n_capacitors), 2, 1)
    assert np.allclose(c_ff, ref_ff, rtol=1e-14, atol=0)
    with pytest.raises(ValueError):
        cc.capacitance_matrices(np.ones(cc.n_capacitors + 1))
