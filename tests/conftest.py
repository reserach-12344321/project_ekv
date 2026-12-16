"""Shared helpers: random circuits and their plain-array descriptions."""

from __future__ import annotations

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P


def random_circuit(rng, n_free=4, n_reg=2, n_transistors=6, n_extra_caps=3, batch=()):
    """A random circuit whose free-node capacitance matrix is SPD.

    Every free node gets a capacitor to a random regulated node, then random
    extra capacitors between random distinct nodes. Transistors have random
    terminals among all nodes (source != drain). Returns the compiled circuit
    plus the node lists and sources.
    """
    free = [ekv.Node(f"f{i}") for i in range(n_free)]
    reg = [ekv.Node(f"r{i}") for i in range(n_reg)]
    nodes = free + reg
    sources = [ekv.VoltageSource([r]) for r in reg]
    caps = [ekv.Capacitor([f, reg[rng.integers(n_reg)]], P(rng.uniform(0.5, 2.0, size=batch)))
            for f in free]
    for _ in range(n_extra_caps):
        a, b = rng.choice(len(nodes), size=2, replace=False)
        caps.append(ekv.Capacitor([nodes[a], nodes[b]], P(rng.uniform(0.5, 2.0, size=batch))))
    transistors = []
    for _ in range(n_transistors):
        s, d = rng.choice(len(nodes), size=2, replace=False)
        g, b = rng.integers(len(nodes), size=2)
        cls = ekv.NMOS if rng.random() < 0.5 else ekv.PMOS
        transistors.append(cls(nodes[s], nodes[d], nodes[g], nodes[b],
                               n=P(rng.uniform(1.0, 2.0, size=batch)),
                               scale=P(rng.uniform(0.1, 2.0, size=batch))))
    cc = ekv.CompiledCircuit({"caps": caps, "trans": transistors, "src": sources})
    return cc, free, reg, sources


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def saves(times, nodes):
    """`save_items` recording the voltages and charges of `nodes` at `times` (read with `volts_of`, `charges_of`)."""
    return [ekv.VoltageSaveGroup(times, nodes), ekv.ChargeSaveGroup(times, nodes)]


def recording_of(res, kind):
    """The recording of the one save group of type `kind` that `res` was run with."""
    groups = [g for g in res.saved if type(g) is kind]
    assert len(groups) == 1, f"expected one {kind.__name__} in the result, found {len(groups)}"
    return res[groups[0]]


def volts_of(res):
    return recording_of(res, ekv.VoltageSaveGroup)


def charges_of(res):
    return recording_of(res, ekv.ChargeSaveGroup)


def through_files(directory, cc, initial_charges, inputs, save_items, solver):
    """Write every argument of `simulate` to its own file and read them all back, on the circuit read back."""
    d = str(directory)
    ekv.write_circuit(f"{d}/circuit.json", f"{d}/parameters.npz", cc)
    ekv.write_initial_charges(f"{d}/q0.npz", initial_charges)
    ekv.write_inputs(f"{d}/inputs.npz", inputs, cc)
    ekv.write_save_items(f"{d}/save_items.json", save_items, cc)
    ekv.write_solver(f"{d}/solver.json", solver)
    cc2 = ekv.read_circuit(f"{d}/circuit.json", f"{d}/parameters.npz")
    return (cc2, ekv.read_initial_charges(f"{d}/q0.npz", cc2), ekv.read_inputs(f"{d}/inputs.npz", cc2),
            ekv.read_save_items(f"{d}/save_items.json", cc2), ekv.read_solver(f"{d}/solver.json"))
