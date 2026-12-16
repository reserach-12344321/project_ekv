import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P


def test_nodes_are_distinct_identities():
    a, b = ekv.Node(), ekv.Node()
    assert a != b and hash(a) != hash(b) and a < b
    assert a == a
    assert {a: 1}[a] == 1


def test_node_repr_uses_name():
    assert "vdd" in repr(ekv.Node("vdd"))


def test_voltage_source_validation():
    n = ekv.Node()
    with pytest.raises(ValueError):
        ekv.VoltageSource([])
    with pytest.raises(ValueError):
        ekv.VoltageSource([n, n])
    with pytest.raises(TypeError):
        ekv.VoltageSource([1])  # type: ignore[list-item]


def test_capacitor_validation():
    a, b = ekv.Node(), ekv.Node()
    with pytest.raises(ValueError):
        ekv.Capacitor([a, a], P(1.0))
    g = ekv.Node()
    for bad in (P(0.0), P(np.array([1.0, -1.0]))):        # value checks happen at compile time
        with pytest.raises(ValueError, match="strictly positive"):
            ekv.CompiledCircuit([ekv.VoltageSource([g]), ekv.Capacitor([a, g], bad)])
    with pytest.raises(ValueError):
        ekv.Capacitor([a], P(1.0))
    assert ekv.Capacitor([a, b], P(np.inf)).capacitance == np.inf   # no finiteness policing
    c = ekv.Capacitor([a, b], P(np.ones((3, 2))))
    assert c.capacitance.shape == (3, 2)


def test_transistor_validation():
    s, d, g, b = (ekv.Node() for _ in range(4))
    with pytest.raises(TypeError):
        ekv.Transistor(s, d, g, b)
    with pytest.raises(ValueError):
        ekv.NMOS(s, s, g, b)
    for kw, msg in (({"n": P(0.0)}, "strictly positive"), ({"scale": P(-1.0)}, "non-negative")):
        with pytest.raises(ValueError, match=msg):                 # value checks happen at compile time
            ekv.CompiledCircuit([ekv.VoltageSource([s]), ekv.NMOS(s, d, g, b, **kw), ekv.Capacitor([d, s], P(1.0))])
    t = ekv.PMOS(s, d, g, b, n=P(1.5), scale=P(np.arange(4.0)))
    assert t.polarity == -1 and ekv.NMOS.polarity == 1
    assert t.scale.shape == (4,) and t.n.shape == ()
    assert list(t.connected_nodes) == [s, d, g, b]


def test_three_terminal_ties_body_to_source():
    s, d, g = ekv.Node(), ekv.Node(), ekv.Node()
    t = ekv.ThreeTerminalNMOS(s, d, g, scale=P(2.0))
    assert t.body_node is s and t.polarity == 1
    p = ekv.ThreeTerminalPMOS(s, d, g)
    assert p.body_node is s and p.polarity == -1
