"""B1: component discovery, node classification, dropping, packing, errors."""

import copy

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P
from project_ekv import components


def inverter(power, ground, inp, out, **kw):
    return [ekv.PMOS(power, out, inp, power, **kw), ekv.NMOS(ground, out, inp, ground, **kw)]


class Cell:
    """An object holding nested gates, like the cell classes users write."""

    def __init__(self, power, ground, inp, out):
        self.mid = ekv.Node("mid")
        self.gates = [inverter(power, ground, inp, self.mid), inverter(power, ground, self.mid, out)]
        self.caps = (ekv.Capacitor([self.mid, ground], P(1.0)), ekv.Capacitor([out, ground], P(1.0)))
        self.meta = {"name": "buffer", "n_stages": 2}


class Slotted:
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b


def test_discovery_finds_each_component_once_in_creation_order():
    p, g, i, o = (ekv.Node(x) for x in "pgio")
    cell = Cell(p, g, i, o)
    src = [ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([i])]
    tree = {"cell": cell, "again": cell.gates, "srcs": tuple(src), src[0]: "key", "nested": [[[cell.caps[0]]]],
            "slots": Slotted(src[1], [cell.caps[1]]), "junk": (None, 3, "s", np.zeros(2))}
    comps = components(tree)
    assert len(comps) == 4 + 2 + 3
    assert [c.id for c in comps] == sorted(c.id for c in comps)
    assert len({id(c) for c in comps}) == len(comps)


def test_discovery_handles_cycles():
    a = ekv.Node()
    b = ekv.Node()
    cap = ekv.Capacitor([a, b], P(1.0))
    container = [cap]
    container.append(container)  # self reference
    assert components(container) == [cap]


def test_components_are_leaves():
    """Attributes of a component are not searched for more components."""

    class CapacitorWithExtras(ekv.Capacitor):
        pass  # no __slots__, so instances get a __dict__

    a, b, c = ekv.Node(), ekv.Node(), ekv.Node()
    inner = ekv.Capacitor([a, b], P(1.0))
    outer = CapacitorWithExtras([b, c], P(1.0))
    outer.extra = inner
    assert components(outer) == [outer]
    assert components([outer, inner]) == [inner, outer]


def test_unknown_component_type_is_rejected():
    a, b = ekv.Node(), ekv.Node()
    comp = ekv.AbstractComponent([a, b])
    with pytest.raises(TypeError):
        ekv.CompiledCircuit([comp, ekv.VoltageSource([a]), ekv.Capacitor([a, b], P(1.0))])


def test_node_classification_and_ordering():
    p, g, i, o = (ekv.Node(x) for x in "pgio")
    cell = Cell(p, g, i, o)
    vdd, vss, vin = ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([i])
    cc = ekv.CompiledCircuit([vin, cell, vss, vdd])
    assert cc.regulated_nodes == [p, g, i]
    assert cc.free_nodes == [o, cell.mid]
    assert cc.free_node_mapping == {o: P(0), cell.mid: P(1)}
    assert cc.regulated_node_mapping == {p: P(0), g: P(1), i: P(2)}
    assert cc.sources == [vdd, vss, vin]
    assert cc.regulated_source.tolist() == [0, 1, 2]
    assert cc.n_transistors == 4 and cc.n_capacitors == 2
    # terminal indices: second stage PMOS is (s=p, d=o, g=mid, b=p)
    t = cell.gates[1][0]
    k = cc.transistor_mapping[t]
    assert cc.transistor_terminals[k].tolist() == [2, 0, 1, 2]
    assert cc.transistor_polarity[k] == -1


def test_node_regulated_twice_is_an_error():
    a, b = ekv.Node(), ekv.Node()
    with pytest.raises(ValueError, match="two voltage sources"):
        ekv.CompiledCircuit([ekv.VoltageSource([a]), ekv.VoltageSource([a]), ekv.Capacitor([a, b], P(1.0))])


def test_source_covering_several_nodes():
    a, b, f = ekv.Node(), ekv.Node(), ekv.Node()
    src = ekv.VoltageSource([a, b])
    cc = ekv.CompiledCircuit([src, ekv.Capacitor([f, a], P(1.0)), ekv.Capacitor([f, b], P(2.0))])
    assert cc.regulated_nodes == [a, b] and cc.regulated_source.tolist() == [0, 0]
    v = cc.regulated_voltages({src: P(1.5)})
    assert v.tolist() == [1.5, 1.5]


def test_inert_components():
    """A capacitor or a transistor between two regulated nodes is kept (it carries source charge when a
    source steps, or source current) but touches no free row."""
    p, g, f = ekv.Node("p"), ekv.Node("g"), ekv.Node("f")
    inert_t = ekv.NMOS(p, g, f, g)          # source and drain regulated, gate free
    inert_c = ekv.Capacitor([p, g], P(5.0))    # regulated-regulated
    live_t = ekv.NMOS(g, f, p, g)
    live_c = ekv.Capacitor([f, g], P(1.0))
    cc = ekv.CompiledCircuit([inert_t, inert_c, live_t, live_c, ekv.VoltageSource([p]), ekv.VoltageSource([g])])
    assert cc.transistors == [inert_t, live_t]
    assert cc.capacitors == [inert_c, live_c] and not hasattr(cc, "dropped_capacitors")
    assert cc.free_nodes == [f]
    c_ff, c_fr = cc.capacitance_matrices()                  # the regulated-regulated capacitor is in neither block
    assert np.array_equal(c_ff, [[1.0]]) and np.array_equal(c_fr, [[0.0, -1.0]])


def test_no_free_nodes_is_an_error():
    a, b = ekv.Node(), ekv.Node()
    with pytest.raises(ValueError, match="no free nodes"):
        ekv.CompiledCircuit([ekv.VoltageSource([a]), ekv.VoltageSource([b]), ekv.NMOS(a, b, a, b)])


def test_floating_free_node_is_an_error():
    p, f = ekv.Node("p"), ekv.Node("floating")
    with pytest.raises(ValueError, match="floating"):
        ekv.CompiledCircuit([ekv.VoltageSource([p]), ekv.NMOS(p, f, p, p)])


def test_floating_island_is_an_error():
    p, f1, f2 = ekv.Node("p"), ekv.Node("f1"), ekv.Node("f2")
    with pytest.raises(ValueError, match="singular"):
        ekv.CompiledCircuit([ekv.VoltageSource([p]), ekv.NMOS(p, f1, p, p), ekv.Capacitor([f1, f2], P(1.0))])


def test_chain_to_regulated_is_fine():
    p, f1, f2 = ekv.Node("p"), ekv.Node("f1"), ekv.Node("f2")
    cc = ekv.CompiledCircuit([ekv.VoltageSource([p]), ekv.Capacitor([f1, f2], P(1.0)), ekv.Capacitor([f2, p], P(1.0))])
    assert cc.n_free == 2 and cc.n_transistors == 0


def test_parameter_packing_and_broadcasting():
    p, g, i, o = (ekv.Node(x) for x in "pgio")
    t1 = ekv.PMOS(p, o, i, p, scale=P(np.full((5,), 0.7)), n=P(1.2))
    t2 = ekv.NMOS(g, o, i, g, scale=P(np.full((3, 1), 1.0)), n=P(np.ones((2, 1, 1))))
    cc = ekv.CompiledCircuit([t1, t2, ekv.Capacitor([o, g], P(np.ones(4))),
                              ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([i])])
    assert cc.scale.shape == (3, 5, 2) and cc.n.shape == (2, 1, 1, 2) and cc.capacitance.shape == (4, 1)
    assert np.all(cc.scale[..., 0] == 0.7) and np.all(cc.scale[..., 1] == 1.0)
    assert np.all(cc.n[..., 0] == 1.2) and np.all(cc.n[..., 1] == 1.0)


def test_parameter_shape_mismatch_is_an_error():
    p, g, i, o = (ekv.Node(x) for x in "pgio")
    t1 = ekv.PMOS(p, o, i, p, scale=P(np.ones(5)))
    t2 = ekv.NMOS(g, o, i, g, scale=P(np.ones(4)))
    with pytest.raises(ValueError, match="scale batch shapes"):
        ekv.CompiledCircuit([t1, t2, ekv.Capacitor([o, g], P(1.0)),
                             ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([i])])


def test_regulated_voltages_validation():
    p, g, f = ekv.Node(), ekv.Node(), ekv.Node()
    vdd, vss = ekv.VoltageSource([p]), ekv.VoltageSource([g])
    cc = ekv.CompiledCircuit([vdd, vss, ekv.Capacitor([f, g], P(1.0))])
    assert cc.regulated_voltages({vdd: P(3.0), vss: P(0.0)}).tolist() == [3.0, 0.0]
    assert cc.regulated_voltages({vdd: P(np.array([3.0, 4.0])), vss: P(0.0)}).shape == (2, 2)
    with pytest.raises(ValueError, match="no voltage given"):
        cc.regulated_voltages({vdd: P(3.0)})
    with pytest.raises(ValueError, match="not a voltage source"):
        cc.regulated_voltages({vdd: P(3.0), vss: P(0.0), ekv.VoltageSource([ekv.Node()]): P(1.0)})


def test_map_components_rebuilds_structure_and_keeps_ordering():
    p, g, i, o = (ekv.Node(x) for x in "pgio")
    cell = Cell(p, g, i, o)
    vdd, vss, vin = ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([i])
    circuit = {"cell": cell, "shared": cell.gates[0], "srcs": (vdd, vss, vin), "meta": ("x", 3, None)}
    rng = np.random.default_rng(0)
    seen = []

    def rule(comp):
        seen.append(comp.id)
        if isinstance(comp, ekv.Transistor):
            new = copy.copy(comp); new.scale = P(rng.lognormal(size=4)); return new
        if isinstance(comp, ekv.Capacitor):
            new = copy.copy(comp); new.capacitance = P(2.0); return new
        return comp                                       # sources: unchanged, same objects

    new = ekv.map_components(circuit, rule)
    assert seen == sorted(seen)                                   # creation order
    assert new is not circuit and new["cell"] is not cell and type(new["cell"]) is Cell
    assert new["cell"].meta == cell.meta and new["meta"] == circuit["meta"]
    assert new["shared"] is new["cell"].gates[0]                  # shared references stay shared
    for old_t, new_t in zip(cell.gates[1], new["cell"].gates[1]):
        assert new_t is not old_t and type(new_t) is type(old_t) and new_t.id == old_t.id
        assert new_t.source_node is old_t.source_node and new_t.gate_node is old_t.gate_node   # nodes shared
        assert new_t.scale.shape == (4,) and old_t.scale.shape == ()                           # original untouched
    assert new["srcs"][0] is vdd                                   # sources have no parameters: same objects
    cc_old, cc_new = ekv.CompiledCircuit(circuit), ekv.CompiledCircuit(new)
    assert cc_new.scale.shape == (4, 4) and cc_new.capacitance.shape == (2,)
    assert cc_new.free_nodes == cc_old.free_nodes and cc_new.regulated_nodes == cc_old.regulated_nodes
    assert np.array_equal(cc_new.transistor_terminals, cc_old.transistor_terminals)
    assert [t.id for t in cc_new.transistors] == [t.id for t in cc_old.transistors]
    assert np.all(cc_new.capacitance == 2.0) and np.all(cc_old.capacitance == 1.0)


def test_map_components_handles_cycles_and_validates():
    a, b = ekv.Node(), ekv.Node()
    cap = ekv.Capacitor([a, b], P(1.0))
    container = [cap]
    container.append(container)
    def bigger(c):
        c = copy.copy(c); c.capacitance = P(3.0); return c
    new = ekv.map_components(container, bigger)
    assert new[1] is new and new[0].capacitance == 3.0 and cap.capacitance == 1.0
    # a freshly built replacement also takes the original's ordering position
    fresh = ekv.map_components(container, lambda c: ekv.Capacitor(c.connected_nodes, P(3.0)))
    assert fresh[0].id == cap.id and fresh[0] is not cap
    # a bad value slipped in by assignment is caught at compile time
    bad = ekv.map_components(container, lambda c: bigger(c))
    bad[0].capacitance = P(-1.0)
    with pytest.raises(ValueError, match="strictly positive"):
        ekv.CompiledCircuit([bad, ekv.VoltageSource([a])])
    bad[0].capacitance = 2.0
    with pytest.raises(TypeError, match="must be a Parameter"):
        ekv.CompiledCircuit([bad, ekv.VoltageSource([a])])
    with pytest.raises(TypeError, match="rule must return a component"):
        ekv.map_components([cap], lambda c: {"capacitance": P(3.0)})
    with pytest.raises(TypeError, match="rule must return a component"):
        ekv.map_components([cap], lambda c: None)
    t = ekv.NMOS(a, b, a, a)
    def retune(c):
        c = copy.copy(c); c.n = P(1.5); c.scale = P(np.ones(3)); return c
    t2 = ekv.map_components([t], retune)[0]
    assert t2.n == 1.5 and t2.scale.shape == (3,) and t.n == 1.0
    with pytest.raises(ValueError, match="replacement"):
        ekv.CompiledCircuit([t, t2, ekv.VoltageSource([a]), ekv.Capacitor([b, a], P(1.0))])


def test_free_indices():
    p, g, f = ekv.Node(), ekv.Node(), ekv.Node()
    cc = ekv.CompiledCircuit([ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.Capacitor([f, g], P(1.0))])
    assert cc.free_indices([f]).tolist() == [0]
    with pytest.raises(ValueError, match="regulated"):
        cc.free_indices([p])
    with pytest.raises(ValueError, match="not part"):
        cc.free_indices([ekv.Node()])
