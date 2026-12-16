"""walk: every container, object, Node and leaf once, depth first, with descent stopped at leaves."""
import numpy as np
import pytest
import project_ekv as ekv
from project_ekv import Node, NMOS, Parameter, walk, components
from project_ekv.parameter import parameters
from project_ekv import Parameter as P


def has(seq, obj):
    return sum(x is obj for x in seq)


class Cell:
    def __init__(self, x, y, gate):
        self.nodes = (x, y); self.t = NMOS(x, y, gate, y, scale=Parameter(np.ones(3)))


def test_walk_yields_once_and_stops_at_leaves():
    a, b, gate = Node("a"), Node("b"), Node("gate"); cell = Cell(a, b, gate); shared = [cell, cell]
    tree = {"cells": shared, "again": shared, "n": 3, "arr": np.zeros(2), "name": "x", "node": a}
    seen = list(walk(tree))
    assert has(seen, tree) == 1 and has(seen, shared) == 1 and has(seen, cell) == 1
    assert has(seen, a) == 1 and has(seen, b) == 1 and has(seen, gate) == 1     # nodes once, from wherever they are reached
    assert has(seen, cell.t) == 1 and has(seen, cell.t.scale) == 0             # components entered by default; arrays atomic
    assert not any(isinstance(x, (int, str, np.ndarray)) for x in seen)
    is_component = lambda o: isinstance(o, ekv.AbstractComponent)
    stopped = list(walk(tree, leaf=is_component))
    assert has(stopped, cell.t) == 1 and has(stopped, gate) == 0 and has(stopped, b) == 1   # gate is only reachable through the component
    found = [x for x in walk(tree, leaf=lambda o: isinstance(o, Parameter)) if isinstance(x, Parameter)]
    assert len(found) == 2 and has(found, cell.t.scale) == 1 and has(found, cell.t.n) == 1   # the transistor's scale and n


def test_walk_order_is_depth_first_left_to_right():
    p1, p2, p3 = (Parameter(float(i)) for i in range(3))
    tree = [{"k": p1}, (p2, [p3])]
    assert [x is y for x, y in zip(parameters(tree), [p1, p2, p3])] == [True] * 3


def test_components_order_and_uniqueness():
    a, b, g = Node(), Node(), Node(); c1 = Cell(a, b, g); c2 = Cell(b, a, g)
    assert components({"x": [c2, c1], "y": c1}) == [c1.t, c2.t]              # creation order, once each


def test_substitute_copies_only_paths_to_swapped_objects():
    from collections import namedtuple
    from project_ekv.tree_utils import substitute
    NT = namedtuple("NT", "x y")

    class Slotted:
        __slots__ = ("v", "w")
        def __init__(self, v, w): self.v, self.w = v, w

    a, b = Node("a"), Node("b"); arr = np.zeros(3); p_old, p_new = Parameter(1.0), Parameter(2.0)
    untouched = {"k": [arr, a]}; slotted = Slotted(p_old, b); nt = NT(slotted, untouched)
    k_old, k_new = ekv.VoltageSource([a]), ekv.VoltageSource([b])
    tree = {"nt": nt, "same": untouched, "list": [1, "s", b, arr], k_old: "a component as a dict key"}
    out = substitute(tree, {id(p_old): p_new, id(k_old): k_new})
    assert out is not tree and out["nt"] is not nt and out["nt"].x is not slotted            # on the path: copied
    assert isinstance(out["nt"], NT) and isinstance(out["nt"].x, Slotted)
    assert out["nt"].x.v is p_new and out["nt"].x.w is b                                     # swapped leaf; node shared
    assert out["nt"].y is untouched and out["same"] is untouched and out["list"] is tree["list"]   # no swapped object below: shared
    assert out["list"][3] is arr and untouched["k"][0] is arr                                # plain arrays never copied
    assert k_new in out and out[k_new] == "a component as a dict key" and k_old not in out   # dict keys are swapped too
    assert tree["nt"].x.v is p_old                                                           # the original is untouched
    # a self-referencing structure terminates
    cyc = [p_old]; cyc.append(cyc)
    out = substitute(cyc, {id(p_old): p_new}); assert out[0] is p_new and out[1] is out


def test_map_components_shares_untouched_components():
    from project_ekv import map_components
    a, b, g = Node(), Node(), Node(); c1 = Cell(a, b, g); c2 = Cell(b, a, g)
    circuit = {"left": c1, "right": c2, "sources": {ekv.VoltageSource([g]): Parameter(1.0)}}
    def rule(c):
        if c is c1.t:
            import copy
            new = copy.copy(c); new.scale = Parameter(np.full(4, 2.0)); return new
        return c
    out = map_components(circuit, rule)
    assert out["right"] is c2 and out["sources"] is circuit["sources"]                      # untouched: shared
    assert out["left"] is not c1 and out["left"].t is not c1.t and out["left"].t.id == c1.t.id
    assert out["left"].nodes is c1.nodes and out["left"].t.scale.shape == (4,) and c1.t.scale.shape == (3,)
    assert [c.id for c in components(out)] == [c1.t.id, c2.t.id, circuit["sources"].__iter__().__next__().id]


def test_parameter_tree_functions():
    """`parameters`, `batch_shape` and `map_parameters` over arbitrary structures: Parameters are the leaves,
    plain arrays and everything else are left alone, and untouched parts are shared."""
    a, b = ekv.VoltageSource([ekv.Node()]), ekv.VoltageSource([ekv.Node()])
    p = P(np.arange(6.0).reshape(2, 3), (3,))
    inputs = ekv.InputSchedule([0.0, 1.0], {a: P(np.zeros((4, 1))), b: P(1.0)})
    tree = {"p": p, "plain": np.zeros(2), "n": 3, "inputs": inputs}
    assert ekv.parameters(tree) == [p, inputs.values[a], inputs.values[b]]
    assert ekv.batch_shape(tree) == (4, 2)                  # (2,) with (4, 1) and ()
    out = ekv.map_parameters(tree, lambda q: P(np.asarray(q) * 2, q.base_shape))
    assert np.array_equal(out["p"], 2 * np.asarray(p)) and out["plain"] is tree["plain"] and out["n"] == 3
    assert isinstance(out["inputs"], ekv.InputSchedule) and list(out["inputs"].values) == [a, b]
    assert out["inputs"].values[b] == 2.0 and inputs.values[b] == 1.0      # the original is not modified
    with pytest.raises(ValueError):
        ekv.batch_shape([P(np.zeros(2)), P(np.zeros(3))])

