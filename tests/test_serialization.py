"""E1-E4: file round trips, one file per part of a simulation."""

import json

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P
from conftest import random_circuit, saves, through_files, volts_of, charges_of


def nand_like(rng, batch_scale=(), batch_cap=()):
    p, g, a, b, out, mid = (ekv.Node(x) for x in ("p", "g", "a", "b", "out", None))
    comps = [ekv.PMOS(p, out, a, p, scale=P(rng.uniform(0.5, 1, size=batch_scale))), ekv.PMOS(p, out, b, p, scale=P(0.7)),
             ekv.NMOS(g, mid, b, g), ekv.NMOS(mid, out, a, g, n=P(1.3)), ekv.PMOS(p, mid, b, p, scale=P(0.7)),
             ekv.Capacitor([out, g], P(rng.uniform(0.5, 2, size=batch_cap))), ekv.Capacitor([mid, g], P(1.0)),
             ekv.Capacitor([mid, out], P(0.1))]
    srcs = [ekv.VoltageSource([p]), ekv.VoltageSource([g]), ekv.VoltageSource([a, b])]
    return ekv.CompiledCircuit([comps, srcs]), srcs, out, mid


def same_packed(a, b):
    for name in ("transistor_terminals", "transistor_polarity", "capacitor_nodes", "regulated_source",
                 "scale", "n", "capacitance"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.n_free == b.n_free and a.n_regulated == b.n_regulated and a.n_sources == b.n_sources
    assert [n.name for n in a.free_nodes + a.regulated_nodes] == [n.name for n in b.free_nodes + b.regulated_nodes]
    assert [[a.node_mapping[n] for n in s.connected_nodes] for s in a.sources] == \
           [[b.node_mapping[n] for n in s.connected_nodes] for s in b.sources]


def test_E1_circuit_round_trip(rng, tmp_path):
    cc, *_ = nand_like(rng)
    topology, parameters = ekv.topology_to_dict(cc), ekv.parameters_to_arrays(cc)
    back = ekv.circuit_from_parts(json.loads(json.dumps(topology)), parameters)     # the topology is plain JSON
    same_packed(cc, back)
    ekv.write_circuit(tmp_path / "c.json", tmp_path / "p.npz", cc)
    same_packed(cc, ekv.read_circuit(tmp_path / "c.json", tmp_path / "p.npz"))
    for _ in range(10):
        rc, *_ = random_circuit(rng, n_free=int(rng.integers(1, 6)), n_reg=int(rng.integers(1, 4)),
                                n_transistors=int(rng.integers(0, 8)))
        same_packed(rc, ekv.circuit_from_parts(ekv.topology_to_dict(rc), ekv.parameters_to_arrays(rc)))


def test_E1_topology_holds_no_values_and_parameters_are_stored_as_given(rng, tmp_path):
    """The topology has no numbers but indices; the parameters keep every component's own shape (a scalar
    stays a scalar, nothing is broadcast), and one topology serves several parameter sets."""
    p, g, x, y, f = (ekv.Node(n) for n in "pgxyf")
    N = 100
    ts = [ekv.NMOS(g, f, x, g, scale=P(rng.uniform(0.5, 2, size=N)))] + \
         [ekv.PMOS(p, f, y, p, scale=P(0.7 + 0.01 * i), n=P(1.0 + 0.1 * i)) for i in range(5)]
    caps = [ekv.Capacitor([f, g], P(np.array([[1.0], [2.0]]))), ekv.Capacitor([f, x], P(0.2)),
            ekv.Capacitor([x, p], P(0.3))]                       # the last one between two regulated nodes
    srcs = [ekv.VoltageSource([n]) for n in (p, g, x, y)]
    cc = ekv.CompiledCircuit([ts, caps, srcs])
    topology = ekv.topology_to_dict(cc)
    numbers = [v for t in topology["transistors"] for k, v in t.items() if k != "type"] + \
              [v for c in topology["capacitors"] for v in c.values()]
    assert all(isinstance(v, int) for v in numbers) and "scale" not in topology["transistors"][0]
    assert len(topology["capacitors"]) == 3
    arrays = ekv.parameters_to_arrays(cc)
    assert sum(a.size for k, a in arrays.items() if k.endswith(":values")) == N + 5 + 6 + 2 + 2     # not T x N
    ekv.write_circuit(tmp_path / "c.json", tmp_path / "p.npz", cc)
    back = ekv.read_circuit(tmp_path / "c.json", tmp_path / "p.npz")
    for kind, owners in (("scale", "transistors"), ("n", "transistors"), ("capacitance", "capacitors")):
        for c0, c1 in zip(getattr(cc, owners), getattr(back, owners)):
            v0, v1 = getattr(c0, kind), getattr(c1, kind)
            assert isinstance(v1, ekv.Parameter) and v1.shape == v0.shape and np.array_equal(v1, v0), kind
    same_packed(cc, back)
    # another parameter set for the same topology: the topology file comes out identical
    nominal = ekv.CompiledCircuit(ekv.map_components(cc.components, lambda c: c if not isinstance(c, ekv.NMOS)
                                                     else ekv.NMOS(g, f, x, g, scale=P(1.0))))
    ekv.write_circuit(tmp_path / "c2.json", tmp_path / "p2.npz", nominal)
    assert open(tmp_path / "c2.json").read() == open(tmp_path / "c.json").read()
    other = ekv.read_circuit(tmp_path / "c.json", tmp_path / "p2.npz")
    assert other.transistors[0].scale.shape == () and other.scale.shape == (cc.n_transistors,)


def test_E2_each_part_round_trips_on_its_own(rng, tmp_path):
    cc, srcs, out, mid = nand_like(rng, batch_scale=(3,))
    cc2 = ekv.circuit_from_parts(ekv.topology_to_dict(cc), ekv.parameters_to_arrays(cc))   # the same circuit, new objects
    # inputs: each value keeps its own batch shape and base shape; keys become the reading circuit's sources
    inputs = ekv.InputSchedule([0.0, 1.0, 3.0], {srcs[0]: P(3.5), srcs[1]: P(np.array([0.0, 0.1])),
                                                 srcs[2]: P(np.array([[0.0, 3.5]] * 4), (2,))})
    ekv.write_inputs(tmp_path / "inputs.npz", inputs, cc)
    back = ekv.read_inputs(tmp_path / "inputs.npz", cc2)
    assert np.array_equal(back.times, inputs.times) and list(back.values) == cc2.sources
    for s1, s2 in zip(cc.sources, cc2.sources):
        assert back.values[s2].base_shape == inputs.values[s1].base_shape
        assert np.array_equal(back.values[s2], inputs.values[s1]) and back.values[s2].shape == inputs.values[s1].shape
    with pytest.raises(ValueError, match="not a voltage source"):
        ekv.write_inputs(tmp_path / "x.npz", ekv.InputSchedule([0.0, 1.0], {ekv.VoltageSource([ekv.Node()]): P(0.0)}), cc)
    # initial charges
    q0 = P(rng.uniform(size=(3, cc.n_free)), (cc.n_free,))
    ekv.write_initial_charges(tmp_path / "q0.npz", q0)
    q_back = ekv.read_initial_charges(tmp_path / "q0.npz", cc2)
    assert isinstance(q_back, ekv.Parameter) and q_back.base_shape == (cc.n_free,) and np.array_equal(q_back, q0)
    small, *_ = random_circuit(rng, n_free=1)
    with pytest.raises(ValueError, match="free nodes"):
        ekv.read_initial_charges(tmp_path / "q0.npz", small)
    # save items: rebuilt on the reading circuit
    items = saves([0.5, 1.0], [out, mid]) + [ekv.SegmentEnergySaveGroup([srcs[0]])]
    ekv.write_save_items(tmp_path / "items.json", items, cc)
    groups = ekv.read_save_items(tmp_path / "items.json", cc2)
    assert [type(g) for g in groups] == [type(g) for g in items]
    assert groups[0].nodes == (cc2.free_nodes[cc.free_node_mapping[out]], cc2.free_nodes[cc.free_node_mapping[mid]])
    assert groups[2].sources == (cc2.sources[0],) and np.array_equal(groups[1].times, [0.5, 1.0])
    # solver: stands alone; an unlimited max_dt is null in the file
    for solver in (ekv.SolverSpec(), ekv.SolverSpec(solver="dopri5", rtol=1e-4, atol=1e-7, max_dt=0.5, dtype=np.float32)):
        ekv.write_solver(tmp_path / "solver.json", solver)
        assert ekv.read_solver(tmp_path / "solver.json") == solver
    ekv.write_solver(tmp_path / "solver.json", ekv.SolverSpec())
    assert json.load(open(tmp_path / "solver.json"))["max_dt"] is None
    # every file carries its own format, and a file of another kind is refused
    with pytest.raises(ValueError, match="unsupported format 'project_ekv/solver/1'"):
        ekv.read_save_items(tmp_path / "solver.json", cc)
    with pytest.raises(ValueError, match="unsupported format 'project_ekv/initial_charges/1'"):
        ekv.read_inputs(tmp_path / "q0.npz", cc)
    d = json.load(open(tmp_path / "solver.json"))
    json.dump(dict(d, tolerance=1.0), open(tmp_path / "bad.json", "w"))
    with pytest.raises(ValueError, match="unknown solver settings"):
        ekv.read_solver(tmp_path / "bad.json")


def test_E3_simulation_from_files_equals_in_memory(rng, tmp_path):
    cc, srcs, out, mid = nand_like(rng, batch_scale=(3,), batch_cap=(2, 1))
    inputs = ekv.InputSchedule([0.0, 5.0], {srcs[0]: P(3.5), srcs[1]: P(0.0),
                                            srcs[2]: P(np.array([0.0, 3.5]).reshape(2, 1, 1))})
    q0 = ekv.voltages_to_charges(cc, inputs.segment(0), {out: P(0.0), mid: P(0.0)})
    items, solver = saves([0.0, 2.5, 5.0], [out]), ekv.SolverSpec(rtol=1e-8, atol=1e-11)
    cc2, q02, inputs2, items2, solver2 = through_files(tmp_path, cc, q0, inputs, items, solver)
    same_packed(cc, cc2)
    assert solver2 == solver and np.array_equal(q02, q0) and np.array_equal(inputs2.times, inputs.times)
    assert [type(g) for g in items2] == [ekv.VoltageSaveGroup, ekv.ChargeSaveGroup]
    assert items2[0].nodes[0] is cc2.free_nodes[cc.free_node_mapping[out]]    # rebuilt on the loaded circuit
    direct = ekv.simulate(cc, q0, inputs, items, solver)
    loaded = ekv.simulate(cc2, q02, inputs2, items2, solver2)
    assert direct.batch_shape == loaded.batch_shape == (2, 2, 3)
    assert np.array_equal(charges_of(direct), charges_of(loaded)) and np.array_equal(volts_of(direct), volts_of(loaded))
    assert np.array_equal(direct.final_charges, loaded.final_charges)
    ekv.write_result(tmp_path / "results.npz", loaded)
    res = ekv.read_result(tmp_path / "results.npz", items2)
    assert res.batch_shape == (2, 2, 3)
    assert np.array_equal(charges_of(res), charges_of(direct)) and np.array_equal(res.status, direct.status)


def test_E4_malformed_circuits(rng, tmp_path):
    cc, *_ = nand_like(rng)
    d, arrays = ekv.topology_to_dict(cc), ekv.parameters_to_arrays(cc)
    fit = lambda topology: dict(arrays, topology=np.array(ekv.topology_fingerprint(topology)))   # parameters made for it
    with pytest.raises(ValueError, match="topology format"):
        ekv.circuit_from_parts(dict(d, format="something/else"), arrays)
    with pytest.raises(ValueError, match="parameters format"):
        ekv.circuit_from_parts(d, dict(arrays, format=np.array("x")))
    # parameters for another topology, even one with the same counts, are refused
    other = json.loads(json.dumps(d))
    other["transistors"][0]["g"], other["transistors"][0]["b"] = other["transistors"][0]["b"], other["transistors"][0]["g"]
    with pytest.raises(ValueError, match="different topology"):
        ekv.circuit_from_parts(other, arrays)
    ekv.circuit_from_parts(other, fit(other))                                      # with its own parameters it loads
    bad = json.loads(json.dumps(d))
    bad["transistors"][0]["s"] = 99
    with pytest.raises(ValueError, match="out of range"):
        ekv.circuit_from_parts(bad, fit(bad))
    bad = json.loads(json.dumps(d))
    bad["transistors"][0]["type"] = "jfet"
    with pytest.raises(ValueError, match="unknown type"):
        ekv.circuit_from_parts(bad, fit(bad))
    # a component without a value, or with two
    with pytest.raises(ValueError, match="no scale for component"):
        ekv.circuit_from_parts(d, dict(arrays, **{"scale:0:index": arrays["scale:0:index"][:-1],
                                                  "scale:0:values": arrays["scale:0:values"][..., :-1]}))
    two = dict(arrays, **{"n:0:index": np.zeros_like(arrays["n:0:index"])})
    with pytest.raises(ValueError, match="given twice"):
        ekv.circuit_from_parts(d, two)
    # a regulated node listed before a free node is not the compiled ordering
    bad = {"format": d["format"], "nodes": ["a", "b"], "n_free": 1, "sources": [{"nodes": [0]}], "transistors": [],
           "capacitors": [{"a": 0, "b": 1}]}
    one_cap = {"format": arrays["format"], "scale:groups": np.array(0), "n:groups": np.array(0),
               "capacitance:groups": np.array(1), "capacitance:0:index": np.array([0]),
               "capacitance:0:values": np.array([1.0])}
    with pytest.raises(ValueError, match="ordering"):
        ekv.circuit_from_parts(bad, fit_to(bad, one_cap))
    bad["n_free"] = 2
    with pytest.raises(ValueError, match="free nodes"):
        ekv.circuit_from_parts(bad, fit_to(bad, one_cap))


def fit_to(topology, arrays):
    return dict(arrays, topology=np.array(ekv.topology_fingerprint(topology)))


def test_parameter_base_shape_validation():
    p = ekv.Parameter(np.zeros((4, 2, 3)), (3,))
    assert p.base_shape == (3,) and p.batch_shape == (4, 2)
    with pytest.raises(ValueError, match="base_shape"):
        ekv.Parameter(np.zeros((4, 2)), (3,))
    with pytest.raises(ValueError, match="base_shape"):
        ekv.Parameter(1.0, (1,))
    assert isinstance(p[0], np.ndarray) and not isinstance(p[0], ekv.Parameter)   # indexing drops Parameter-ness
    assert np.shares_memory(p[0], p)                                              # ... and still gives a view
    for x, scalar in [(p[0, 0, 0], np.zeros((4, 2, 3))[0, 0, 0]), (ekv.Parameter(2.5)[()], np.array(2.5)[()])]:
        assert type(x) is type(scalar) is np.float64                              # a single element is a scalar, as for ndarray
    assert not isinstance(p * 2, ekv.Parameter)
    import pickle
    q = pickle.loads(pickle.dumps(p))
    assert isinstance(q, ekv.Parameter) and q.base_shape == (3,)
    # views NumPy makes on its own carry no base shape
    assert p.reshape(-1).base_shape == () and p.T.base_shape == ()
    # a tampered pickle is rejected
    state = p.__reduce__()
    bad = (state[0], state[1], state[2][:-1] + ((5,),))
    with pytest.raises(ValueError, match="base_shape"):
        obj = state[0](*state[1]); obj.__setstate__(bad[2])
    g, f = ekv.Node(), ekv.Node()
    cc = ekv.CompiledCircuit([ekv.VoltageSource([g]), ekv.Capacitor([f, g], P(1.0))])
    with pytest.raises(ValueError, match="initial_charges"):
        ekv.simulate(cc, P(np.zeros(2), (2,)), ekv.InputSchedule([0.0, 1.0], {cc.sources[0]: P(0.0)}), saves([], [f]),
                     ekv.SolverSpec())
    with pytest.raises(TypeError, match="initial_charges must be a Parameter"):
        ekv.simulate(cc, np.zeros(1), ekv.InputSchedule([0.0, 1.0], {cc.sources[0]: P(0.0)}), saves([], [f]),
                     ekv.SolverSpec())
    with pytest.raises(ValueError, match="one value per segment"):
        ekv.simulate(cc, P(np.zeros(1), (1,)),
                     ekv.InputSchedule([0.0, 1.0], {cc.sources[0]: ekv.Parameter(np.zeros(3), (3,))}), saves([], [f]),
                     ekv.SolverSpec())
