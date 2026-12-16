"""Save items (`save_items`): a list of `SaveGroup`s, each one recording, read as `result[group]`.

Snapshot groups (voltages, charges) are served from the dense output after
each accepted step and never touch the integrator, so the trajectory and the
step sequence are the same whatever snapshots are recorded; the tests here
check that bit for bit. Integral groups (delivered charge and energy) are
tested in test_source_energy.py.
"""

import copy
import json

import numpy as np
import pytest

import project_ekv as ekv
from project_ekv import Parameter as P
from project_ekv import _core
from project_ekv.save import SAVE_GROUP_KINDS

from conftest import through_files

V, Q = ekv.VoltageSaveGroup, ekv.ChargeSaveGroup


def chain(n_stages, vdd=3.0):
    power, ground, inp = ekv.Node("p"), ekv.Node("g"), ekv.Node("in")
    nodes = [ekv.Node(f"s{i}") for i in range(n_stages)]
    comps, prev = [], inp
    for i, out in enumerate(nodes):
        comps += [ekv.PMOS(power, out, prev, power, scale=P(0.7)), ekv.NMOS(ground, out, prev, ground),
                  ekv.Capacitor([out, ground], P(1.0)), ekv.Capacitor([out, inp], P(0.2))]
        if i > 0:
            comps.append(ekv.Capacitor([out, nodes[i - 1]], P(0.1)))
        prev = out
    vdd_s, vss_s, vin_s = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([comps, vdd_s, vss_s, vin_s])
    srcs = {vdd_s: P(vdd), vss_s: P(0.0), vin_s: P(np.array([vdd, 0.0, vdd]), (3,))}
    q0 = ekv.voltages_to_charges(cc, {vdd_s: P(vdd), vss_s: P(0.0), vin_s: P(0.0)},
                                 {n: P(vdd if i % 2 == 0 else 0.0) for i, n in enumerate(nodes)})
    return cc, srcs, q0, nodes, (vdd_s, vss_s, vin_s)


TIMES = [0.0, 4.0, 9.0, 15.0]
STATS = ("final_charges", "steps", "rejected", "rhs_calls", "t_reached")


@pytest.mark.parametrize("solver,dtype", [("dopri5", np.float64), ("rodas4", np.float64), ("rodas4", np.float32)])
def test_snapshot_items_are_independent(solver, dtype):
    """A dense item is bit-identical with and without sparse items of many
    nodes at few times next to it (with an energy item present, so the
    integral states take part), and the sparse items equal the dense one at
    the shared times to the last bit."""
    cc, srcs, q0, nodes, (vdd_s, _, _) = chain(6)
    dense_ts = np.linspace(0, 15, 3001)
    sparse_ts = dense_ts[::600]                      # 0, 3, 6, 9, 12, 15: includes the boundary 9 and the end
    kw = dict(solver=solver, dtype=dtype, rtol=1e-6 if dtype == np.float64 else 1e-4)
    v, q, e = V(dense_ts, nodes[:2]), Q(dense_ts, nodes[:2]), ekv.EnergySaveGroup(dense_ts, [vdd_s])
    levels, mid_v, mid_q = V(sparse_ts, nodes), V([7.0, 7.5], nodes[2:4]), Q([7.0, 7.5], nodes[2:4])
    alone = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [v, q, e], ekv.SolverSpec(**kw))
    both = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [v, q, e, levels, mid_v, mid_q], ekv.SolverSpec(**kw))
    assert alone.ok and both.ok and list(both.saved) == [v, q, e, levels, mid_v, mid_q]
    for g in (v, q, e):
        assert np.array_equal(alone[g], both[g]), g
    for name in STATS:
        assert np.array_equal(getattr(alone, name), getattr(both, name)), name
    lv = both[levels]
    assert lv.shape == (6, 6) and lv.dtype == dtype and lv.flags.writeable
    assert np.array_equal(lv[:, :2], alone[v][::600])
    v2, q2 = V([7.0, 7.5], nodes[2:4]), Q([7.0, 7.5], nodes[2:4])
    full = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [v2, q2, e], ekv.SolverSpec(**kw))
    assert np.array_equal(both[mid_v], full[v2]) and np.array_equal(both[mid_q], full[q2])
    # removing the dense items changes nothing in the sparse one
    only = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [e, levels], ekv.SolverSpec(**kw))
    assert np.array_equal(only[levels], lv) and np.array_equal(only.steps, both.steps)


def test_item_semantics_boundary_failure_and_shapes():
    cc, srcs, q0, nodes, (vdd_s, vss_s, vin_s) = chain(2)
    # a save time on a boundary belongs to the segment that starts there: post-switch voltage, same charge
    v, q = V([9.0], nodes), Q([9.0], nodes)
    r = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [v, q], ekv.SolverSpec())
    two = {vdd_s: P(3.0), vss_s: P(0.0), vin_s: P(np.array([3.0, 0.0]), (2,))}
    before = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES[:3], two), [v, q], ekv.SolverSpec())      # the same groups in another run
    assert r.ok and before.ok
    assert np.array_equal(before[q], r[q]) and not np.allclose(before[v], r[v])
    # a failed simulation leaves its rows untouched (zero); the neighbours are complete
    qn = np.zeros((3, cc.n_free))
    qn[1] = np.nan
    g = V([1.0, 14.0], nodes)
    f = ekv.simulate(cc, P(qn, (cc.n_free,)), ekv.InputSchedule(TIMES, srcs), [g], ekv.SolverSpec())
    assert f.status.tolist() == [0, int(_core.Status.non_finite), 0] and f.t_reached[1] == 0.0
    assert np.all(f[g][1] == 0) and np.all(f[g][[0, 2]] != 0)
    # shapes: no times, no nodes, every kind at once
    items = [V([], nodes), Q([1.0], []), ekv.EnergySaveGroup([1.0, 2.0], [vdd_s, vin_s]),
             ekv.SourceChargeSaveGroup([], [vdd_s]), ekv.SegmentEnergySaveGroup([vss_s]),
             ekv.SegmentSourceChargeSaveGroup([])]
    e = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), items, ekv.SolverSpec())
    assert [e[g].shape for g in items] == [(0, 2), (1, 0), (2, 2), (0, 1), (3, 1), (3, 0)]
    assert [g.output_shape(3) for g in items] == [e[g].shape for g in items]


def test_item_validation():
    cc, srcs, q0, nodes, (vdd_s, vss_s, vin_s) = chain(2)
    run = lambda *items: ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), list(items), ekv.SolverSpec())
    with pytest.raises(ValueError, match="times of VoltageSaveGroup must be sorted"):
        V([2.0, 1.0], nodes)
    with pytest.raises(ValueError, match="one-dimensional"):
        Q([[1.0]], nodes)
    with pytest.raises(ValueError, match="finite"):
        ekv.EnergySaveGroup([np.nan], [vdd_s])
    with pytest.raises(TypeError, match="sequence of Nodes"):
        V([1.0], nodes[0])
    with pytest.raises(TypeError, match="contain Nodes"):
        V([1.0], [vdd_s])
    with pytest.raises(TypeError, match="abstract"):
        ekv.SaveGroup()
    with pytest.raises(ValueError, match="within"):
        run(V([16.0], nodes))
    with pytest.raises(ValueError, match="within"):
        run(ekv.SourceChargeSaveGroup([-1.0], [vdd_s]))
    with pytest.raises(ValueError, match="regulated"):
        run(V([1.0], [cc.regulated_nodes[0]]))
    with pytest.raises(ValueError, match="not part"):
        run(Q([1.0], [ekv.Node()]))
    with pytest.raises(TypeError, match=r"save_items\[1\] must be a SaveGroup"):
        run(V([1.0], nodes), ([1.0], nodes))
    g = V([1, 2], nodes)
    with pytest.raises(ValueError, match="listed twice"):
        run(g, Q([1.0], nodes), g)
    # items are frozen, and their inputs are normalized: times to a float array, nodes and sources to tuples
    assert g.times.dtype == np.float64 and g.nodes == tuple(nodes)
    with pytest.raises(AttributeError):
        g.times = [3.0]
    # groups are keys by identity: an equal-looking group is a separate recording, and indexing needs the object
    twin = V([1, 2], nodes)
    r = run(g, twin)
    assert g != twin and len(r.saved) == 2 and np.array_equal(r[g], r[twin])
    with pytest.raises(KeyError, match="matched by identity"):
        r[V([1, 2], nodes)]


def test_sparse_item_costs_its_own_size_only():
    """56 nodes at 40 times next to 2 nodes at 108,000 times."""
    cc, srcs, q0, nodes, _ = chain(56)
    assert cc.n_free == 56
    out, levels = V(np.linspace(0, 15, 108_000), nodes[-2:]), V(np.linspace(0, 15, 40), nodes)
    r = ekv.simulate(cc, q0, ekv.InputSchedule(TIMES, srcs), [out, levels], ekv.SolverSpec(rtol=1e-4, atol=1e-7))
    assert r.ok and list(r.saved) == [out, levels]
    assert r[out].nbytes == 108_000 * 2 * 8 and r[levels].nbytes == 40 * 56 * 8


def test_batched_items_equal_individual_runs(rng):
    power, ground, inp, out, mid = (ekv.Node(x) for x in ("p", "g", "in", "out", "mid"))
    scales = rng.uniform(0.3, 2.0, size=4)
    circ = [ekv.PMOS(power, mid, inp, power, scale=P(scales)), ekv.NMOS(ground, mid, inp, ground),
            ekv.PMOS(power, out, mid, power), ekv.NMOS(ground, out, mid, ground),
            ekv.Capacitor([mid, ground], P(1.0)), ekv.Capacitor([out, ground], P(1.0))]
    vdd, vss, vin = ekv.VoltageSource([power]), ekv.VoltageSource([ground]), ekv.VoltageSource([inp])
    cc = ekv.CompiledCircuit([circ, vdd, vss, vin])
    srcs = {vdd: P(3.0), vss: P(0.0), vin: P(np.array([0.0, 3.0]), (2,))}
    q0 = P(np.zeros(2), (2,))
    a, b = V([0.5, 2.0, 4.0], [out, mid]), Q(np.linspace(0, 4, 9), [mid])
    e, t = ekv.EnergySaveGroup([1.0, 3.0], [vdd]), ekv.SegmentSourceChargeSaveGroup([vdd, vss])
    items = [a, b, e, t]
    batch = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, 2.0, 4.0], srcs), items, ekv.SolverSpec(), n_threads=4)
    assert batch.ok and batch.batch_shape == (4,) and batch[a].shape == (4, 3, 2) and batch[t].shape == (4, 2, 2)
    for j in range(4):
        def pick(c, j=j):   # the j-th sample's strength, same component ordering as the batch
            if isinstance(c, ekv.Transistor) and c.scale.shape:
                c = copy.copy(c)
                c.scale = P(scales[j])
            return c
        single = ekv.CompiledCircuit(ekv.map_components(cc.components, pick))   # same nodes: same groups apply
        r = ekv.simulate(single, q0, ekv.InputSchedule([0.0, 2.0, 4.0], srcs), items, ekv.SolverSpec())
        for g in items:
            assert np.array_equal(r[g], batch[g][j]), g


def every_kind(nodes, sources):
    return [V([4.0, 9.0, 15.0], nodes), Q([1.0, 2.0], nodes[:1]), ekv.EnergySaveGroup([2.0, 9.0], sources),
            ekv.SourceChargeSaveGroup([3.0], sources[:1]), ekv.SegmentEnergySaveGroup(sources),
            ekv.SegmentSourceChargeSaveGroup(sources[::-1])]


def test_items_through_files(tmp_path):
    cc, srcs, q0, nodes, (vdd_s, vss_s, vin_s) = chain(3)
    inputs = ekv.InputSchedule(TIMES, {vdd_s: P(3.0), vss_s: P(0.0),
                                       vin_s: P(np.array([[3.0, 0.0, 3.0], [0.0, 3.0, 0.0]]), (3,))})
    items, solver = every_kind(nodes, [vdd_s, vin_s]), ekv.SolverSpec()
    assert {type(g) for g in items} == set(SAVE_GROUP_KINDS.values())
    ekv.write_save_items(tmp_path / "items.json", items, cc)
    d = json.load(open(tmp_path / "items.json"))
    assert d["save_items"][0] == {"kind": "voltage", "times": [4.0, 9.0, 15.0], "nodes": [cc.node_mapping[n] for n in nodes]}
    assert d["save_items"][-1] == {"kind": "segment_source_charge", "sources": [cc.source_mapping[vin_s], cc.source_mapping[vdd_s]]}
    again = ekv.read_save_items(tmp_path / "items.json", cc)
    assert [type(g) for g in again] == [type(g) for g in items]
    assert all(g.to_spec(cc) == h.to_spec(cc) for g, h in zip(again, items)) and not set(again) & set(items)
    cc2, q02, inputs2, items2, solver2 = through_files(tmp_path, cc, q0, inputs, items, solver)
    assert [g.to_spec(cc2) for g in items2] == d["save_items"]
    direct = ekv.simulate(cc, q0, inputs, items, solver)
    loaded = ekv.simulate(cc2, q02, inputs2, items2, solver2)            # keyed by the groups rebuilt on cc2
    assert direct.ok and loaded.batch_shape == (2,) and list(loaded.saved) == items2
    for g, g2 in zip(items, items2):
        assert np.array_equal(direct[g], loaded[g2]), g
    # results files hold arrays only; the run's groups give them meaning
    ekv.write_result(tmp_path / "res.npz", loaded)
    back = ekv.read_result(tmp_path / "res.npz", items2)
    assert list(back.saved) == items2 and back.batch_shape == (2,) and back.n_factorizations == loaded.n_factorizations
    for g in items2:
        assert np.array_equal(back[g], loaded[g]), g
    for name in STATS + ("status",):
        assert np.array_equal(getattr(back, name), getattr(loaded, name)), name
    mine = ekv.read_result(tmp_path / "res.npz", items)                 # or the session's own groups, same order
    assert np.array_equal(mine[items[2]], loaded[items2[2]])
    with pytest.raises(ValueError, match="kinds"):
        ekv.read_result(tmp_path / "res.npz", items[::-1])
    with pytest.raises(ValueError, match="kinds"):
        ekv.read_result(tmp_path / "res.npz", items[:-1])
    with pytest.raises(ValueError, match="shape"):
        ekv.read_result(tmp_path / "res.npz", [V([4.0, 9.0], nodes)] + items[1:])
    with pytest.raises(ValueError, match="shape"):
        ekv.read_result(tmp_path / "res.npz", items[:-1] + [ekv.SegmentSourceChargeSaveGroup([vdd_s])])
    # an empty recording still writes and reads
    plain = ekv.simulate(cc, q0, inputs, [], solver)
    ekv.write_result(tmp_path / "plain.npz", plain)
    assert ekv.read_result(tmp_path / "plain.npz", []).saved == {}


def test_save_items_file_errors(tmp_path):
    cc, srcs, q0, nodes, (vdd_s, vss_s, vin_s) = chain(2)

    def load(*items):
        json.dump({"format": "project_ekv/save_items/1", "save_items": list(items)}, open(tmp_path / "s.json", "w"))
        return ekv.read_save_items(tmp_path / "s.json", cc)

    with pytest.raises(ValueError, match="unknown save item kind 'nodes'"):
        load({"kind": "nodes", "times": [], "nodes": []})
    with pytest.raises(ValueError, match="fields"):
        load({"kind": "voltage", "times": []})
    with pytest.raises(ValueError, match="fields"):
        load({"kind": "segment_energy", "sources": [0], "times": [1.0]})
    with pytest.raises(ValueError, match="node index 99 out of range"):
        load({"kind": "charge", "times": [1.0], "nodes": [99]})
    with pytest.raises(ValueError, match="source index -1 out of range"):
        load({"kind": "energy", "times": [1.0], "sources": [-1]})
    json.dump({"format": "project_ekv/save_items/1", "save_items": {"a": {}}}, open(tmp_path / "s.json", "w"))
    with pytest.raises(ValueError, match="must be a list"):
        ekv.read_save_items(tmp_path / "s.json", cc)
    with pytest.raises(TypeError, match="list of SaveGroups"):
        ekv.write_save_items(tmp_path / "w.json", {"a": V([1.0], nodes)}, cc)
    with pytest.raises(ValueError, match="not part of this circuit"):
        ekv.write_save_items(tmp_path / "w.json", [V([1.0], [ekv.Node()])], cc)
    with pytest.raises(ValueError, match="not a voltage source"):
        ekv.write_save_items(tmp_path / "w.json", [ekv.SegmentEnergySaveGroup([ekv.VoltageSource([ekv.Node()])])], cc)
    # files of the first run-directory format (sim.json, results without a format) are refused
    json.dump({"format": "project_ekv/sim/1", "times": [0.0, 1.0], "save_times": [1.0], "save_nodes": [0]},
              open(tmp_path / "sim.json", "w"))
    with pytest.raises(ValueError, match="unsupported format 'project_ekv/sim/1'"):
        ekv.read_save_items(tmp_path / "sim.json", cc)
    np.savez(tmp_path / "old.npz", final_charges=np.zeros((1, 2)), status=np.zeros(1, np.int32))
    with pytest.raises(ValueError, match="unsupported format None"):
        ekv.read_result(tmp_path / "old.npz", [])
