"""Files for each part of a simulation.

Every object a simulation takes has its own file and format, so each can be
written, inspected and reused on its own (one solver file for a whole study,
one inputs file for several circuits):

    circuit.json          the topology: nodes, sources, components and their connections; no values
    parameters.npz        every component's parameter values, bound to the topology
    initial_charges.npz   the initial charge state
    inputs.npz            the input schedule: segment boundaries and source voltages
    save_items.json       the save groups
    solver.json           the solver settings
    results.npz           what `simulate` returned (arrays only)

A circuit is two files: its topology (JSON, human-readable, no numbers but
indices) and its parameters (npz: every transistor's `scale` and `n` and
every capacitor's `capacitance`, each with its own shape, so a scalar stays a
scalar and nothing is broadcast). The parameters file carries the topology's
fingerprint, a hash of its JSON, and is refused for any other topology; one
topology can serve many parameter sets.

Files that refer to the circuit (nodes and sources as indices into its
compiled orderings, or a charge vector of its length) are read back with the
circuit: `read_inputs(path, cc)`. A result file is read with the save groups
it was run with: `read_result(path, save_items)`. Node and component indices
refer to the compiled orderings, so a round trip reproduces identical packed
arrays.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .compiled import CompiledCircuit
from .components import NMOS, PMOS, Capacitor
from .inputs import InputSchedule
from .primitives import Node, VoltageSource
from .parameter import Parameter
from .save import SaveGroup, check_save_items, save_group_from_spec
from .simulate import Result
from .solver import SolverSpec

TOPOLOGY_FORMAT = "project_ekv/topology/1"
PARAMETERS_FORMAT = "project_ekv/parameters/1"
INITIAL_CHARGES_FORMAT = "project_ekv/initial_charges/1"
INPUTS_FORMAT = "project_ekv/inputs/1"
SAVE_ITEMS_FORMAT = "project_ekv/save_items/1"
SOLVER_FORMAT = "project_ekv/solver/1"
RESULT_FORMAT = "project_ekv/result/2"
# parameter kind -> the components that carry it, in compiled order
PARAMETER_KINDS = (("scale", "transistors"), ("n", "transistors"), ("capacitance", "capacitors"))


def _load_npz(path: str, fmt: str) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    if "format" not in d or str(d["format"]) != fmt:
        found = str(d["format"]) if "format" in d else None
        raise ValueError(f"{path}: unsupported format {found!r} (expected {fmt!r})")
    return d


def _load_json(path: str, fmt: str) -> Dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict) or d.get("format") != fmt:
        found = d.get("format") if isinstance(d, dict) else None
        raise ValueError(f"{path}: unsupported format {found!r} (expected {fmt!r})")
    return d


# ------------------------------------------------------------------ circuit: topology
def topology_to_dict(cc: CompiledCircuit) -> Dict[str, Any]:
    """The topology of a compiled circuit, JSON-ready (the `circuit.json` format).

    Nodes are listed in compiled order (free nodes first) by name, and
    everything else refers to them by position: each source's nodes, each
    transistor's type and terminals, each capacitor's two nodes, components in
    compiled order. No parameter values: those are `parameters_to_arrays`.

    Args:
        cc: The compiled circuit.

    Returns:
        A dict with keys `format`, `nodes`, `n_free`, `sources`,
        `transistors` and `capacitors`.
    """
    idx = cc.node_mapping
    return {
        "format": TOPOLOGY_FORMAT,
        "nodes": [n.name for n in cc.free_nodes + cc.regulated_nodes],
        "n_free": cc.n_free,
        "sources": [{"nodes": [idx[n] for n in s.connected_nodes]} for s in cc.sources],
        "transistors": [{"type": "nmos" if t.polarity == 1 else "pmos", "s": idx[t.source_node],
                         "d": idx[t.drain_node], "g": idx[t.gate_node], "b": idx[t.body_node]}
                        for t in cc.transistors],
        "capacitors": [{"a": idx[c.connected_nodes[0]], "b": idx[c.connected_nodes[1]]} for c in cc.capacitors],
    }


def topology_fingerprint(topology: Mapping[str, Any]) -> str:
    """A hash identifying a topology: SHA-256 of its JSON with sorted keys and no whitespace.

    Two circuits with the same nodes (and names), sources and connections
    share it, whatever their parameter values.

    Args:
        topology: As produced by `topology_to_dict`, or read from `circuit.json`.

    Returns:
        The hex digest.
    """
    text = json.dumps(dict(topology), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------ circuit: parameters
def parameters_to_arrays(cc: CompiledCircuit) -> Dict[str, np.ndarray]:
    """Every component's parameter values, npz-ready (the `parameters.npz` format).

    Each kind (`scale` and `n` of the transistors, `capacitance` of the
    capacitors) is stored as groups of components whose values have the same
    shape: `<kind>:<g>:index` holds the components' positions in compiled
    order and `<kind>:<g>:values` their values stacked on the last axis,
    `shape + (len(index),)`. A scalar stays a scalar and a batched value keeps
    its own batch shape: nothing is broadcast, so a circuit where a few
    transistors vary stores those few arrays and one array of nominal values.
    `topology` holds the fingerprint of the circuit's topology.

    Args:
        cc: The compiled circuit.

    Returns:
        `{name: array}`, ready for `np.savez`.
    """
    arrays: Dict[str, np.ndarray] = {"format": np.array(PARAMETERS_FORMAT),
                                     "topology": np.array(topology_fingerprint(topology_to_dict(cc)))}
    for kind, owners in PARAMETER_KINDS:
        groups: Dict[Tuple[int, ...], List[int]] = {}
        values = [getattr(c, kind) for c in getattr(cc, owners)]
        for k, v in enumerate(values):
            groups.setdefault(np.shape(v), []).append(k)
        arrays[f"{kind}:groups"] = np.array(len(groups))
        for g, index in enumerate(groups.values()):
            arrays[f"{kind}:{g}:index"] = np.array(index, dtype=np.int64)
            arrays[f"{kind}:{g}:values"] = np.stack([np.asarray(values[k], dtype=np.float64) for k in index], axis=-1)
    return arrays


def _parameter_values(parameters: Mapping[str, np.ndarray], kind: str, count: int) -> List[Parameter]:
    """One Parameter per component of `kind` (count of them), from the groups of `parameters_to_arrays`."""
    out: List[Any] = [None] * count
    if f"{kind}:groups" not in parameters:
        raise ValueError(f"parameters hold no {kind!r} values")
    for g in range(int(parameters[f"{kind}:groups"])):
        index, values = parameters[f"{kind}:{g}:index"], np.asarray(parameters[f"{kind}:{g}:values"], dtype=np.float64)
        if index.ndim != 1 or values.shape[-1:] != index.shape:
            raise ValueError(f"{kind} group {g}: values of shape {values.shape} for {index.size} components")
        for j, k in enumerate(index.tolist()):
            if not 0 <= k < count or out[k] is not None:
                raise ValueError(f"{kind} group {g}: component index {k} out of range or given twice")
            out[k] = Parameter(values[..., j])
    missing = [k for k, v in enumerate(out) if v is None]
    if missing:
        raise ValueError(f"parameters give no {kind} for component {missing[0]} (of {count})")
    return out


def circuit_from_parts(topology: Mapping[str, Any], parameters: Mapping[str, np.ndarray]) -> CompiledCircuit:
    """Rebuild a compiled circuit from its topology and its parameters.

    A round trip through `topology_to_dict` and `parameters_to_arrays`
    reproduces every component's Parameter (shape and values) and identical
    packed arrays.

    Args:
        topology: As produced by `topology_to_dict`.
        parameters: As produced by `parameters_to_arrays`, for this topology.

    Returns:
        The compiled circuit, with fresh Node and component objects.

    Raises:
        ValueError: If a format is unknown, the parameters belong to another
            topology (fingerprint), an index is out of range, a component has
            no value or two, or the node order is not the compiled order.
    """
    if topology.get("format") != TOPOLOGY_FORMAT:
        raise ValueError(f"unsupported topology format {topology.get('format')!r} (expected {TOPOLOGY_FORMAT!r})")
    fmt = str(parameters["format"]) if "format" in parameters else None
    if fmt != PARAMETERS_FORMAT:
        raise ValueError(f"unsupported parameters format {fmt!r} (expected {PARAMETERS_FORMAT!r})")
    if "topology" not in parameters or str(parameters["topology"]) != topology_fingerprint(topology):
        raise ValueError("the parameters belong to a different topology (fingerprint mismatch)")
    names = topology["nodes"]
    nodes = [Node(name) for name in names]
    n_all = len(nodes)

    def node(i: Any, what: str) -> Node:
        if not isinstance(i, int) or i < 0 or i >= n_all:
            raise ValueError(f"{what}: node index {i!r} out of range")
        return nodes[i]

    entries = {"transistors": topology["transistors"], "capacitors": topology["capacitors"]}
    values = {kind: _parameter_values(parameters, kind, len(entries[owners])) for kind, owners in PARAMETER_KINDS}
    sources = [VoltageSource([node(i, "source") for i in s["nodes"]]) for s in topology["sources"]]
    # components are created in file order, which is the compiled order
    transistors = []
    for k, t in enumerate(topology["transistors"]):
        cls = {"nmos": NMOS, "pmos": PMOS}.get(t["type"])
        if cls is None:
            raise ValueError(f"transistor {k}: unknown type {t['type']!r}")
        transistors.append(cls(node(t["s"], "transistor"), node(t["d"], "transistor"), node(t["g"], "transistor"),
                               node(t["b"], "transistor"), n=values["n"][k], scale=values["scale"][k]))
    capacitors = [Capacitor([node(c["a"], "capacitor"), node(c["b"], "capacitor")], values["capacitance"][k])
                  for k, c in enumerate(topology["capacitors"])]
    cc = CompiledCircuit([sources, transistors, capacitors])
    if cc.n_free != topology["n_free"]:
        raise ValueError(f"circuit has {cc.n_free} free nodes but the topology says {topology['n_free']}")
    if [cc.node_mapping[n] for n in nodes] != list(range(n_all)):
        raise ValueError("node ordering in the topology is not the compiled ordering (free nodes must come first)")
    return cc


def write_circuit(topology_path: str, parameters_path: str, cc: CompiledCircuit) -> None:
    """Write a compiled circuit as its topology (JSON) and its parameters (npz).

    Writing another circuit of the same topology writes an identical topology
    file, so one topology file can serve many parameter files.

    Args:
        topology_path: Where to write `topology_to_dict(cc)` as JSON.
        parameters_path: Where to write `parameters_to_arrays(cc)` as npz.
        cc: The compiled circuit.
    """
    with open(topology_path, "w") as f:
        json.dump(topology_to_dict(cc), f, indent=1)
    np.savez(parameters_path, **parameters_to_arrays(cc))


def read_circuit(topology_path: str, parameters_path: str) -> CompiledCircuit:
    """Read a circuit written by `write_circuit`.

    Args:
        topology_path: The topology JSON.
        parameters_path: The parameters npz, written for this topology.

    Returns:
        The compiled circuit, with fresh Node and component objects.

    Raises:
        ValueError: As for `circuit_from_parts`.
    """
    with open(topology_path) as f:
        topology = json.load(f)
    with np.load(parameters_path) as z:
        parameters = {k: z[k] for k in z.files}
    return circuit_from_parts(topology, parameters)


# ---------------------------------------------------------------------- initial charges
def write_initial_charges(path: str, initial_charges: Parameter) -> None:
    """Write initial charges (a Parameter with base shape `(F,)`) to an npz file.

    Raises:
        TypeError: If `initial_charges` is not a Parameter.
        ValueError: If its base shape is not one-dimensional.
    """
    if not isinstance(initial_charges, Parameter):
        raise TypeError(f"initial_charges must be a Parameter, got {type(initial_charges).__name__}")
    if len(initial_charges.base_shape) != 1:
        raise ValueError(f"initial_charges must have base_shape (F,), got {initial_charges.base_shape}")
    np.savez(path, format=np.array(INITIAL_CHARGES_FORMAT), initial_charges=np.asarray(initial_charges))


def read_initial_charges(path: str, cc: CompiledCircuit) -> Parameter:
    """Read initial charges written by `write_initial_charges`, for circuit `cc`.

    Returns:
        A Parameter with base shape `(F,)`.

    Raises:
        ValueError: If the format is unknown or the charge vectors do not have
            the circuit's F entries.
    """
    q = _load_npz(path, INITIAL_CHARGES_FORMAT)["initial_charges"]
    if q.shape[-1:] != (cc.n_free,):
        raise ValueError(f"{path}: initial charges of shape {q.shape} do not fit a circuit with {cc.n_free} free nodes")
    return Parameter(q, (cc.n_free,))


# ---------------------------------------------------------------------- inputs
def write_inputs(path: str, inputs: InputSchedule, cc: CompiledCircuit) -> None:
    """Write an input schedule to an npz file.

    The file holds the boundaries (`times`) and, for each source, its
    voltages with their own batch shape (`value:<i>`, i the source's index
    in `cc.sources`), so nothing is broadcast on the way.

    Args:
        path: The npz file to write.
        inputs: The schedule.
        cc: The circuit whose sources the schedule drives (for the indices).

    Raises:
        ValueError: If a source of `inputs` is not a source of `cc`.
        TypeError: If `inputs` is not an InputSchedule.
    """
    if not isinstance(inputs, InputSchedule):
        raise TypeError(f"inputs must be an InputSchedule, got {type(inputs).__name__}")
    mapping = cc.source_mapping
    arrays = {"format": np.array(INPUTS_FORMAT), "times": inputs.times}
    indices, per_segment = [], []
    for src, v in inputs.values.items():
        if src not in mapping:
            raise ValueError(f"{src!r} is not a voltage source of this circuit")
        indices.append(mapping[src])
        per_segment.append(v.base_shape != ())
        arrays[f"value:{mapping[src]}"] = np.asarray(v)
    arrays["sources"] = np.array(indices, dtype=np.int64)
    arrays["per_segment"] = np.array(per_segment, dtype=bool)
    np.savez(path, **arrays)


def read_inputs(path: str, cc: CompiledCircuit) -> InputSchedule:
    """Read an input schedule written by `write_inputs`, keyed by the sources of `cc`.

    Raises:
        ValueError: If the format is unknown, a source index is out of range,
            or a value has the wrong shape.
    """
    d = _load_npz(path, INPUTS_FORMAT)
    K = d["times"].size - 1
    values = {}
    for i, per_segment in zip(d["sources"].tolist(), d["per_segment"].tolist()):
        if not 0 <= i < cc.n_sources:
            raise ValueError(f"{path}: source index {i} out of range for a circuit with {cc.n_sources} sources")
        values[cc.sources[i]] = Parameter(d[f"value:{i}"], (K,) if per_segment else ())
    return InputSchedule(d["times"], values)


# ---------------------------------------------------------------------- save items
def write_save_items(path: str, save_items: Sequence[SaveGroup], cc: CompiledCircuit) -> None:
    """Write save groups to a JSON file, nodes and sources as indices into `cc`.

    Each group is a JSON object with `"kind"` and that kind's fields, for
    example `{"kind": "voltage", "times": [0.0, 1.0], "nodes": [3]}` or
    `{"kind": "segment_energy", "sources": [0]}`.

    Raises:
        ValueError: If a saved node or source is not part of `cc`, or a group
            is listed twice.
        TypeError: If `save_items` is not a list of SaveGroups.
    """
    items = [g.to_spec(cc) for g in check_save_items(save_items)]
    with open(path, "w") as f:
        json.dump({"format": SAVE_ITEMS_FORMAT, "save_items": items}, f, indent=1)


def read_save_items(path: str, cc: CompiledCircuit) -> List[SaveGroup]:
    """Read save groups written by `write_save_items`, rebuilt on `cc`.

    The groups returned are new objects: they are the keys to the results of
    runs made with them (`result[group]`, `read_result(path, groups)`).

    Raises:
        ValueError: If the format is unknown, or a group has an unknown kind,
            wrong fields, or an index out of range.
    """
    items = _load_json(path, SAVE_ITEMS_FORMAT).get("save_items")
    if not isinstance(items, list):
        raise ValueError(f"{path}: save_items must be a list, got {type(items).__name__}")
    return [save_group_from_spec(cc, item) for item in items]


# ---------------------------------------------------------------------- solver
def write_solver(path: str, solver: SolverSpec) -> None:
    """Write solver settings to a JSON file (an unlimited `max_dt` is stored as null).

    Raises:
        TypeError: If `solver` is not a SolverSpec.
    """
    if not isinstance(solver, SolverSpec):
        raise TypeError(f"solver must be a SolverSpec, got {type(solver).__name__}")
    d = {f.name: getattr(solver, f.name) for f in fields(solver)}
    d["max_dt"] = None if np.isinf(solver.max_dt) else solver.max_dt
    with open(path, "w") as f:
        json.dump({"format": SOLVER_FORMAT, **d}, f, indent=1)


def read_solver(path: str) -> SolverSpec:
    """Read solver settings written by `write_solver`.

    Raises:
        ValueError: If the format is unknown, a field is unknown, or a setting
            is out of range.
    """
    d = {k: v for k, v in _load_json(path, SOLVER_FORMAT).items() if k != "format"}
    unknown = set(d) - {f.name for f in fields(SolverSpec)}
    if unknown:
        raise ValueError(f"{path}: unknown solver settings {sorted(unknown)}")
    if d.get("max_dt", 0.0) is None:
        d["max_dt"] = np.inf
    return SolverSpec(**d)


# ---------------------------------------------------------------------- results
RESULT_ARRAYS = ("final_charges", "status", "steps", "rejected", "rhs_calls", "t_reached")


def write_result(path: str, result: Result) -> None:
    """Write a Result to an npz file (the `results.npz` format).

    Only the arrays are stored: the recordings in the order of the run's save
    groups (`saved:0`, `saved:1`, ...) with each group's kind, so the file is
    read back together with the groups it was run with (`read_result`).

    Args:
        path: The npz file to write.
        result: The result.
    """
    arrays = {name: np.asarray(getattr(result, name)) for name in RESULT_ARRAYS}
    arrays["format"] = np.array(RESULT_FORMAT)
    arrays["batch_shape"] = np.array(result.batch_shape, dtype=np.int64)
    arrays["n_factorizations"] = np.array(result.n_factorizations, dtype=np.int64)
    arrays["saved_kinds"] = np.array([g.kind for g in result.saved], dtype=str)
    for i, a in enumerate(result.saved.values()):
        arrays[f"saved:{i}"] = a
    np.savez(path, **arrays)


def read_result(path: str, save_items: Sequence[SaveGroup]) -> Result:
    """Read a Result written by `write_result`.

    A results file holds arrays only; the save groups it was run with give
    them their meaning and are the keys of the returned Result: the list
    passed to `simulate`, or the groups `read_save_items` read back.

    Args:
        path: The npz file.
        save_items: The run's save groups, in the run's order.

    Returns:
        The Result, with `result[group]` for every group of `save_items` and
        `final_charges` as a Parameter with base shape `(F,)`.

    Raises:
        ValueError: If the file is not in the current results format, or
            `save_items` does not match what it holds (number, kinds, or
            shapes of the recordings).
        TypeError: If `save_items` is not a list of SaveGroups.
    """
    groups = check_save_items(save_items)
    d = _load_npz(path, RESULT_FORMAT)
    kinds = [str(k) for k in d["saved_kinds"]]
    if kinds != [g.kind for g in groups]:
        raise ValueError(f"{path} holds recordings of kinds {kinds}, but the save groups given are of kinds "
                         f"{[g.kind for g in groups]}")
    batch = tuple(int(x) for x in d["batch_shape"])
    saved = {}
    for i, g in enumerate(groups):
        a = d[f"saved:{i}"]
        tail = a.shape[len(batch):]
        n_segments = tail[0] if len(tail) == 2 else -1       # per-segment kinds: rows are the run's segments
        if tail != g.output_shape(n_segments):
            raise ValueError(f"{path}: recording {i} has shape {tail} after the batch axes, but {g!r} "
                             f"records {g.output_shape(n_segments)}")
        saved[g] = a
    final = d["final_charges"]
    return Result(saved=saved, final_charges=Parameter(final, (final.shape[-1],)), status=d["status"],
                  steps=d["steps"], rejected=d["rejected"], rhs_calls=d["rhs_calls"], t_reached=d["t_reached"],
                  batch_shape=batch, n_factorizations=int(d["n_factorizations"]))
