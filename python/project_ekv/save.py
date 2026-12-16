"""What a simulation records: the save groups passed to `simulate` as `save_items`.

Every save group is a `SaveGroup` subclass that says what to record and where;
the compiled core does the recording. A run takes a list of groups,
`save_items`, and its result maps each group object to one array whose
leading axes are the batch shape B: `result[group]`. Groups are matched by
identity, as nodes and sources are: index with the object you passed (for
groups read from a file, the objects `read_save_items` returned).

There are two categories:

* Snapshots (`VoltageSaveGroup`, `ChargeSaveGroup`): the state of chosen free
  nodes at chosen times, read from the integrator's dense output. They never
  affect the integration: adding one changes nothing else in the result.
* Integrals (`EnergySaveGroup`, `SourceChargeSaveGroup` and their per-segment
  totals `SegmentEnergySaveGroup`, `SegmentSourceChargeSaveGroup`): energy or
  charge delivered by voltage sources. They are integrated as extra states
  under the same error control as the charges, so a run that records any of
  them takes its own step sequence (all such groups of one run share it).
  Each segment's values include the switch that opens it: inputs step
  instantaneously, and the charge a step pushes through the capacitors is
  delivered at the source's voltage after the step.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Type

import numpy as np

from .compiled import CompiledCircuit
from .primitives import Node, VoltageSource

# Quantity codes of the compiled core (ekv::circuit::Quantity).
VOLTAGE, CHARGE, SOURCE_CHARGE, SOURCE_ENERGY = 0, 1, 2, 3


class Recorder(NamedTuple):
    """One save group resolved against a circuit, as the core takes it (internal)."""
    quantity: int               # VOLTAGE, CHARGE, SOURCE_CHARGE or SOURCE_ENERGY
    per_segment: bool           # rows are segments (read at each segment's end) instead of save times
    index: np.ndarray           # int32: free-node indices, or positions in the recorded-node list
    column_start: np.ndarray    # int64, n_columns + 1: column c sums index[column_start[c]:column_start[c+1]]
    times: Optional[np.ndarray]  # the save times (None when per_segment)
    shape: Tuple[int, ...]      # the output's shape after the batch axes


class RecordedNodes:
    """The regulated nodes whose delivered charge the core integrates, shared by every integral group of a run."""

    def __init__(self):
        self.nodes: List[int] = []
        self._slot: Dict[int, int] = {}

    def slot(self, node: int) -> int:
        """Position of regulated node `node` in the list, adding it if new."""
        if node not in self._slot:
            self._slot[node] = len(self.nodes)
            self.nodes.append(node)
        return self._slot[node]


class SaveGroup(abc.ABC):
    """Base class of everything a simulation can record.

    Pass a list of groups as the `save_items` of `simulate`; the recording
    of each is `result[group]`. Groups are
    independent: each has its own times, nodes or sources, and no group's
    grid constrains another's. Groups compare and hash by identity, so two
    groups built with the same arguments are two recordings. See the module
    docstring for the categories.

    Subclasses: `VoltageSaveGroup`, `ChargeSaveGroup`, `EnergySaveGroup`,
    `SourceChargeSaveGroup`, `SegmentEnergySaveGroup`,
    `SegmentSourceChargeSaveGroup`.

    A new kind of recording needs a recorder in the compiled core and a
    subclass here that validates its arguments (`__post_init__`), resolves
    them against a circuit (`recorder`), and converts to and from the JSON
    form of `save_items.json` (`to_spec`, `from_spec`, keyed by `kind`).
    """

    kind: ClassVar[str]

    @abc.abstractmethod
    def recorder(self, cc: CompiledCircuit, bounds: np.ndarray, dtype: np.dtype,
                 recorded: RecordedNodes) -> Recorder:
        """Resolve this group against a circuit and a run's segment boundaries (internal)."""

    @abc.abstractmethod
    def output_shape(self, n_segments: int) -> Tuple[int, ...]:
        """The shape of this group's recording after the batch axes, in a run of `n_segments` segments."""

    @abc.abstractmethod
    def to_spec(self, cc: CompiledCircuit) -> Dict[str, Any]:
        """This group as plain JSON data: `kind` plus its fields, nodes and sources as indices."""

    @classmethod
    @abc.abstractmethod
    def from_spec(cls, cc: CompiledCircuit, spec: Mapping[str, Any]) -> "SaveGroup":
        """Inverse of `to_spec`."""


# --------------------------------------------------------------------------- validation helpers
def _times_array(times: Any, what: str) -> np.ndarray:
    ts = np.asarray(times, dtype=np.float64)
    if ts.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional, got shape {ts.shape}")
    if not np.all(np.isfinite(ts)):
        raise ValueError(f"{what} must be finite")
    if np.any(np.diff(ts) < 0):
        raise ValueError(f"{what} must be sorted")
    return ts


def _run_times(ts: np.ndarray, bounds: np.ndarray, dtype: np.dtype, what: str) -> np.ndarray:
    ts = np.ascontiguousarray(ts, dtype=dtype)     # compared in the working precision, as the core sees them
    if ts.size and (ts[0] < bounds[0] or ts[-1] > bounds[-1]):
        raise ValueError(f"{what} must lie within [times[0], times[-1]] = [{bounds[0]}, {bounds[-1]}]")
    return ts


def _node_tuple(nodes: Any, what: str) -> Tuple[Node, ...]:
    if isinstance(nodes, (Node, str)) or not isinstance(nodes, Sequence):
        raise TypeError(f"{what} must be a sequence of Nodes, got {type(nodes).__name__}")
    for n in nodes:
        if not isinstance(n, Node):
            raise TypeError(f"{what} must contain Nodes, got {type(n).__name__}")
    return tuple(nodes)


def _source_tuple(sources: Any, what: str) -> Tuple[VoltageSource, ...]:
    if isinstance(sources, (VoltageSource, str)) or not isinstance(sources, Sequence):
        raise TypeError(f"{what} must be a sequence of VoltageSources, got {type(sources).__name__}")
    seen = set()
    for s in sources:
        if not isinstance(s, VoltageSource):
            raise TypeError(f"{what} must contain VoltageSources, got {type(s).__name__}")
        if s in seen:
            raise ValueError(f"{s!r} is listed twice in {what}")
        seen.add(s)
    return tuple(sources)


def _source_columns(cc: CompiledCircuit, sources: Sequence[VoltageSource],
                    recorded: RecordedNodes) -> Tuple[np.ndarray, np.ndarray]:
    """One column per source: the slots of every regulated node the source drives."""
    mapping = cc.source_mapping
    index, start = [], [0]
    for src in sources:
        if src not in mapping:
            raise ValueError(f"{src!r} is not a voltage source of this circuit")
        index += [recorded.slot(int(r)) for r in np.flatnonzero(cc.regulated_source == mapping[src])]
        start.append(len(index))
    return np.ascontiguousarray(index, dtype=np.int32), np.ascontiguousarray(start, dtype=np.int64)


def _check_spec(cls: type, spec: Mapping[str, Any], fields: Sequence[str]) -> None:
    if not isinstance(spec, Mapping):
        raise ValueError(f"a {cls.kind!r} save item must be a mapping, got {type(spec).__name__}")
    keys = set(spec) - {"kind"}
    if spec.get("kind") != cls.kind or keys != set(fields):
        raise ValueError(f"a {cls.kind!r} save item has kind {cls.kind!r} and the fields {sorted(fields)}, "
                         f"got {dict(spec)!r}")


def _indices(values: Any, n: int, what: str) -> List[int]:
    if not isinstance(values, Sequence) or isinstance(values, str):
        raise ValueError(f"{what} must be a list of indices")
    for i in values:
        if not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n:
            raise ValueError(f"{what} index {i!r} out of range")
    return list(values)


# --------------------------------------------------------------------------- snapshots
@dataclass(frozen=True, eq=False)
class _NodeSnapshot(SaveGroup):
    times: Any
    nodes: Sequence[Node]

    quantity: ClassVar[int]

    def __post_init__(self):
        object.__setattr__(self, "times", _times_array(self.times, f"times of {type(self).__name__}"))
        object.__setattr__(self, "nodes", _node_tuple(self.nodes, f"nodes of {type(self).__name__}"))

    def recorder(self, cc, bounds, dtype, recorded):
        ts = _run_times(self.times, bounds, dtype, f"times of {type(self).__name__}")
        idx = np.ascontiguousarray(cc.free_indices(self.nodes), dtype=np.int32)
        start = np.arange(idx.size + 1, dtype=np.int64)
        return Recorder(self.quantity, False, idx, start, ts, self.output_shape(bounds.size - 1))

    def output_shape(self, n_segments):
        return (self.times.size, len(self.nodes))

    def to_spec(self, cc):
        mapping = cc.node_mapping
        missing = [n for n in self.nodes if n not in mapping]
        if missing:
            raise ValueError(f"{missing[0]!r} is not part of this circuit")
        return {"kind": self.kind, "times": [float(t) for t in self.times], "nodes": [mapping[n] for n in self.nodes]}

    @classmethod
    def from_spec(cls, cc, spec):
        _check_spec(cls, spec, ("times", "nodes"))
        all_nodes = cc.free_nodes + cc.regulated_nodes
        return cls(spec["times"], [all_nodes[i] for i in _indices(spec["nodes"], len(all_nodes), "node")])


class VoltageSaveGroup(_NodeSnapshot):
    """Record the voltages of free nodes at chosen times.

    Recorded as `result[group]` of shape `B + (len(times), len(nodes))`.
    A save time on a segment boundary reports the voltages of the segment
    that starts there.

    Args:
        times: Sorted save times, within the run's `[times[0], times[-1]]`.
        nodes: Free nodes to record, in column order (regulated nodes are
            known: their voltages are the source values).
    """
    kind = "voltage"
    quantity = VOLTAGE


class ChargeSaveGroup(_NodeSnapshot):
    """Record the charges (the simulator's state) of free nodes at chosen times.

    Recorded as `result[group]` of shape `B + (len(times), len(nodes))`.
    The charges carry over segment boundaries unchanged.

    Args:
        times: Sorted save times, within the run's `[times[0], times[-1]]`.
        nodes: Free nodes to record, in column order.
    """
    kind = "charge"
    quantity = CHARGE


# --------------------------------------------------------------------------- integrals
@dataclass(frozen=True, eq=False)
class _SourceSeries(SaveGroup):
    times: Any
    sources: Sequence[VoltageSource]

    quantity: ClassVar[int]

    def __post_init__(self):
        object.__setattr__(self, "times", _times_array(self.times, f"times of {type(self).__name__}"))
        object.__setattr__(self, "sources", _source_tuple(self.sources, f"sources of {type(self).__name__}"))

    def recorder(self, cc, bounds, dtype, recorded):
        ts = _run_times(self.times, bounds, dtype, f"times of {type(self).__name__}")
        idx, start = _source_columns(cc, self.sources, recorded)
        return Recorder(self.quantity, False, idx, start, ts, self.output_shape(bounds.size - 1))

    def output_shape(self, n_segments):
        return (self.times.size, len(self.sources))

    def to_spec(self, cc):
        mapping = cc.source_mapping
        return {"kind": self.kind, "times": [float(t) for t in self.times],
                "sources": [mapping[s] if s in mapping else _foreign(s) for s in self.sources]}

    @classmethod
    def from_spec(cls, cc, spec):
        _check_spec(cls, spec, ("times", "sources"))
        return cls(spec["times"], [cc.sources[i] for i in _indices(spec["sources"], cc.n_sources, "source")])


@dataclass(frozen=True, eq=False)
class _SourceSegmentTotals(SaveGroup):
    sources: Sequence[VoltageSource]

    quantity: ClassVar[int]

    def __post_init__(self):
        object.__setattr__(self, "sources", _source_tuple(self.sources, f"sources of {type(self).__name__}"))

    def recorder(self, cc, bounds, dtype, recorded):
        idx, start = _source_columns(cc, self.sources, recorded)
        return Recorder(self.quantity, True, idx, start, None, self.output_shape(bounds.size - 1))

    def output_shape(self, n_segments):
        return (n_segments, len(self.sources))

    def to_spec(self, cc):
        mapping = cc.source_mapping
        return {"kind": self.kind, "sources": [mapping[s] if s in mapping else _foreign(s) for s in self.sources]}

    @classmethod
    def from_spec(cls, cc, spec):
        _check_spec(cls, spec, ("sources",))
        return cls([cc.sources[i] for i in _indices(spec["sources"], cc.n_sources, "source")])


def _foreign(src: VoltageSource):
    raise ValueError(f"{src!r} is not a voltage source of this circuit")


class EnergySaveGroup(_SourceSeries):
    """Record the energy each source delivered since the current segment began, at chosen times.

    "Since the segment began" means from just before the input switch that
    opens it, so the energy of the switch itself is included: the charge the
    source pushes through the capacitors when the regulated voltages step,
    times the source's voltage after the step. The value at a save time t in
    segment k is that switching energy plus everything the source delivered
    from `times[k]` to t; a save time exactly on a boundary reads the
    switching energy alone. The first segment opens with no switch, so its
    energy is counted from `times[0]`. For a source that does not step and
    has no capacitor to a node that moves when another source steps, the
    switching term is zero.

    Positive means the source supplied energy to the circuit. In units of
    C0 V_T^2, with C0 the capacitance unit and V_T the voltage unit (the
    library is dimensionless; see section 0 of examples/tutorial.ipynb). Recorded as `result[group]` of shape `B + (len(times), len(sources))`; a
    source's column sums every node it regulates.

    Recording adds states under error control, so the run takes its own step
    sequence (see the `project_ekv.save` module docstring).

    Args:
        times: Sorted save times, within the run's `[times[0], times[-1]]`.
        sources: Voltage sources of the circuit, each listed once, in column order.
    """
    kind = "energy"
    quantity = SOURCE_ENERGY


class SourceChargeSaveGroup(_SourceSeries):
    """Record the charge each source delivered since the current segment began, at chosen times.

    As `EnergySaveGroup`, for the charge: the charge the source pushed
    through the capacitors in the switch that opens the segment, plus the
    charge it delivered since (positive: the source pushed charge into the
    circuit), in units of C0 V_T. Over all sources the charges sum to zero.
    Recorded as
    `result[group]` of shape `B + (len(times), len(sources))`.

    Args:
        times: Sorted save times, within the run's `[times[0], times[-1]]`.
        sources: Voltage sources of the circuit, each listed once, in column order.
    """
    kind = "source_charge"
    quantity = SOURCE_CHARGE


class SegmentEnergySaveGroup(_SourceSegmentTotals):
    """Record the energy each source delivered over each whole segment.

    Row k is the switching energy of the input change that opens segment k
    (at `times[k]`; none for k = 0) plus everything the source delivered
    until `times[k + 1]`. It equals what an `EnergySaveGroup` reads just
    before `times[k + 1]`, and summed over the segments it is everything the
    source delivered during the run. See `EnergySaveGroup` for the switching
    energy. Positive means the source supplied energy. In units of C0 V_T^2
    (see `EnergySaveGroup`). Recorded
    as `result[group]` of shape `B + (K, len(sources))`; rows of segments a
    failed simulation did not complete stay zero. Adds states under error
    control, as `EnergySaveGroup` does.

    Args:
        sources: Voltage sources of the circuit, each listed once, in column order.
    """
    kind = "segment_energy"
    quantity = SOURCE_ENERGY


class SegmentSourceChargeSaveGroup(_SourceSegmentTotals):
    """Record the charge each source delivered over each whole segment.

    As `SegmentEnergySaveGroup`, for the charge: row k is the charge the
    source pushed through the capacitors in the switch that opens segment k,
    plus the charge it delivered until `times[k + 1]`. Recorded as
    `result[group]` of shape `B + (K, len(sources))`.

    Args:
        sources: Voltage sources of the circuit, each listed once, in column order.
    """
    kind = "segment_source_charge"
    quantity = SOURCE_CHARGE


SAVE_GROUP_KINDS: Dict[str, Type[SaveGroup]] = {cls.kind: cls for cls in (
    VoltageSaveGroup, ChargeSaveGroup, EnergySaveGroup, SourceChargeSaveGroup,
    SegmentEnergySaveGroup, SegmentSourceChargeSaveGroup)}


# --------------------------------------------------------------------------- planning a run
class RecordingPlan(NamedTuple):
    """Every recorder of a run plus the merged save-time list the core walks (internal)."""
    groups: List[SaveGroup]
    recorders: List[Recorder]
    recorded_nodes: np.ndarray   # int32 regulated-node indices whose delivered charge is integrated
    times: np.ndarray            # merged, sorted save times of every time-series recorder
    entry_recorder: np.ndarray   # int32, for each merged time: its recorder
    entry_row: np.ndarray        # int64, for each merged time: its row in that recorder


def check_save_items(save_items: Any) -> List[SaveGroup]:
    """`save_items` as a list: a sequence of SaveGroups, no object listed twice."""
    if isinstance(save_items, (SaveGroup, Mapping, str)) or not isinstance(save_items, Sequence):
        raise TypeError(f"save_items must be a list of SaveGroups, got {type(save_items).__name__}")
    seen = set()
    for i, g in enumerate(save_items):
        if not isinstance(g, SaveGroup):
            raise TypeError(f"save_items[{i}] must be a SaveGroup, got {type(g).__name__}")
        if g in seen:
            raise ValueError(f"save_items[{i}] is listed twice (the same object): {g!r}")
        seen.add(g)
    return list(save_items)


def plan_recording(cc: CompiledCircuit, save_items: Sequence[SaveGroup], bounds: np.ndarray,
                   dtype: np.dtype) -> RecordingPlan:
    """Validate `save_items` and resolve them against the circuit and segment boundaries."""
    groups = check_save_items(save_items)
    recorded = RecordedNodes()
    recorders = [g.recorder(cc, bounds, dtype, recorded) for g in groups]
    series = [(i, r) for i, r in enumerate(recorders) if not r.per_segment]
    times = np.concatenate([np.zeros(0, dtype=dtype)] + [r.times for _, r in series])
    which = np.concatenate([np.zeros(0, dtype=np.int32)] + [np.full(r.times.size, i, dtype=np.int32) for i, r in series])
    row = np.concatenate([np.zeros(0, dtype=np.int64)] + [np.arange(r.times.size, dtype=np.int64) for _, r in series])
    order = np.argsort(times, kind="stable")
    return RecordingPlan(groups, recorders, np.ascontiguousarray(recorded.nodes, dtype=np.int32),
                         np.ascontiguousarray(times[order], dtype=dtype), np.ascontiguousarray(which[order]),
                         np.ascontiguousarray(row[order]))


def save_group_from_spec(cc: CompiledCircuit, spec: Mapping[str, Any]) -> SaveGroup:
    """A save group from its JSON form (`SaveGroup.to_spec`), dispatched on `kind`."""
    kind = spec.get("kind") if isinstance(spec, Mapping) else None
    if kind not in SAVE_GROUP_KINDS:
        raise ValueError(f"unknown save item kind {kind!r}; known kinds: {sorted(SAVE_GROUP_KINDS)}")
    return SAVE_GROUP_KINDS[kind].from_spec(cc, spec)
