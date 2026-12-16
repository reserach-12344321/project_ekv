"""CompiledCircuit: a flat numerical representation of a circuit.

Compilation walks an arbitrary Python structure (lists, tuples, dicts, sets,
objects with attributes) collecting every component once, classifies nodes as
free or regulated, packs the topology into integer index arrays and the
parameters into batched float arrays, and checks that the free-node
capacitance matrix is positive definite. Every component is kept. A
capacitor between two regulated nodes does not enter the dynamics, but when
a source on one side steps, charge flows through it from one source to the
other, which the source recording measures. A transistor with both source and
drain regulated cannot move a free node, but it carries current between two
sources, which the source recording measures too.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .components import Capacitor, Transistor, components, scalar_param
from .parameter import Parameter
from .primitives import AbstractComponent, Node, VoltageSource

def pack_parameters(values: Sequence[Parameter], count: int, what: str, positive: bool = False,
                    nonnegative: bool = False) -> np.ndarray:
    """Stack `count` scalar-base-shape Parameters into a plain array of shape B + (count,).

    This is where component parameters are validated: components may be
    built or copied freely, and whatever ends up in them is checked here.
    """
    if len(values) != count:
        raise ValueError(f"expected {count} {what} values, got {len(values)}")
    if count == 0:
        return np.zeros((0,), dtype=np.float64)
    for v in values:
        if not isinstance(v, Parameter):
            raise TypeError(f"{what} must be a Parameter (got {type(v).__name__}); wrap it: Parameter(value)")
        if v.base_shape != ():
            raise ValueError(f"{what} must have base_shape (), got {v.base_shape}")
        if positive and not np.all(np.asarray(v) > 0):
            raise ValueError(f"{what} must be strictly positive")
        if nonnegative and not np.all(np.asarray(v) >= 0):
            raise ValueError(f"{what} must be non-negative")
    shapes = [np.shape(v) for v in values]
    try:
        batch = np.broadcast_shapes(*shapes)
    except ValueError as exc:
        raise ValueError(f"{what} batch shapes do not broadcast: {sorted(set(shapes))}") from exc
    out = np.empty(batch + (count,), dtype=np.float64)
    for i, v in enumerate(values):
        out[..., i] = np.asarray(v)
    return out


def _node_label(node: Node) -> str:
    return repr(node)


class CompiledCircuit:
    """A circuit compiled into a flat, validated, immutable numerical representation.

    Compilation collects every component in `circuit` once, classifies nodes
    as regulated (held by a VoltageSource) or free (everything else), packs
    the topology into index arrays and the parameters into batched arrays,
    and checks that the free-node capacitance matrix is positive definite.
    Nodes are ordered free nodes first, then regulated nodes, each in
    creation order; all node indices refer to this ordering.

    Each parameter kind is packed with only its own batch axes (`B_scale`,
    `B_n`, `B_cap`: the broadcast of that kind's Parameters), so a parameter
    that does not vary is stored once.

    A CompiledCircuit is never modified. To change parameters, use
    `map_components(cc.components, rule)` and compile the result.

    Args:
        circuit: Any nesting of lists, tuples, dicts, sets and objects with
            attributes holding the transistors, capacitors and voltage sources.

    Attributes:
        free_nodes (list[Node]): The F free nodes, whose charges are the state.
        regulated_nodes (list[Node]): The R nodes held by voltage sources.
        sources (list[VoltageSource]): The voltage sources, in creation order.
        transistors (list[Transistor]): All T transistors, in creation order.
        capacitors (list[Capacitor]): All K capacitors, in creation order.
            Those between two regulated nodes enter only the charge sources
            deliver when they step (they are outside C_ff and C_fr).
        transistor_terminals (np.ndarray): int32 `(T, 4)` node indices of
            (source, drain, gate, body).
        transistor_polarity (np.ndarray): int8 `(T,)`, +1 for NMOS, -1 for PMOS.
        scale (np.ndarray): float64 `B_scale + (T,)`, transistor strengths.
        n (np.ndarray): float64 `B_n + (T,)`, slope factors.
        capacitor_nodes (np.ndarray): int32 `(K, 2)` node indices.
        capacitance (np.ndarray): float64 `B_cap + (K,)`.
        regulated_source (np.ndarray): int32 `(R,)`, for each regulated node
            the index into `sources` of the source holding it.

    Raises:
        ValueError: If a node is regulated by two sources, there are no free
            nodes, a parameter is out of range (`scale < 0`, `n <= 0`,
            `capacitance <= 0`) or has a base shape other than `()`, the
            batch shapes of one parameter kind do not broadcast, or a free
            node has no capacitor path to a regulated node (singular C_ff).
        TypeError: If the structure holds an unsupported component type or
            a parameter that is not a Parameter.
    """

    def __init__(self, circuit: Any) -> None:
        found = components(circuit)
        sources: List[VoltageSource] = []
        transistors: List[Transistor] = []
        capacitors: List[Capacitor] = []
        for comp in found:
            if isinstance(comp, VoltageSource):
                sources.append(comp)
            elif isinstance(comp, Transistor):
                transistors.append(comp)
            elif isinstance(comp, Capacitor):
                capacitors.append(comp)
            else:
                raise TypeError(f"unsupported component type {type(comp).__name__}")

        regulated_by: Dict[Node, VoltageSource] = {}
        for src in sources:
            for node in src.connected_nodes:
                if node in regulated_by:
                    raise ValueError(f"{_node_label(node)} is regulated by two voltage sources")
                regulated_by[node] = src

        all_nodes = {node for comp in found for node in comp.connected_nodes}
        self.regulated_nodes: List[Node] = sorted(n for n in all_nodes if n in regulated_by)
        self.free_nodes: List[Node] = sorted(n for n in all_nodes if n not in regulated_by)
        if not self.free_nodes:
            raise ValueError("circuit has no free nodes; nothing to simulate")
        self.sources = sources

        index: Dict[Node, int] = {n: i for i, n in enumerate(self.free_nodes + self.regulated_nodes)}
        self._index = index

        self.transistors = transistors
        self.capacitors = capacitors

        self.transistor_terminals = np.array(
            [[index[t.source_node], index[t.drain_node], index[t.gate_node], index[t.body_node]]
             for t in self.transistors], dtype=np.int32).reshape(-1, 4)
        self.transistor_polarity = np.array([t.polarity for t in self.transistors], dtype=np.int8)
        self.scale = pack_parameters([t.scale for t in self.transistors], len(self.transistors), "scale", nonnegative=True)
        self.n = pack_parameters([t.n for t in self.transistors], len(self.transistors), "n", positive=True)

        self.capacitor_nodes = np.array(
            [[index[c.connected_nodes[0]], index[c.connected_nodes[1]]] for c in self.capacitors],
            dtype=np.int32).reshape(-1, 2)
        self.capacitance = pack_parameters([c.capacitance for c in self.capacitors],
                                           len(self.capacitors), "capacitance", positive=True)

        source_index = {s: i for i, s in enumerate(self.sources)}
        self.regulated_source = np.array([source_index[regulated_by[n]] for n in self.regulated_nodes],
                                         dtype=np.int32)

        self._check_capacitance_connectivity()

    # ------------------------------------------------------------------ sizes
    @property
    def n_free(self) -> int:
        """F, the number of free nodes (the length of a charge state)."""
        return len(self.free_nodes)

    @property
    def n_regulated(self) -> int:
        """R, the number of regulated nodes."""
        return len(self.regulated_nodes)

    @property
    def n_nodes(self) -> int:
        """F + R, the number of nodes."""
        return self.n_free + self.n_regulated

    @property
    def n_transistors(self) -> int:
        """T, the number of transistors."""
        return len(self.transistors)

    @property
    def n_capacitors(self) -> int:
        """K, the number of capacitors."""
        return len(self.capacitors)

    @property
    def n_sources(self) -> int:
        """The number of voltage sources."""
        return len(self.sources)

    # --------------------------------------------------------------- mappings
    @property
    def free_node_mapping(self) -> Dict[Node, int]:
        """Free node -> its index in a charge state (0 .. F-1)."""
        return {n: i for i, n in enumerate(self.free_nodes)}

    @property
    def regulated_node_mapping(self) -> Dict[Node, int]:
        """Regulated node -> its index among the regulated nodes (0 .. R-1)."""
        return {n: i for i, n in enumerate(self.regulated_nodes)}

    @property
    def node_mapping(self) -> Dict[Node, int]:
        """Node -> its index in the full ordering, free nodes first (0 .. F+R-1)."""
        return dict(self._index)

    @property
    def transistor_mapping(self) -> Dict[Transistor, int]:
        """Transistor -> its column in `scale`, `n` and `transistor_terminals`."""
        return {t: i for i, t in enumerate(self.transistors)}

    @property
    def capacitor_mapping(self) -> Dict[Capacitor, int]:
        """Capacitor -> its column in `capacitance` and `capacitor_nodes`."""
        return {c: i for i, c in enumerate(self.capacitors)}

    @property
    def source_mapping(self) -> Dict[VoltageSource, int]:
        """VoltageSource -> its index in `sources`."""
        return {s: i for i, s in enumerate(self.sources)}

    @property
    def components(self) -> list:
        """A circuit structure, `[transistors, capacitors, sources]`, that compiles to this ordering.

        Pass it to `map_components` to change parameters; compile the result.
        """
        return [self.transistors, self.capacitors, self.sources]

    def free_indices(self, nodes: Sequence[Node]) -> np.ndarray:
        """Indices of free nodes in a charge state.

        Args:
            nodes: Free nodes of this circuit.

        Returns:
            int64 array of their indices (0 .. F-1), in the order given.

        Raises:
            ValueError: If a node is regulated or not part of the circuit.
        """
        mapping = self.free_node_mapping
        out = []
        for node in nodes:
            if node not in mapping:
                if node in self._index:
                    raise ValueError(f"{_node_label(node)} is a regulated node, not a free node")
                raise ValueError(f"{_node_label(node)} is not part of this circuit")
            out.append(mapping[node])
        return np.array(out, dtype=np.int64)

    # ------------------------------------------------------------- validation
    def _check_capacitance_connectivity(self) -> None:
        """C_ff is positive definite iff every free component of the capacitor
        graph touches a regulated node. Union-find with all regulated nodes
        merged into one virtual node."""
        n_free = self.n_free
        parent = list(range(n_free + 1))
        virtual = n_free

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for a, b in self.capacitor_nodes:
            union(min(int(a), virtual), min(int(b), virtual))
        root = find(virtual)
        for i, node in enumerate(self.free_nodes):
            if find(i) != root:
                raise ValueError(
                    f"free node {_node_label(node)} is not connected through capacitors to any "
                    "regulated node; its capacitance matrix would be singular. Every free node "
                    "needs a capacitor path to a voltage source.")

    # ----------------------------------------------------------- capacitance
    def capacitance_matrices(self, capacitance: Optional[np.ndarray] = None
                             ) -> Tuple[np.ndarray, np.ndarray]:
        """The capacitance matrix blocks as dense arrays.

        The capacitance matrix is the weighted graph Laplacian of the
        capacitors over the node ordering (free, regulated). Dense assembly
        is meant for small circuits, conversions and tests; the compiled core
        keeps its own sparse representation.

        Args:
            capacitance: Capacitor values of shape `B + (K,)`. Defaults to the
                compiled (possibly batched) `self.capacitance`.

        Returns:
            `(C_ff, C_fr)` with shapes `B + (F, F)` and `B + (F, R)`.

        Raises:
            ValueError: If `capacitance` does not have last axis K.
        """
        cap = self.capacitance if capacitance is None else np.asarray(capacitance, dtype=np.float64)
        if cap.shape[-1:] != (self.n_capacitors,):
            raise ValueError(f"capacitance must have last axis {self.n_capacitors}, got shape {cap.shape}")
        batch = cap.shape[:-1]
        n, f, k = self.n_nodes, self.n_free, self.n_capacitors
        flat = np.zeros((int(np.prod(batch, dtype=np.int64)), n * n), dtype=np.float64)
        if k:
            cap2 = np.ascontiguousarray(cap).reshape(-1, k)
            rows = np.arange(flat.shape[0])[:, None]
            a = self.capacitor_nodes[:, 0].astype(np.int64)
            b = self.capacitor_nodes[:, 1].astype(np.int64)
            for idx, sign in ((a * n + b, -1.0), (b * n + a, -1.0), (a * n + a, 1.0), (b * n + b, 1.0)):
                np.add.at(flat, (rows, idx[None, :]), sign * cap2)
        full = flat.reshape(batch + (n, n))
        return full[..., :f, :f], full[..., :f, f:]

    # ---------------------------------------------------------------- sources
    def regulated_voltages(self, sources: Mapping[VoltageSource, Parameter]) -> np.ndarray:
        """Pack single-segment source voltages into one voltage per regulated node.

        Args:
            sources: `{VoltageSource: Parameter}` naming every source of the
                circuit, each value with base shape `()`.

        Returns:
            float64 array of shape `B + (R,)`, B the broadcast of the values'
            batch shapes.

        Raises:
            ValueError: If a source is missing, foreign to the circuit, or
                has a base shape other than `()`.
            TypeError: If a value is not a Parameter.
        """
        mapping = self.source_mapping
        for key in sources:
            if key not in mapping:
                raise ValueError(f"{key!r} is not a voltage source of this circuit")
        values = []
        for src in self.sources:
            if src not in sources:
                raise ValueError(f"no voltage given for {src!r}")
            values.append(scalar_param(sources[src], f"voltage of {src!r}"))
        packed = pack_parameters(values, self.n_sources, "source voltage")
        return packed[..., self.regulated_source]

    def __repr__(self) -> str:
        return (f"CompiledCircuit(free={self.n_free}, regulated={self.n_regulated}, "
                f"transistors={self.n_transistors}, capacitors={self.n_capacitors}, "
                f"sources={self.n_sources})")
