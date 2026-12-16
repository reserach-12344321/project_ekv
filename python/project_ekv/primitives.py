"""Basic circuit abstractions: nodes, components, voltage sources.

Nodes and components are identities. Each carries a creation index that gives a
deterministic ordering independent of how a circuit is nested or traversed.
"""

from __future__ import annotations

import itertools
from typing import Iterable, Optional, Sequence

_node_counter = itertools.count()
_component_counter = itertools.count()


class Node:
    """A circuit node (a wire).

    Nodes are identities: two nodes are the same node only if they are the
    same object. Whether a node is free (simulated) or regulated (held by a
    VoltageSource) is decided when the circuit is compiled.

    Args:
        name: Optional label, used only in messages and in the topology file
            (`circuit.json`).

    Attributes:
        name (str | None): The label.
        id (int): Creation index; fixes the node's position in compiled orderings.
    """

    __slots__ = ("_id", "name")

    def __init__(self, name: Optional[str] = None) -> None:
        self._id = next(_node_counter)
        self.name = name

    @property
    def id(self) -> int:
        return self._id

    def __hash__(self) -> int:
        return self._id

    def __eq__(self, other: object) -> bool:
        return self is other

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Node):
            return NotImplemented
        return self._id < other._id

    def __repr__(self) -> str:
        if self.name is not None:
            return f"Node({self.name!r}, id={self._id})"
        return f"Node(id={self._id})"


class AbstractComponent:
    """Base class for anything that touches nodes.

    `connected_nodes` lists every node the component touches. Subclasses add
    their own terminals and numeric parameters.
    """

    __slots__ = ("_id", "connected_nodes")

    def __init__(self, connected_nodes: Iterable[Node]) -> None:
        nodes = tuple(connected_nodes)
        for node in nodes:
            if not isinstance(node, Node):
                raise TypeError(f"expected a Node, got {type(node).__name__}")
        self._id = next(_component_counter)
        self.connected_nodes = nodes

    @property
    def id(self) -> int:
        return self._id

    def __hash__(self) -> int:
        return self._id

    def __eq__(self, other: object) -> bool:
        return self is other

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, AbstractComponent):
            return NotImplemented
        return self._id < other._id


class VoltageSource(AbstractComponent):
    """Holds one or more nodes at a common voltage, making them regulated nodes.

    The voltage is not stored on the source: it is given per run, as the
    value for this source in the `InputSchedule` a simulation is driven
    by, so the same circuit can be driven with different,
    batched or segment-by-segment voltages. A node may be regulated by at
    most one source.

    Args:
        nodes: The nodes to regulate; at least one, no repeats.

    Raises:
        ValueError: If `nodes` is empty or lists a node twice.
        TypeError: If an entry is not a Node.
    """

    __slots__ = ()

    def __init__(self, nodes: Sequence[Node]) -> None:
        super().__init__(nodes)
        if len(self.connected_nodes) == 0:
            raise ValueError("a VoltageSource must regulate at least one node")
        if len(set(self.connected_nodes)) != len(self.connected_nodes):
            raise ValueError("a VoltageSource lists the same node twice")

    def __repr__(self) -> str:
        return f"VoltageSource({list(self.connected_nodes)!r})"
