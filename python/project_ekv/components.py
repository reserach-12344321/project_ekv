"""Transistors and capacitors, and the two operations on the components of a circuit
structure: finding them (`components`) and replacing them (`map_components`).

Numeric parameters (`scale`, `n`, `capacitance`) must be `Parameter`s with
base shape (): every axis of such a Parameter is a batch axis that
broadcasts against every other batched quantity in a run. Requiring the
type (rather than wrapping numbers and arrays) keeps every declaration of
what is batched explicit. Values are validated when a circuit is compiled
(`n > 0`, `scale >= 0`, `capacitance > 0`), so components can be copied and
their parameters reassigned freely before that.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .parameter import Parameter
from .primitives import AbstractComponent, Node
from .tree_utils import substitute, walk


def scalar_param(value: Optional[Parameter], what: str, default: Optional[float] = None) -> Parameter:
    """Check that `value` is a Parameter with base shape () (or make the default)."""
    if value is None:
        if default is None:
            raise TypeError(f"{what} is required")
        return Parameter(default)
    if not isinstance(value, Parameter):
        raise TypeError(f"{what} must be a Parameter (got {type(value).__name__}); wrap it: Parameter(value)")
    if value.base_shape != ():
        raise ValueError(f"{what} must have base_shape (), got {value.base_shape}")
    return value


class Capacitor(AbstractComponent):
    """A capacitor between two distinct nodes.

    There is no default capacitance anywhere: every free node needs a path of
    capacitors to a regulated node, or compilation fails.

    Args:
        nodes: The two nodes, as a sequence `[a, b]`.
        capacitance: Capacitance, a Parameter with base shape `()`; any axes
            are batch axes. Must be strictly positive (checked at compile
            time), in units of electron charge per thermal voltage.

    Raises:
        ValueError: If `nodes` does not hold exactly two distinct nodes, or
            `capacitance` does not have base shape `()`.
        TypeError: If `capacitance` is not a Parameter.
    """
    __slots__ = ("capacitance",)

    def __init__(self, nodes: tuple, capacitance: Parameter) -> None:
        nodes = tuple(nodes)
        if len(nodes) != 2:
            raise ValueError("a Capacitor joins exactly two nodes")
        super().__init__(nodes)
        if nodes[0] is nodes[1]:
            raise ValueError("a Capacitor must join two distinct nodes")
        self.capacitance = scalar_param(capacitance, "capacitance")

    def __repr__(self) -> str:
        return f"Capacitor({list(self.connected_nodes)!r}, capacitance={self.capacitance!r})"


class Transistor(AbstractComponent):
    """A subthreshold (EKV) MOSFET. Instantiate `NMOS` or `PMOS`, not this class.

    With polarity = +1 for NMOS and -1 for PMOS (the class attribute
    `polarity`), the current the transistor delivers into its drain node is

        I_d = polarity * scale * exp(polarity (V_g - V_b) / n)
              * (exp(polarity (V_b - V_d)) - exp(polarity (V_b - V_s)))

    and into its source node -I_d. This is minus the conventional current
    conducted from drain to source: an NMOS with V_d > V_s draws current out
    of its drain node (I_d < 0). Gate and body carry no current. Voltages are in units of
    the thermal voltage and currents in units of the transistor prefactor.

    Args:
        source_node: Source terminal.
        drain_node: Drain terminal; must differ from `source_node`.
        gate_node: Gate terminal.
        body_node: Body terminal.
        n: Subthreshold slope factor, a Parameter with base shape `()`;
            must be > 0 (checked at compile time). Defaults to 1. When every
            transistor has n == 1 exactly, a faster kernel is used.
        scale: Current prefactor (strength), a Parameter with base shape
            `()`; must be >= 0 (checked at compile time). Defaults to 1.
            Batch axes of `n` and `scale` are Monte Carlo axes.

    Raises:
        TypeError: If instantiated directly, or `n` / `scale` is not a Parameter.
        ValueError: If source and drain are the same node, or a parameter
            does not have base shape `()`.
    """

    __slots__ = ("source_node", "drain_node", "gate_node", "body_node", "n", "scale")

    polarity: int = 0  # set by NMOS / PMOS

    def __init__(
        self,
        source_node: Node,
        drain_node: Node,
        gate_node: Node,
        body_node: Node,
        n: Optional[Parameter] = None,
        scale: Optional[Parameter] = None,
    ) -> None:
        if type(self).polarity == 0:
            raise TypeError("instantiate NMOS or PMOS, not Transistor")
        super().__init__([source_node, drain_node, gate_node, body_node])
        if source_node is drain_node:
            raise ValueError("source and drain must be distinct nodes")
        self.source_node = source_node
        self.drain_node = drain_node
        self.gate_node = gate_node
        self.body_node = body_node
        self.n = scalar_param(n, "n", default=1.0)
        self.scale = scalar_param(scale, "scale", default=1.0)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(s={self.source_node!r}, d={self.drain_node!r}, "
            f"g={self.gate_node!r}, b={self.body_node!r}, n={self.n!r}, scale={self.scale!r})"
        )


class NMOS(Transistor):
    """N-type subthreshold MOSFET (polarity = +1). Arguments as for `Transistor`."""

    __slots__ = ()
    polarity = 1


class PMOS(Transistor):
    """P-type subthreshold MOSFET (polarity = -1). Arguments as for `Transistor`."""

    __slots__ = ()
    polarity = -1


class ThreeTerminalNMOS(NMOS):
    """NMOS with the body tied to the source.

    Args:
        source_node: Source terminal, also used as the body.
        drain_node: Drain terminal.
        gate_node: Gate terminal.
        n: As for `Transistor`.
        scale: As for `Transistor`.
    """

    __slots__ = ()

    def __init__(self, source_node: Node, drain_node: Node, gate_node: Node,
                 n: Optional[Parameter] = None, scale: Optional[Parameter] = None) -> None:
        super().__init__(source_node, drain_node, gate_node, source_node, n=n, scale=scale)


class ThreeTerminalPMOS(PMOS):
    """PMOS with the body tied to the source.

    Args:
        source_node: Source terminal, also used as the body.
        drain_node: Drain terminal.
        gate_node: Gate terminal.
        n: As for `Transistor`.
        scale: As for `Transistor`.
    """

    __slots__ = ()

    def __init__(self, source_node: Node, drain_node: Node, gate_node: Node,
                 n: Optional[Parameter] = None, scale: Optional[Parameter] = None) -> None:
        super().__init__(source_node, drain_node, gate_node, source_node, n=n, scale=scale)


# --------------------------------------------------------------------------- components of a structure
def components(tree: Any) -> List[AbstractComponent]:
    """Collect the components of a circuit structure.

    Containers and ordinary objects are searched recursively, with cycle
    protection; components are leaves (their attributes are not searched).

    Args:
        tree: Any nesting of lists, tuples, dicts, sets and objects with
            attributes that holds components.

    Returns:
        Every component reachable from `tree`, once each, in creation order.

    Raises:
        ValueError: If the structure holds both a component and a
            replacement of it made by `map_components`.
    """
    found: Dict[int, AbstractComponent] = {}
    is_component = lambda obj: isinstance(obj, AbstractComponent)
    for obj in walk(tree, leaf=is_component):
        if is_component(obj):
            other = found.get(obj.id)
            if other is not None and other is not obj:
                raise ValueError(f"{obj!r} and {other!r} are a component and its replacement (same ordering "
                                 "id); a circuit may contain only one of them")
            found[obj.id] = obj
    return [found[k] for k in sorted(found)]


def map_components(circuit: Any, rule: Callable[[AbstractComponent], AbstractComponent]) -> Any:
    """Copy a circuit structure with some components replaced; the way to change parameters.

    A compiled circuit is never modified. To change parameters, map the
    circuit (or `CompiledCircuit.components`) and compile the result. A
    replacement takes over the original's ordering position, so the result
    compiles to the same node and component ordering as the original. Only
    the containers and objects on a path to a replaced component are copied;
    everything else, Nodes and untouched components included, is shared, and
    nothing in `circuit` is modified.

    Args:
        circuit: Any structure accepted by `components`.
        rule: Called once per component, in creation order (so random draws
            inside it are reproducible). Returns the component to use: the
            same object to keep it, or a replacement, most simply a copy with
            a parameter assigned. Parameters are validated when the result is
            compiled.

    Returns:
        The new circuit structure.

    Raises:
        TypeError: If `rule` returns something that is not a component.

    Example:
        Give every transistor its own column of Monte Carlo strengths::

            def rule(c):
                if isinstance(c, Transistor):
                    new = copy.copy(c)
                    new.scale = Parameter(draws[:, index[c]])
                    return new
                return c

            cc_mc = CompiledCircuit(map_components(cc.components, rule))
    """
    replacement: Dict[int, AbstractComponent] = {}
    for comp in components(circuit):
        new = rule(comp)
        if not isinstance(new, AbstractComponent):
            raise TypeError(f"rule must return a component for {comp!r} (the same one to keep it), got {type(new).__name__}")
        if new is not comp:
            new._id = comp._id  # the replacement stands where the original stood
            replacement[id(comp)] = new
    return substitute(circuit, replacement)
