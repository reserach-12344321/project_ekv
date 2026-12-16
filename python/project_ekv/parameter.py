"""Parameter: an array that can be batched over.

A thin ndarray subclass. `base_shape` is the shape of one element of the
parameter: () for a transistor strength, (K,) for a per-segment voltage
schedule, (F,) for a charge vector. Every axis before the base shape is a
batch axis. Construction checks that the data ends in `base_shape`.

The functions below (`parameters`, `batch_shape`, `map_parameters`) treat
Parameters as the leaves of arbitrary Python structures (lists, tuples, dicts, sets, objects with attributes, components)
and leave every other array alone. The batch shape of a structure is the
NumPy broadcast of the batch shapes of all its Parameters; each element is
one simulation, numbered by flat index in C order.
"""

from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

import numpy as np

from .tree_utils import substitute, walk


def _checked(shape: Tuple[int, ...], base_shape: Sequence[int]) -> Tuple[int, ...]:
    base = tuple(int(n) for n in base_shape)
    nb = len(base)
    if len(shape) < nb or tuple(shape[len(shape) - nb:]) != base:
        raise ValueError(f"data of shape {tuple(shape)} does not end in base_shape {base}")
    return base


class Parameter(np.ndarray):
    """An array of values to batch over: the trailing axes are one value, the leading axes index simulations.

    Every batched quantity of a run must be a Parameter: transistor `scale`
    and `n`, capacitor `capacitance`, source voltages and initial charges.
    Nothing is wrapped implicitly, so what varies across the batch is always
    declared. The batch axes of all Parameters in a run broadcast together
    under NumPy rules into the run's batch shape `B`; each element of `B` is
    one simulation.

    Indexing or arithmetic on a Parameter gives plain arrays (a single
    element gives a NumPy scalar), so a Parameter only ever comes from
    explicit construction.

    Args:
        value: Array-like data whose shape is `batch_shape + base_shape`.
            Its dtype is kept; runs cast to their working precision.
        base_shape: Shape of the value for one simulation. `()` for a scalar
            (component parameters, single-segment source voltages), `(K,)`
            for a source schedule of K segments, `(F,)` for a free-node
            charge vector.

    Attributes:
        base_shape (tuple[int, ...]): The shape of one simulation's value.
        batch_shape (tuple[int, ...]): The leading (batch) axes.

    Raises:
        ValueError: If the data's shape does not end in `base_shape`.

    Example:
        >>> import numpy as np
        >>> from project_ekv import Parameter
        >>> Parameter(np.zeros((3, 2)), base_shape=(2,)).batch_shape   # three simulations
        (3,)
    """

    def __new__(cls, value, base_shape: Sequence[int] = ()) -> "Parameter":
        arr = np.asarray(value)  # keeps the caller's dtype; runs cast to their working precision
        obj = arr.view(cls)
        obj.base_shape = _checked(arr.shape, base_shape)
        return obj

    def __array_finalize__(self, obj) -> None:
        # Views NumPy makes on its own (reshape, transpose, ...) never inherit a
        # base shape: () is valid for any array, and a real base shape is only
        # set by the constructor or by unpickling, both of which check it.
        self.base_shape = ()

    @property
    def batch_shape(self) -> Tuple[int, ...]:
        return tuple(self.shape[: self.ndim - len(self.base_shape)])

    # Parameter-ness comes only from explicit construction: indexing and
    # arithmetic give plain arrays, so a base axis can never be silently
    # mistaken for a batch axis after a view or a ufunc. A single element is
    # the NumPy scalar a plain array gives (not a 0-d array), and a slice is a
    # plain-array view of the same memory.
    def __getitem__(self, key):
        out = np.ndarray.__getitem__(self, key)
        return out.view(np.ndarray) if isinstance(out, np.ndarray) else out

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = tuple(np.asarray(x) if isinstance(x, Parameter) else x for x in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(np.asarray(x) if isinstance(x, Parameter) else x for x in kwargs["out"])
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __reduce__(self):
        state = super().__reduce__()
        return (state[0], state[1], state[2] + (self.base_shape,))

    def __setstate__(self, state):
        super().__setstate__(state[:-1])
        self.base_shape = _checked(self.shape, state[-1])

    def __repr__(self) -> str:
        return f"Parameter({np.ndarray.__repr__(np.asarray(self))}, base_shape={self.base_shape})"


def parameters(tree: Any) -> List[Parameter]:
    """Collect the Parameters in a Python structure.

    Args:
        tree: Any nesting of lists, tuples, dicts, sets and objects with
            attributes (for example a circuit or an `InputSchedule`).

    Returns:
        Every Parameter reachable from `tree`, once each (by identity), in
        first-visit order. Plain arrays are not included.
    """
    is_param = lambda obj: isinstance(obj, Parameter)
    return [obj for obj in walk(tree, leaf=is_param) if is_param(obj)]


def batch_shape(tree: Any) -> Tuple[int, ...]:
    """The batch shape of a structure: the broadcast of its Parameters' batch shapes.

    Args:
        tree: Any structure accepted by `parameters`.

    Returns:
        The broadcast shape, `()` if the structure holds no batched Parameter.

    Raises:
        ValueError: If the batch shapes do not broadcast together.

    Example:
        >>> import numpy as np
        >>> from project_ekv import Parameter, batch_shape
        >>> batch_shape({"scale": Parameter(np.ones(4)), "vin": Parameter(np.zeros((2, 1)))})
        (2, 4)
    """
    shapes = [p.batch_shape for p in parameters(tree)]
    try:
        return tuple(np.broadcast_shapes(*shapes)) if shapes else ()
    except ValueError as exc:
        raise ValueError(f"parameter batch shapes do not broadcast: {sorted(set(shapes))}") from exc


def map_parameters(tree: Any, fn: Callable[[Parameter], Any]) -> Any:
    """Copy a structure with a function applied to every Parameter in it.

    Only the containers and objects on a path to a Parameter are copied
    (shared references stay shared, cycles are preserved); everything else,
    including Nodes, voltage sources and plain arrays, is shared. `tree` is
    not modified.

    Args:
        tree: Any structure accepted by `parameters`. Not a CompiledCircuit:
            its parameters are packed into plain arrays, so map its
            `components` and compile the result instead.
        fn: Called once per Parameter; returns its replacement (normally a
            new Parameter, constructed explicitly).

    Returns:
        The copied structure.
    """
    return substitute(tree, {id(p): fn(p) for p in parameters(tree)})
