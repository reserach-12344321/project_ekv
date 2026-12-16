"""Walking generic Python structures: lists, tuples, dicts, sets and objects
with attributes. Arrays, numbers, strings, None and Nodes are atomic."""

from __future__ import annotations

import copy
import numbers
from typing import Any, Callable, Dict, Iterator, List

import numpy as np

_ATOMIC = (str, bytes, bytearray, np.ndarray, np.generic, numbers.Number, type(None))


def _attribute_names(obj: Any) -> List[str]:
    names: List[str] = []
    d = getattr(obj, "__dict__", None)
    if d is not None:
        names.extend(d.keys())
    for cls in type(obj).__mro__:
        for slot in getattr(cls, "__slots__", ()):
            if slot not in ("__dict__", "__weakref__") and hasattr(obj, slot) and slot not in names:
                names.append(slot)
    return names


def _children(obj: Any):
    """(is_container, child values)"""
    from .primitives import Node

    if isinstance(obj, dict):
        return True, list(obj.keys()) + list(obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return True, list(obj)
    if isinstance(obj, _ATOMIC) or isinstance(obj, Node):
        return False, []
    return True, [getattr(obj, n) for n in _attribute_names(obj)]


def walk(tree: Any, leaf: Callable[[Any], bool] = lambda obj: False) -> Iterator[Any]:
    """Every container, object, Node and `leaf` reachable from `tree`, once each, depth first
    in left-to-right order.

    Descent stops at atomic values (arrays, numbers, strings, None; not yielded), at Nodes
    (yielded) and at objects `leaf` accepts (yielded). `leaf` is tested first, so it can
    single out atomic subclasses such as Parameters, or stop at components.
    """
    from .primitives import Node

    seen: set = set()
    stack = [tree]
    while stack:
        obj = stack.pop()
        if leaf(obj):
            if id(obj) not in seen:
                seen.add(id(obj))
                yield obj
            continue
        is_container, children = _children(obj)
        if not is_container:
            if isinstance(obj, Node) and id(obj) not in seen:
                seen.add(id(obj))
                yield obj
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        stack.extend(reversed(children))


def substitute(tree: Any, replacement: Dict[int, Any]) -> Any:
    """A copy of `tree` in which every object whose id is a key of `replacement` is
    swapped for the corresponding value.

    Only the containers and objects on a path to a swapped object are copied
    (via `copy.deepcopy`, so lists, tuples, namedtuples, sets, dicts, dict keys,
    and objects with `__dict__` or `__slots__` are all handled, and shared
    references stay shared). Everything else, including atomic values, Nodes
    and any sub-structure that contains no swapped object, is shared with
    `tree`, not copied. `tree` itself is not modified.
    """
    memo: Dict[int, Any] = dict(replacement)     # deepcopy consults this before copying anything
    holds: Dict[int, bool] = {}
    visiting: set = set()

    def mark(obj: Any) -> bool:
        """Does `obj` contain a swapped object? Seeds the memo with everything to be shared."""
        if id(obj) in replacement:
            return True
        is_container, children = _children(obj)
        if not is_container:
            memo.setdefault(id(obj), obj)        # atomic values and Nodes
            return False
        if id(obj) in holds:
            return holds[id(obj)]
        if id(obj) in visiting:
            return False                         # cycle: decided by the outer visit
        visiting.add(id(obj))
        result = any([mark(c) for c in children])   # a list, so every child is visited and seeded
        holds[id(obj)] = result
        if not result:
            memo[id(obj)] = obj                  # nothing to swap below: shared
        return result

    mark(tree)
    return copy.deepcopy(tree, memo)
