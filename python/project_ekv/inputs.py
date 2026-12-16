"""What drives a simulation: the voltage of every source, piecewise constant in time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

import numpy as np

from .parameter import Parameter
from .primitives import VoltageSource


@dataclass(frozen=True, eq=False)
class InputSchedule:
    """The voltages applied by the voltage sources, piecewise constant in time.

    The time axis is split into K segments by the K+1 boundaries `times`;
    within a segment every source holds a constant voltage, and at each
    boundary the voltages switch while the free-node charges carry over
    unchanged. The boundaries are shared by the whole batch; the values may
    carry batch axes like any Parameter. A single segment of constant voltages
    is `InputSchedule([t0, t1], values)`.

    Args:
        times: The K+1 segment boundaries: finite, non-decreasing, at least
            two. The simulation runs from `times[0]` to `times[-1]`.
        values: `{VoltageSource: Parameter}`, the voltage of each source in
            units of the thermal voltage: base shape `(K,)` for one voltage
            per segment, or `()` for the same voltage in every segment, plus
            optional batch axes. A simulation needs a value for every source
            of its circuit (checked by `simulate`).

    Attributes:
        times: The boundaries, a read-only float64 array of shape `(K+1,)`.
        values: The values, as given (a new dict).

    Raises:
        ValueError: If `times` is malformed, or a value has another base shape.
        TypeError: If a key is not a VoltageSource or a value is not a Parameter.

    Example:
        >>> import project_ekv as ekv
        >>> vdd, vin = ekv.VoltageSource([ekv.Node()]), ekv.VoltageSource([ekv.Node()])
        >>> inputs = ekv.InputSchedule([0.0, 20.0, 40.0], {
        ...     vdd: ekv.Parameter(3.5),                                       # constant
        ...     vin: ekv.Parameter(np.array([0.0, 3.5]), (2,))})               # steps up at t = 20
        >>> inputs.n_segments
        2
    """
    times: Any
    values: Mapping[VoltageSource, Parameter]

    def __post_init__(self):
        ts = np.array(self.times, dtype=np.float64)
        if ts.ndim != 1 or ts.size < 2:
            raise ValueError(f"times must be one-dimensional with at least two entries (t0, t1), got shape {ts.shape}")
        if not np.all(np.isfinite(ts)):
            raise ValueError("times must be finite")
        if np.any(np.diff(ts) < 0):
            raise ValueError("times must be non-decreasing")
        ts.flags.writeable = False
        object.__setattr__(self, "times", ts)
        if not isinstance(self.values, Mapping):
            raise TypeError(f"values must be a mapping of VoltageSources to Parameters, got {type(self.values).__name__}")
        K = ts.size - 1
        for src, v in self.values.items():
            if not isinstance(src, VoltageSource):
                raise TypeError(f"values must be keyed by VoltageSources, got {type(src).__name__}")
            if not isinstance(v, Parameter):
                raise TypeError(f"the voltage of {src!r} must be a Parameter (got {type(v).__name__}); "
                                f"wrap it: Parameter(value) or Parameter(values, ({K},))")
            if v.base_shape not in ((), (K,)):
                raise ValueError(f"the voltage of {src!r} must have base_shape ({K},) (one value per segment) "
                                 f"or () (the same in every segment), got {v.base_shape}")
        object.__setattr__(self, "values", dict(self.values))

    @property
    def n_segments(self) -> int:
        """K, the number of segments."""
        return self.times.size - 1

    def segment(self, k: int) -> Dict[VoltageSource, Parameter]:
        """The source voltages of segment `k`, each a Parameter with base shape `()`.

        For example the voltages to compute initial charges against:
        `voltages_to_charges(cc, inputs.segment(0), {...})`.

        Raises:
            IndexError: If `k` is not a segment index.
        """
        K = self.n_segments
        if not -K <= k < K:
            raise IndexError(f"segment {k} out of range for {K} segments")
        return {src: v if v.base_shape == () else Parameter(np.asarray(v)[..., k]) for src, v in self.values.items()}

    def __repr__(self) -> str:
        return f"InputSchedule(times={self.times.tolist()!r}, values={self.values!r})"
