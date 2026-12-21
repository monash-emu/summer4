"""Save plans: what to keep from a solve."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from summer4.flows._stage_markers import Post
from summer4.flows.rates import RateOps, _flow_refs, _rate_bytes
from summer4.properties import Property
from summer4.selectors import Selector
from summer4.time import CalendarRule, ReduceHow, ReduceHowArg, TimeGrouping, When

type Side = Literal["source", "dest"]
type Quantity = Compartments | FlowMass | SavedExpr | GroupedOutput


class _PostOpChain:
    """Record post-ops on a save spec for :class:`~summer4.results.outputset.OutputSet`.

    ``Compartments().sum_by()`` does not reduce at save time. The save is the
    quantity; :meth:`~summer4.results.outputset.OutputSet.evaluate` applies the
    chain. Each method wraps the spec as a :class:`~summer4.results.expr.Saved`
    leaf and calls the same method on it, so the result is a post-stage
    :class:`~summer4.flows.rates.RateOps` expression. The operators (``2 * FlowMass("inf")``)
    and NumPy ufuncs (``np.exp(FlowMass("inf"))``) do the same: they build post nodes.
    Comparisons are not defined, so a save spec keeps its dataclass equality and hash.
    """

    __slots__ = ()

    # Ahead of ndarray's own operators, as on RateOps.
    __array_priority__: ClassVar[int] = 1000

    def _saved(self) -> RateOps[Post]:
        from summer4.results.expr import Saved

        if not isinstance(self, (Compartments, FlowMass, SavedExpr, GroupedOutput)):
            raise TypeError(f"{type(self).__name__} is not a save spec.")
        return Saved(self)

    def __add__(self, other: Any) -> RateOps[Post]:
        return self._saved().__add__(other)

    def __radd__(self, other: Any) -> RateOps[Post]:
        return self._saved().__radd__(other)

    def __sub__(self, other: Any) -> RateOps[Post]:
        return self._saved().__sub__(other)

    def __rsub__(self, other: Any) -> RateOps[Post]:
        return self._saved().__rsub__(other)

    def __mul__(self, other: Any) -> RateOps[Post]:
        return self._saved().__mul__(other)

    def __rmul__(self, other: Any) -> RateOps[Post]:
        return self._saved().__rmul__(other)

    def __truediv__(self, other: Any) -> RateOps[Post]:
        return self._saved().__truediv__(other)

    def __rtruediv__(self, other: Any) -> RateOps[Post]:
        return self._saved().__rtruediv__(other)

    def __pow__(self, other: Any) -> RateOps[Post]:
        return self._saved().__pow__(other)

    def __rpow__(self, other: Any) -> RateOps[Post]:
        return self._saved().__rpow__(other)

    def __neg__(self) -> RateOps[Post]:
        return self._saved().__neg__()

    def __abs__(self) -> RateOps[Post]:
        return self._saved().__abs__()

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        return self._saved().__array_ufunc__(ufunc, method, *inputs, **kwargs)

    def __array_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        return self._saved().__array_function__(func, types, args, kwargs)

    def select(self, sel: Selector | np.ndarray) -> RateOps[Post]:
        return self._saved().select(sel)

    def sum_by(self, *props: Property | str, side: Side | None = None) -> RateOps[Post]:
        return self._saved().sum_by(*props, side=side)

    def rolling(
        self,
        window: int,
        *,
        how: Any = "mean",
        center: bool = False,
        min_periods: int | None = None,
    ) -> RateOps[Post]:
        return self._saved().rolling(window, how=how, center=center, min_periods=min_periods)

    def cumsum(self, *, start: Any = None, end: Any = None) -> RateOps[Post]:
        return self._saved().cumsum(start=start, end=end)

    def cumulative_integral(
        self, *, start: Any = None, end: Any = None, method: Literal["trapezoid"] = "trapezoid"
    ) -> RateOps[Post]:
        return self._saved().cumulative_integral(start=start, end=end, method=method)

    def midpoint(self) -> RateOps[Post]:
        return self._saved().midpoint()

    def integrate_intervals(
        self, method: Literal["trapezoid", "simpson"] = "trapezoid"
    ) -> RateOps[Post]:
        return self._saved().integrate_intervals(method)

    def integrate(self, method: Literal["trapezoid", "simpson"] = "trapezoid") -> RateOps[Post]:
        return self._saved().integrate(method)

    def between(self, t0: When, t1: When) -> RateOps[Post]:
        return self._saved().between(t0, t1)

    def reduce_by(self, grouping: TimeGrouping, how: ReduceHowArg = ReduceHow.SUM) -> RateOps[Post]:
        return self._saved().reduce_by(grouping, how)

    def resample(self, rule: CalendarRule, how: ReduceHowArg = ReduceHow.SUM) -> RateOps[Post]:
        return self._saved().resample(rule, how)

    def at(self, when: Any) -> RateOps[Post]:
        return self._saved().at(when)

    def at_times(self, ts: Any) -> RateOps[Post]:
        return self._saved().at_times(ts)

    def array(self) -> RateOps[Post]:
        return self._saved().array()

    def scalar(self) -> RateOps[Post]:
        return self._saved().scalar()

    def with_values(self, values: object) -> RateOps[Post]:
        return self._saved().with_values(values)


@dataclass(frozen=True, slots=True, init=False)
class Compartments(_PostOpChain):
    """Save compartment densities (optionally filtered / reduced at save time).

    ``group_by=age`` saves one value per age instead of every compartment.
    """

    where: Selector | None = None
    group_by: Property | None = None

    def __init__(
        self,
        where: Selector | None = None,
        group_by: Property | None = None,
    ) -> None:
        object.__setattr__(self, "where", where)
        object.__setattr__(self, "group_by", group_by)


def flow_names(flow: str | tuple[str, ...]) -> tuple[str, ...]:
    """Return the flow names a :class:`FlowMass` reads, in declaration order."""
    names = (flow,) if isinstance(flow, str) else tuple(flow)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"FlowMass.flow must name at least one flow, got {flow!r}.")
    if len(names) != len(set(names)):
        raise ValueError(f"FlowMass.flow repeats a name: {names}.")
    return names


@dataclass(frozen=True, slots=True, init=False)
class FlowMass(_PostOpChain):
    """Per-edge mass. Reduce *here* so the buffer is ``(n_saves, n_kept)``.

    ``flow`` is one name or several. Several flows are summed at each save
    after the same ``where`` / ``group_by``. They must share those selected
    dims (the same :class:`~summer4.propertymap.PropertyMap`); otherwise
    evaluation raises and names the flows.

    ``group_by=(age, "source")`` saves one value per source age instead of every
    edge. A 200k-edge flow over 3650
    days is ~5.8 GB dense and ~470 kB grouped by age. Post-hoc edge queries use
    ``Output.sum_by(..., side=)``, ``integrate_intervals``, and ``integrate``.
    """

    flow: str | tuple[str, ...]
    where: Selector | NDArray[np.bool_] | None = None
    group_by: tuple[Property, Side] | None = None

    def __init__(
        self,
        flow: str | tuple[str, ...],
        where: Selector | NDArray[np.bool_] | None = None,
        group_by: tuple[Property, Side] | None = None,
    ) -> None:
        names = flow_names(flow)
        stored: str | tuple[str, ...] = names[0] if len(names) == 1 else names
        object.__setattr__(self, "flow", stored)
        object.__setattr__(self, "where", where)
        object.__setattr__(self, "group_by", group_by)


@dataclass(frozen=True, slots=True)
class GroupedOutput(_PostOpChain):
    """Save a :class:`~summer4.flows.rates.Capture`d :class:`GroupedRate` by name.

    The resulting output is a :class:`~summer4.jax.propertydata.PropertyData`
    over ``PropertyMap.from_property(group)``, so ``dims`` carry the grouping
    property name (e.g. ``("time", "age")``).
    """

    name: str


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SavedExpr(_PostOpChain):
    """Save the value of a rate expression at every save time.

    ``expr`` is any rate expression: ``Param("b") * exp(Time())``, a
    ``ForceOfInfection``, ``FlowRef("f").sum_by()``. It is evaluated during the
    solve, at the save time and state, with the same hoisted values and per-call
    memo as the vector field. A scalar value saves one series. A value grouped by
    a property (a :class:`~summer4.flows.compiled.GroupedRate`) saves one series
    per trait of ``over``; ``over`` is inferred when the solve's save plan is
    expanded, and can be given. A per-compartment or per-edge value raises: save
    those with :class:`Compartments` or :class:`FlowMass`.

    You rarely build one yourself: ``outputs[name] = expr`` in an
    :class:`~summer4.results.outputset.OutputSet` does it for any expression that
    depends on time, state or flows.
    """

    expr: RateOps[Any]
    over: Property | None = None
    _digest: bytes = field(default=b"", repr=False, compare=False)

    def __init__(self, expr: RateOps[Any], over: Property | None = None) -> None:
        if not isinstance(expr, RateOps):
            raise TypeError(f"SavedExpr needs a rate expression, got {type(expr).__name__}.")
        if over is not None and not isinstance(over, Property):
            raise TypeError(f"over must be a Property, got {type(over).__name__}.")
        object.__setattr__(self, "expr", expr)
        object.__setattr__(self, "over", over)
        body = _rate_bytes(expr) + b"|over:"
        if over is not None:
            body += over.name.encode() + repr(over.traits).encode()
        object.__setattr__(self, "_digest", hashlib.blake2b(body, digest_size=16).digest())

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SavedExpr):
            return NotImplemented
        return self._digest == other._digest


@dataclass(frozen=True, slots=True)
class SaveRequest:
    """One named output in a :class:`SavePlan`."""

    what: Quantity
    ts: NDArray[np.float64] | None = None  # None -> the plan's default grid


def _quantity_bytes(what: Quantity) -> bytes:
    match what:
        case Compartments(where=where, group_by=group_by):
            return b"comp" + repr(where).encode() + repr(group_by).encode()
        case FlowMass(flow=flow, where=where, group_by=group_by):
            names = b"\0".join(name.encode() for name in flow_names(flow))
            return b"flow" + names + repr(where).encode() + repr(group_by).encode()
        case GroupedOutput(name=name):
            return b"grouped" + name.encode()
        case SavedExpr():
            return b"expr" + what._digest
        case _:
            raise TypeError(f"Unknown quantity {type(what).__name__}.")


def _plan_digest(
    requests: Mapping[str, SaveRequest],
    ts: NDArray[np.float64] | None,
    dense: bool,
    solver_stats: bool,
) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    for key in sorted(requests):
        req = requests[key]
        hasher.update(key.encode())
        hasher.update(_quantity_bytes(req.what))
        if req.ts is not None:
            hasher.update(np.ascontiguousarray(req.ts, dtype=np.float64).tobytes())
        else:
            hasher.update(b"nots")
    if ts is not None:
        hasher.update(np.ascontiguousarray(ts, dtype=np.float64).tobytes())
    else:
        hasher.update(b"nots")
    hasher.update(b"d1" if dense else b"d0")
    hasher.update(b"s1" if solver_stats else b"s0")
    return hasher.digest()


@dataclass(frozen=True, slots=True, eq=False)
class SavePlan:
    """What to keep from a solve.

    An empty :attr:`requests` mapping is the ``EVERYTHING`` sentinel:
    :meth:`CompiledModel.expand` fills compartments, every flow, and every
    captured grouped rate. There is exactly one code path below ``expand``.
    """

    requests: Mapping[str, SaveRequest] = field(default_factory=dict)
    ts: NDArray[np.float64] | None = None
    dense: bool = False
    solver_stats: bool = True
    _digest: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_digest",
            _plan_digest(self.requests, self.ts, self.dense, self.solver_stats),
        )

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SavePlan):
            return NotImplemented
        return self._digest == other._digest

    def flow_reads(self) -> frozenset[str]:
        """Return flow names this plan materialises (directly, or read by a saved expression)."""
        names: set[str] = set()
        for req in self.requests.values():
            match req.what:
                case FlowMass(flow=flow):
                    names.update(flow_names(flow))
                case SavedExpr(expr=expr):
                    names |= _flow_refs(expr)
                case _:
                    pass
        return frozenset(names)


EVERYTHING = SavePlan()


@dataclass(frozen=True, slots=True)
class OutputShape:
    """Shape and byte footprint of one saved quantity."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


@dataclass(frozen=True, slots=True)
class PlanDescription:
    """Result of :meth:`CompiledModel.describe` — shapes without solving."""

    outputs: tuple[OutputShape, ...]
    n_saves: int
    total_nbytes: int

    def __str__(self) -> str:
        lines = [f"PlanDescription(n_saves={self.n_saves}, total={self.total_nbytes:,} B)"]
        for out in self.outputs:
            lines.append(f"  {out.key}: shape={out.shape} dtype={out.dtype} ({out.nbytes:,} B)")
        return "\n".join(lines)
