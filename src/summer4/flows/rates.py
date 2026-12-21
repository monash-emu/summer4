"""Lazy rate expressions, flow references, and adjustments."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Protocol,
    cast,
    get_type_hints,
    overload,
)

import numpy as np

from summer4.enums import coerce_strenum
from summer4.flows._stage_markers import Post, Run, Step
from summer4.properties import Property
from summer4.selectors import (
    Absent,
    And,
    Dest,
    Everything,
    IsIn,
    Not,
    Nothing,
    Or,
    Present,
    Selector,
    Source,
)
from summer4.time import CalendarRule, ReduceHow, ReduceHowArg, TimeGrouping, When

if TYPE_CHECKING:
    import jax

    from summer4.flows.compiled import GroupedRate
    from summer4.jax.propertydata import PropertyData
    from summer4.results.output import Output
    from summer4.results.plan import Quantity

# What ``as_rate`` turns into a constant: Python and NumPy scalars and arrays (not a JAX array).
type Number = float | np.generic | np.ndarray[Any, Any]
type Operand = float | np.ndarray[Any, Any] | np.generic | jax.Array
# A value already evaluated (not a rate node): the helpers apply the function to it at once.
type EvaluatedValue = np.ndarray[Any, Any] | jax.Array | GroupedRate | PropertyData
type FlowReduce = Literal["identity", "sum"] | tuple[Literal["sum_by"], str]
type Adjustment = Multiply | Overwrite | Transform
type AdjustSpec = Sequence[Adjustment | RateOps[Step] | Number] | None


class InterpKind(StrEnum):
    """Interpolation shapes for :class:`Interp` and :class:`TableInterp`.

    Prefer these members at call sites. Bare strings such as ``"linear"`` are
    still accepted and coerced.
    """

    LINEAR = "linear"
    SIGMOIDAL = "sigmoidal"
    STEP = "step"


type InterpKindArg = InterpKind | str

# Extension point for rate nodes defined outside ``summer4.flows`` (e.g. epi).
_RATE_EVALUATORS: dict[type, Callable[..., Any]] = {}


def register_rate_eval[T](cls: type[T]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an evaluator for a :class:`RateOps` subclass defined elsewhere.

    ``cls`` **must** define ``__rate_bytes__(self) -> bytes``, returning a stable
    encoding of every field that changes the node's numerics. The digest built
    from it is both :meth:`CompiledModel.__hash__` and :meth:`__eq__`, and the
    model is a static argument to :func:`jax.jit`: two models whose custom nodes
    encode to the same bytes share a compiled program, so a node that omits a
    field silently returns another model's numbers. Registration therefore
    rejects a class without the dunder, at import time rather than at run time.

    Raises:
        TypeError: if ``cls`` does not define a callable ``__rate_bytes__``.
    """
    if not callable(getattr(cls, "__rate_bytes__", None)):
        raise TypeError(
            f"{cls.__name__} cannot be registered as a rate node: it must define "
            "__rate_bytes__(self) -> bytes, a stable encoding of every field that "
            "affects the node's value. Without it two models differing only in "
            f"{cls.__name__}'s fields would compare equal and share a jax.jit "
            "cache entry."
        )

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _RATE_EVALUATORS[cls] = fn
        return fn

    return decorator


class RateOps[S: Post]:
    """Arithmetic and post-op mixin for rate expression nodes.

    Every node has a stage (``run < step < post``). The sixteen post-op methods
    (:data:`~summer4.results.expr.POST_METHODS`) build a
    :class:`~summer4.results.expr.PostOp` and apply to a post-stage expression
    (``outputs.ref(name)``, a save spec's chain) or a step-stage one
    (``(Param("b") * Time()).cumulative_integral()``): assigning the result to an
    :class:`~summer4.results.outputset.OutputSet` saves the step-stage receiver
    first. A run-stage receiver, a constant, has no time axis and raises. Whenever an
    operand of an operator, NumPy ufunc or math function is post-stage or a save
    spec, every operand is coerced with :func:`~summer4.results.expr.as_post`, so a
    plain number or array reaches the evaluation exactly as written.
    """

    # Ahead of ndarray's own operators, so ``ndarray * ref`` reaches
    # ``__array_ufunc__`` rather than an object-array loop.
    __array_priority__: ClassVar[int] = 1000

    # Operators. The stage of the result is the join of the operands' stages: a number or an
    # array has no stage of its own, so it keeps the receiver's. A save spec on the other
    # side reaches its own reflected operator (``plan.py``), which returns a post node.
    @overload
    def __add__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]: ...
    @overload
    def __add__[S1: Post, S2: Post](self: RateOps[S1], other: RateOps[S2]) -> RateOps[S1 | S2]: ...
    def __add__(self, other: object) -> RateOps[Any]:
        return _arith("add", self, other)

    def __radd__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]:
        return _arith("add", other, self)

    @overload
    def __sub__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]: ...
    @overload
    def __sub__[S1: Post, S2: Post](self: RateOps[S1], other: RateOps[S2]) -> RateOps[S1 | S2]: ...
    def __sub__(self, other: object) -> RateOps[Any]:
        return _arith("sub", self, other)

    def __rsub__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]:
        return _arith("sub", other, self)

    @overload
    def __mul__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]: ...
    @overload
    def __mul__[S1: Post, S2: Post](self: RateOps[S1], other: RateOps[S2]) -> RateOps[S1 | S2]: ...
    def __mul__(self, other: object) -> RateOps[Any]:
        return _arith("mul", self, other)

    def __rmul__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]:
        return _arith("mul", other, self)

    @overload
    def __truediv__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]: ...
    @overload
    def __truediv__[S1: Post, S2: Post](
        self: RateOps[S1], other: RateOps[S2]
    ) -> RateOps[S1 | S2]: ...
    def __truediv__(self, other: object) -> RateOps[Any]:
        return _arith("div", self, other)

    def __rtruediv__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]:
        return _arith("div", other, self)

    @overload
    def __pow__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]: ...
    @overload
    def __pow__[S1: Post, S2: Post](self: RateOps[S1], other: RateOps[S2]) -> RateOps[S1 | S2]: ...
    def __pow__(self, other: object) -> RateOps[Any]:
        return _arith("pow", self, other)

    def __rpow__[S1: Post](self: RateOps[S1], other: Operand) -> RateOps[S1]:
        return _arith("pow", other, self)

    def __neg__[S1: Post](self: RateOps[S1]) -> RateOps[S1]:
        return UnaryOp("neg", as_rate(self))

    def __abs__[S1: Post](self: RateOps[S1]) -> RateOps[S1]:
        return UnaryOp("abs", as_rate(self))

    def __getitem__(self, key: str | int) -> RateOps[S]:
        """One field or element of this expression's value, as an :class:`Item`.

        ``defer(f)(...)["x"]`` is the node :func:`field_refs` builds for ``x``.
        :class:`FieldRef` overrides this to extend its parameter path.
        """
        return Item(self, key)

    def __iter__(self) -> Iterator[Any]:
        raise TypeError(
            f"{type(self).__name__} is a lazy expression and cannot be iterated. "
            "Index a field with Param('x')['name'], or evaluate the expression first."
        )

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        from summer4.flows.algebra import dispatch_ufunc

        return dispatch_ufunc(ufunc, method, inputs, kwargs, mode="symbolic")

    def __array_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        from summer4.flows.algebra import dispatch_array_function

        return dispatch_array_function(func, types, args, kwargs, mode="symbolic")

    # --- post-ops: the Output methods, applied after the solve -------------------------

    def _post_call(self, method: str, /, *args: Any, **kwargs: Any) -> RateOps[Post]:
        from summer4.flows.stages import rate_stage
        from summer4.results.expr import PostOp

        stage = rate_stage(self)
        if stage == "run":
            raise TypeError(
                f"{method}() applies to an output or to an expression that depends on time, "
                f"state or flows. This expression is {stage} stage: a constant has no time "
                "axis."
            )
        return PostOp(method, self, args=args, kwargs=tuple(kwargs.items()))

    def select(self: RateOps[Post], sel: Any) -> RateOps[Post]:
        """Rows matching ``sel``; see :meth:`~summer4.results.output.Output.select`."""
        return self._post_call("select", sel)

    def sum_by(self: RateOps[Post], *props: Any, side: Any = None) -> RateOps[Post]:
        """Sum across the strata, keeping time and ``props``; see :meth:`Output.sum_by`."""
        if side is None:
            return self._post_call("sum_by", *props)
        return self._post_call("sum_by", *props, side=side)

    def rolling(
        self: RateOps[Post],
        window: int,
        *,
        how: Any = "mean",
        center: bool = False,
        min_periods: int | None = None,
    ) -> RateOps[Post]:
        """Rolling window over time; see :meth:`Output.rolling`."""
        return self._post_call("rolling", window, how=how, center=center, min_periods=min_periods)

    def cumsum(self: RateOps[Post], *, start: Any = None, end: Any = None) -> RateOps[Post]:
        """Running sum of amounts per interval; see :meth:`Output.cumsum`."""
        return self._post_call("cumsum", start=start, end=end)

    def cumulative_integral(
        self, *, start: Any = None, end: Any = None, method: Literal["trapezoid"] = "trapezoid"
    ) -> RateOps[Post]:
        """Running integral of a rate; see :meth:`Output.cumulative_integral`."""
        return self._post_call("cumulative_integral", start=start, end=end, method=method)

    def midpoint(self: RateOps[Post]) -> RateOps[Post]:
        """Midpoint of each save interval; see :meth:`Output.midpoint`."""
        return self._post_call("midpoint")

    def integrate_intervals(
        self: RateOps[Post], method: Literal["trapezoid", "simpson"] = "trapezoid"
    ) -> RateOps[Post]:
        """Integral over each save interval; see :meth:`Output.integrate_intervals`."""
        return self._post_call("integrate_intervals", method)

    def integrate(
        self: RateOps[Post], method: Literal["trapezoid", "simpson"] = "trapezoid"
    ) -> RateOps[Post]:
        """Integral over the whole run; see :meth:`Output.integrate`."""
        return self._post_call("integrate", method)

    def at(self: RateOps[Post], when: Any) -> RateOps[Post]:
        """Value at the save time nearest ``when``; drops ``time``. See :meth:`Output.at`."""
        return self._post_call("at", when)

    def at_times(self: RateOps[Post], ts: Any) -> RateOps[Post]:
        """Values at the save times nearest ``ts``; see :meth:`Output.at_times`."""
        return self._post_call("at_times", ts)

    def between(self: RateOps[Post], t0: When, t1: When) -> RateOps[Post]:
        """Slice the time axis to ``[t0, t1]``; see :meth:`Output.between`."""
        return self._post_call("between", t0, t1)

    def reduce_by(
        self: RateOps[Post], grouping: TimeGrouping, how: ReduceHowArg = ReduceHow.SUM
    ) -> RateOps[Post]:
        """Segment-reduce along time with a :class:`TimeGrouping`; see :meth:`Output.reduce_by`."""
        return self._post_call("reduce_by", grouping, how=how)

    def resample(
        self: RateOps[Post], rule: CalendarRule, how: ReduceHowArg = ReduceHow.SUM
    ) -> RateOps[Post]:
        """Reduce along time by a calendar rule or factor; see :meth:`Output.resample`."""
        return self._post_call("resample", rule, how=how)

    def array(self: RateOps[Post]) -> RateOps[Post]:
        """The evaluated values as a plain array; see :meth:`Output.array`.

        The node evaluates to an array, not an ``Output``. It combines with
        numbers, other arrays, ``Param`` expressions, NumPy ufuncs and
        ``defer``; :meth:`with_values` gives it an output's axes again.
        """
        return self._post_call("array")

    def scalar(self: RateOps[Post]) -> RateOps[Post]:
        """Like :meth:`array`, for a 0-d output; checks the shape is ``()``."""
        return self._post_call("scalar")

    def with_values(self: RateOps[Post], values: object) -> RateOps[Post]:
        """This output's times, dims and map with ``values``; see :meth:`Output.with_values`."""
        from summer4.results.expr import as_post

        return self._post_call("with_values", as_post(values))


def _arith(op: str, left: object, right: object) -> BinOp[Any]:
    """The binary node for an operator: ``as_post`` on both sides when either is post-stage."""
    post = _post_operands(left, right)
    if post is not None:
        return BinOp(op, post[0], post[1])
    return BinOp(op, as_rate(left), as_rate(right))


def _post_operands(*operands: object) -> tuple[RateOps[Any], ...] | None:
    """Every operand as a post-capable expression, if any operand is post-stage.

    An operand is post-stage when it is a :class:`RateOps` of stage ``"post"`` or
    a save spec. The result applies :func:`~summer4.results.expr.as_post` to
    every operand (so a number or array becomes a :class:`~summer4.results.expr.PostValue`
    as written); ``None`` means no operand is post-stage and the caller keeps its
    ordinary rate-expression behaviour. This is the single coercion rule behind the
    operators, :func:`_unary`, :func:`_binary`, :func:`clip` and the NumPy dispatch.
    """
    from summer4.results.expr import _SAVE_SPECS, as_post, node_stage

    stages: dict[int, Any] = {}  # one identity-memoised walk per call: shared nodes cost once
    for operand in operands:
        if isinstance(operand, _SAVE_SPECS) or (
            isinstance(operand, RateOps) and node_stage(operand, stages) == "post"
        ):
            return tuple(as_post(value) for value in operands)
    return None


@dataclass(frozen=True, slots=True)
class Const(RateOps[Run]):
    """Literal scalar rate."""

    value: float


@dataclass(frozen=True, slots=True)
class Time(RateOps[Step]):
    """The current model time, usable anywhere a rate expression is.

    Field-less on purpose: every instance compares and hashes equal, so two
    models built from separately-constructed ``Time()`` nodes share a jit
    cache entry. Offset with arithmetic (``Time() - t0``), not a field.
    """


@dataclass(frozen=True, slots=True)
class Interp[S: Post](RateOps[S]):
    """Interpolation between knots, evaluated at a rate expression.

    ``breakpoints`` and ``values`` are rate expressions (length fixed at
    construct time) so knot times and heights may calibrate via
    :class:`FieldRef`. Outside the breakpoint range,
    :func:`jax.numpy.interp` (and the step / sigmoidal evaluators) clamp to
    the end values — they do not extrapolate. Evaluated breakpoints must
    remain strictly increasing; they are not sorted at runtime.
    """

    kind: InterpKindArg
    breakpoints: tuple[RateOps[S], ...]
    values: tuple[RateOps[S], ...]
    arg: RateOps[S]
    sharpness: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "kind",
            coerce_strenum(InterpKind, self.kind, what="Interp kind"),
        )


@dataclass(frozen=True, slots=True)
class GaussianPulse[S: Post](RateOps[S]):
    """``height * exp(-0.5 * ((arg - centre) / width)**2)``."""

    arg: RateOps[S]
    centre: RateOps[S]
    width: RateOps[S]
    height: RateOps[S]


@dataclass(frozen=True, slots=True)
class FieldRef(RateOps[Run]):
    """Lazy path into the prepared parameters (``Param(name)`` is a one-step path)."""

    path: tuple[str, ...]

    def __getattr__(self, name: str) -> FieldRef:
        if name.startswith("_"):
            raise AttributeError(name)
        return FieldRef((*self.path, name))

    def __getitem__(self, name: str | int) -> FieldRef:
        """Extend the path: ``Param("x")["at"]``, the spelling for a name :class:`RateOps` owns.

        ``Param("x").at`` is the post-op method, not a path; use ``["at"]`` for a
        parameter field called ``at``, ``select``, ``array`` and so on.
        """
        if not isinstance(name, str):
            raise TypeError(
                f"A parameter path is extended with a str field name, got {type(name).__name__}."
            )
        return FieldRef((*self.path, name))


def Param(name: str) -> FieldRef:
    """Named parameter: thin alias for ``FieldRef((name,))``.

    Resolves against a plain dict or NamedTuple params the same way a
    one-element :class:`FieldRef` path already does.
    """
    return FieldRef((name,))


@dataclass(frozen=True, slots=True)
class Params(RateOps[Run]):
    """The whole prepared parameter object (run stage).

    Pass it to :func:`defer` to compute several values from the parameters at
    once: ``defer(f)(Params(), y=StateArray(), t=Time())``. Field-less, like
    :class:`Time`: every instance compares equal.
    """


@dataclass(frozen=True, slots=True)
class StateArray(RateOps[Step]):
    """The raw compartment array at the current step (step stage).

    The array a vector-field call integrates, with compartments on the last
    axis in :class:`~summer4.propertymap.PropertyMap` row order. Field-less.
    """


@dataclass(frozen=True, slots=True)
class Item[S: Post](RateOps[S]):
    """One field or element of ``arg``'s value: ``getattr`` for a str key, else ``[key]``.

    A str key reads an attribute (a NamedTuple field) and falls back to
    ``value[key]`` for a mapping. Its stage is ``arg``'s. Built by
    :func:`field_refs`.
    """

    arg: RateOps[S]
    key: str | int


@dataclass(frozen=True, slots=True)
class FlowRef(RateOps[Step]):
    """Reference to another flow's already-computed contribution."""

    name: str
    reduce: FlowReduce = "identity"

    def sum_by(self, *props: Property | str, side: Any = None) -> FlowRef:
        """Sum this flow's contribution across its edges, keeping ``props``' traits.

        ``sum_by()`` is one scalar; ``sum_by(age)`` one value per age (a
        :class:`~summer4.flows.compiled.GroupedRate`). Like every rate expression it
        is evaluated at each instant of the solve, so "one scalar" is the total at
        that instant, not a summary over time. A rate node is grouped by at most one
        property, so pass none or one. ``side`` belongs to the post-solve
        :meth:`RateOps.sum_by` and is refused here.
        """
        if side is not None:
            raise TypeError("FlowRef.sum_by() takes no side=; that is for an output's sum_by.")
        if not props:
            return FlowRef(self.name, reduce="sum")
        if len(props) > 1:
            raise ValueError("FlowRef.sum_by() keeps at most one property in a rate expression.")
        prop = props[0]
        name = prop.name if isinstance(prop, Property) else prop
        return FlowRef(self.name, reduce=("sum_by", name))


@dataclass(frozen=True, slots=True)
class UnaryOp[S: Post](RateOps[S]):
    """Pointwise unary operation on one rate expression."""

    op: str
    arg: RateOps[S]

    def __post_init__(self) -> None:
        from summer4.flows.algebra import canonical_op, resolve_op

        canonical = canonical_op(self.op)
        resolve_op(canonical)
        if canonical != self.op:
            object.__setattr__(self, "op", canonical)


@dataclass(frozen=True, slots=True)
class BinOp[S: Post](RateOps[S]):
    """Binary arithmetic on two rate expressions."""

    op: str
    left: RateOps[S]
    right: RateOps[S]

    def __post_init__(self) -> None:
        from summer4.flows.algebra import canonical_op, resolve_op

        canonical = canonical_op(self.op)
        resolve_op(canonical)
        if canonical != self.op:
            object.__setattr__(self, "op", canonical)


@dataclass(frozen=True, slots=True, init=False)
class Reduce(RateOps[Step]):
    """Number of individuals in the compartments matching ``where`` (a scalar), or per group.

    ``Reduce(where=sel)`` is the total of all compartments matching ``sel``: one
    scalar at each instant the rate is evaluated (it tracks the state over the
    run), like ``FlowRef.sum_by()``. Multiply it by a rate to get "rate x
    number of individuals in matching compartments", the core of mass-action
    models: predation (``Param("a") * Reduce(where=species["predator"])``), births
    and crowding. ``Reduce()`` is the whole population.

    ``Reduce(age, where=sel)`` instead sums into one value per trait of ``age`` (a
    :class:`~summer4.flows.compiled.GroupedRate`). ``where`` means KEEP: only
    compartments matching ``sel`` are summed. That is the opposite polarity of
    :meth:`PropertyData.where`, which *replaces* matches — use
    :meth:`PropertyData.keep` for the same keep-shaped reading on a
    :class:`PropertyData`.

    A grouped ``Reduce`` used as a rate is aligned to the source compartment's own
    group, so ``Reduce(species, where=species["predator"])`` as a rate on prey is 0;
    use the scalar form for "number of predators".
    """

    group_by: Property | str | None
    where: Selector | None = None

    def __init__(
        self,
        group_by: Property | str | None = None,
        where: Selector | None = None,
    ) -> None:
        object.__setattr__(self, "group_by", group_by)
        object.__setattr__(self, "where", where)


@dataclass(frozen=True, slots=True)
class Capture(RateOps[Step]):
    """Evaluate ``inner`` (typically a :class:`GroupedRate`) and stash it by name.

    Saved via :class:`~summer4.results.plan.GroupedOutput` so a grouped
    quantity is inspectable as a properly-dimensioned output without
    re-slicing a broadcast array.
    """

    name: str
    inner: RateOps[Step]


@dataclass(frozen=True)
class Named:
    """A callable with a stable digest key. ``named(fn, name)`` builds one.

    Every hook that takes a callable accepts a ``Named``: :class:`Transform`,
    :func:`defer`, ``prepare_fn`` on
    :meth:`~summer4.flows.compiled.FlowModel.compile`, the callable base value
    of an :class:`~summer4.flows.initial.InitialPopulation`, and the function
    inside a :func:`~summer4.epi.infection.custom_kind`
    (``kind=custom_kind(named(fn, "k"), ...)``).

    ``Named`` forwards every call, with its arguments unchanged, to ``fn``.
    The only difference from the bare function is the jit-cache digest: it
    keys on ``name`` rather than on ``id(fn)``. A rebuilt model whose hook is
    a fresh closure therefore reuses a compiled program instead of missing
    the cache.

    **The contract.** Passing a name asserts that every function given that
    name is the same program. Two functions with different captured values
    must not share a name. If they do, the second model silently returns the
    first model's numbers. This is the same contract as ``defer(fn, name=)``:
    a wrong name is a wrong answer, not a slower run. When in doubt, leave the
    bare function, which is keyed by identity and is always correct.

    Build instances with :func:`named`. Direct construction validates the same
    arguments.

    Raises:
        TypeError: if ``fn`` is not callable, or ``name`` is not a string.
        ValueError: if ``name`` is empty.
    """

    fn: Callable[..., Any]
    name: str

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"named() wraps a callable, got {type(self.fn).__name__}.")
        if not isinstance(self.name, str):
            raise TypeError(f"named() needs a string name, got {type(self.name).__name__}.")
        if not self.name:
            raise ValueError("named() needs a non-empty name.")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def named(fn: Callable[..., Any], name: str) -> Named:
    """Wrap ``fn`` so the jit-cache digest keys on ``name``. See :class:`Named`."""
    return Named(fn, name)


def _callable_key(fn: object) -> str:
    """Digest key for a callable hook: ``n:<name>`` for a :class:`Named`, else its identity."""
    if isinstance(fn, Named):
        return "n:" + fn.name
    return str(id(fn))


@dataclass(frozen=True, slots=True)
class Defer[S: Post = Any](RateOps[S]):
    """Call ``fn`` on evaluated rate arguments. The general escape hatch.

    ``fn`` is called with **traced JAX values**: arrays, or a
    :class:`~summer4.flows.compiled.GroupedRate` /
    :class:`~summer4.jax.propertydata.PropertyData` when an argument evaluates
    to one. It must be traceable under :func:`jax.jit`. Pass every dependency
    as an argument. A value closed over instead is invisible to staging, to
    hoisting and to the digest, and nothing here can catch that.

    **Grouped arguments.** A per-trait argument (a
    :class:`~summer4.data.TableData` interpolation, a grouped ``Reduce``) is a
    ``GroupedRate``. Arithmetic, NumPy ufuncs (``np.exp``, ``np.log``,
    ``np.maximum``, ``np.clip``) and summer4's own math functions
    work on it and keep its grouping, so the result aligns per trait.
    ``jax.numpy`` functions do **not** accept it: JAX would have to unwrap the
    grouping, and its own operators would then drop it silently in the middle
    of an expression (``p * g`` with ``p`` a traced parameter). Calling one
    raises a ``TypeError`` that names the argument. Use the NumPy function, or
    work on ``g.data`` and return ``GroupedRate(result, g.properties)``.

    ``name`` is optional and affects only the jit-cache digest. The default
    key is ``id(fn)``, which keeps two closures with the same source and
    different captured values from sharing a compiled program. If ``fn`` is a
    :func:`named` wrapper, the default key is its name instead. Passing
    ``name=`` asserts that those calls are the same program. A wrong name is
    a wrong answer, not a slower run.

    ``kwargs`` are stored as a key-sorted tuple of pairs so the node stays
    hashable and keyword order does not change it.
    """

    fn: Callable[..., Any]
    args: tuple[RateOps[S], ...]
    kwargs: tuple[tuple[str, RateOps[S]], ...]
    name: str | None = None

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: object,
        name: str | None = None,
        **kwargs: object,
    ) -> None:
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "args", tuple(as_rate(arg) for arg in args))
        object.__setattr__(
            self,
            "kwargs",
            tuple(sorted((key, as_rate(value)) for key, value in kwargs.items())),
        )
        object.__setattr__(self, "name", name)

    def __rate_stage__(self) -> str:
        """The join of its arguments' stages: ``run`` if none is later than run."""
        from summer4.flows.stages import join_stages, rate_stage

        children = (*self.args, *(value for _, value in self.kwargs))
        return join_stages(*(rate_stage(child) for child in children))

    def __rate_children__(self) -> tuple[RateOps[Any], ...]:
        return (*self.args, *(value for _, value in self.kwargs))

    def __flow_refs__(self) -> set[str]:
        refs: set[str] = set()
        for child in self.__rate_children__():
            refs |= _flow_refs(child)
        return refs

    def __field_paths__(self) -> set[tuple[str, ...]]:
        paths: set[tuple[str, ...]] = set()
        for child in self.__rate_children__():
            paths |= _field_paths(child)
        return paths

    def __capture_children__(self) -> tuple[RateOps[Any], ...]:
        return self.__rate_children__()

    def __rate_bytes__(self) -> bytes:
        # Identity, not ``__qualname__``. Every lambda is ``<lambda>``; keying
        # on the name would make two different closures share a jit cache entry
        # and silently return the first one's numbers.
        key = self.name if self.name is not None else _callable_key(self.fn)
        parts = [b"defer", key.encode()]
        for child in self.args:
            parts.append(_rate_bytes(child))
        for key_name, value in self.kwargs:
            parts.append(key_name.encode())
            parts.append(_rate_bytes(value))
        return b"".join(parts)


_GROUPED_JNP = (
    "{fn} received a {kind} ({where}), and something refused it, usually a jax.numpy "
    "function: {err}\n"
    "jax.numpy does not accept summer4's grouped values. Use the NumPy function instead "
    "(np.exp, np.log, np.maximum, np.clip are dispatched and keep the grouping), or work on the "
    "raw array and wrap the answer yourself: GroupedRate(jnp.f(g.data), g.properties)."
)


def _grouped_arguments(args: Sequence[Any], kwargs: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(position, type name)`` of every ``GroupedRate`` / ``PropertyData`` argument."""
    from summer4.flows.compiled import GroupedRate
    from summer4.jax.propertydata import PropertyData

    found: list[tuple[str, str]] = []
    labelled = [(f"argument {i}", v) for i, v in enumerate(args)]
    labelled += [(f"argument {k!r}", v) for k, v in kwargs.items()]
    for label, value in labelled:
        if isinstance(value, (GroupedRate, PropertyData)):
            found.append((label, type(value).__name__))
    return found


@register_rate_eval(Defer)
def _eval_defer(expr: Defer, *, eval_child: Callable[[RateOps[Any]], Any], **_: Any) -> Any:
    """Evaluate ``expr.fn`` on its arguments. The return is aligned like any rate."""
    args = [eval_child(arg) for arg in expr.args]
    kwargs = {key: eval_child(value) for key, value in expr.kwargs}
    try:
        return expr.fn(*args, **kwargs)
    except TypeError as exc:
        grouped = _grouped_arguments(args, kwargs)
        message = str(exc)
        kinds = {kind for _, kind in grouped}
        if not any(kind in message for kind in kinds):
            raise
        name = getattr(expr.fn, "__name__", type(expr.fn).__name__)
        raise TypeError(
            _GROUPED_JNP.format(
                fn=f"defer({name})",
                kind=" / ".join(sorted(kinds)),
                where=", ".join(label for label, _ in grouped),
                err=message.splitlines()[0],
            )
        ) from exc


class _Deferred(Protocol):
    """What :func:`defer` returns: a call that builds a :class:`Defer` of the arguments' stage.

    The stage is the largest of the arguments' stages. A call with only numbers and arrays is
    run-stage; a save spec among the arguments makes it post-stage.
    """

    @overload
    def __call__(self, *args: Operand, **kwargs: Operand) -> Defer[Run]: ...
    @overload
    def __call__[S: Post](
        self, *args: RateOps[S] | Operand, **kwargs: RateOps[S] | Operand
    ) -> Defer[S]: ...
    @overload
    def __call__(
        self,
        *args: RateOps[Any] | Operand | Quantity,
        **kwargs: RateOps[Any] | Operand | Quantity,
    ) -> Defer[Post]: ...


def defer(fn: Callable[..., Any], *, name: str | None = None) -> _Deferred:
    """Wrap ``fn`` so calling it builds a :class:`Defer` node.

    ``defer(f)(Time(), Param("amp"))`` is the documented spelling.
    ``Defer(f, Time(), Param("amp"))`` is the same node. See :class:`Defer`
    for what ``fn`` receives and for what ``name=`` asserts.

    **Post-solve form.** If any argument, positional or keyword, is post-stage
    (an output reference such as ``outputs.ref(name)``, a post-op on one) or a save
    spec, every argument is coerced with :func:`~summer4.results.expr.as_post`
    and the node is a post-stage :class:`Defer` inside an
    :class:`~summer4.results.outputset.OutputSet`. ``fn`` is then called after
    the solve with evaluated values: an :class:`~summer4.results.output.Output`
    for each output argument, and arrays for parameters and constants. A number,
    ``int``, ``bool`` or array argument reaches ``fn`` as written (type and
    dtype). It may use NumPy or JAX; under ``jax.jit`` those values are traced.

    .. code-block:: python

        outputs["notified"] = defer(delayed)(outputs.ref("incidence"), Param("delay"))

    **Return contract.** The result of ``fn`` must be one of:

    - an :class:`~summer4.results.output.Output`, returned as is;
    - an array with the data shape of the first :class:`~summer4.results.output.Output`
      argument, wrapped with that argument's times and dims.

    Any other shape raises :class:`TypeError`, naming ``fn`` and both shapes. When no
    argument evaluates to an ``Output`` (only plain arrays from
    :meth:`RateOps.array`, parameters and constants),
    the value of ``fn`` is returned as is: an array-valued node.

    ``Defer(f, outputs.ref(...))`` called directly takes the reference as it is, but
    does not coerce plain numbers to post values; use ``defer(f)(...)`` for that.

    **Grouped arguments (rate form).** A per-trait argument arrives as a
    :class:`~summer4.flows.compiled.GroupedRate`. Use NumPy functions on it
    (``np.exp(-p * g)``); they keep the grouping. A ``jax.numpy`` function on it
    raises a ``TypeError`` naming the argument; see :class:`Defer`.
    """

    def wrapped(*args: object, **kwargs: object) -> Defer[Any]:
        post = _post_operands(*args, *kwargs.values())
        if post is None:
            return Defer(fn, *args, name=name, **kwargs)
        coerced = dict(zip(kwargs, post[len(args) :], strict=True))
        return Defer(fn, *post[: len(args)], name=name, **coerced)

    return wrapped


@dataclass(frozen=True, slots=True)
class ArrayConst(RateOps[Run]):
    """Literal array rate (e.g. a static mixing matrix)."""

    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", np.asarray(self.value, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class TableInterp(RateOps[Step]):
    """Interpolate every column of a ``(T, K)`` table at one argument.

    ``times`` and ``values`` are literal arrays (:class:`ArrayConst`), not one
    node per knot, so the traced program does not grow with ``T`` or ``K``.
    The result is a :class:`~summer4.flows.compiled.GroupedRate` over ``over``,
    in trait order. Outside the time range the value clamps to the end column
    — it does not extrapolate.

    For ``kind=InterpKind.STEP``, ``values`` has one more row than ``times``: the
    leading row is the value before the first time, matching
    :func:`~summer4.timevarying.step`. :meth:`summer4.data.TableData.interp`
    prepends that row. ``linear`` and ``sigmoidal`` have one row per time.
    """

    kind: InterpKindArg
    times: ArrayConst
    values: ArrayConst
    over: Property
    arg: RateOps[Step] = Time()
    sharpness: float = 1.0

    def __post_init__(self) -> None:
        resolved = coerce_strenum(InterpKind, self.kind, what="TableInterp kind")
        object.__setattr__(self, "kind", resolved)
        times = np.asarray(self.times.value, dtype=np.float64).reshape(-1)
        values = np.asarray(self.values.value, dtype=np.float64)
        if times.size < 1:
            raise ValueError("TableInterp requires at least one time.")
        if values.ndim != 2:
            raise ValueError(
                f"TableInterp values must have shape (n_times, n_traits), got {values.shape}."
            )
        n_traits = len(self.over.traits)
        if values.shape[1] != n_traits:
            raise ValueError(
                f"TableInterp has {values.shape[1]} columns but property {self.over.name!r} "
                f"has traits {self.over.traits}."
            )
        if resolved is InterpKind.STEP:
            if values.shape[0] != times.size + 1:
                raise ValueError(
                    "step TableInterp requires len(values) == len(times) + 1; "
                    f"got {values.shape[0]} vs {times.size} + 1."
                )
        else:
            if times.size < 2:
                raise ValueError(f"{resolved.value} TableInterp requires at least two times.")
            if values.shape[0] != times.size:
                raise ValueError(
                    f"{resolved.value} TableInterp requires one value row per time; "
                    f"got {values.shape[0]} rows and {times.size} times."
                )
        if times.size >= 2 and bool(np.any(np.diff(times) <= 0)):
            raise ValueError("TableInterp times must be strictly increasing.")
        object.__setattr__(self, "sharpness", float(self.sharpness))


@dataclass(frozen=True, slots=True)
class Lookup[S: Post = Any](RateOps[S]):
    """Gather one row of a table along its first axis.

    ``index`` is typically ``floor(Time() - year0)``. With ``clamp=True``
    (the default) the index is clipped into ``[0, n_rows - 1]`` before
    :func:`jax.numpy.take`, so a time outside the table holds the end row.
    A ``(n_years, K, K)`` table therefore yields a ``(K, K)`` matrix, which
    is what :class:`~summer4.epi.mixing.MixingMatrix` evaluates.

    ``table`` is any rate expression that evaluates to an array: a parameter
    (``Param("mixing")``), an array literal, or a value computed from the
    parameters. A table that reads only parameters is evaluated once per run
    (it is hoisted), so a stack built from parameters needs no ``prepare_fn``::

        S = field_refs(defer(build_stack)(Params()), Stacks)
        matrix = Lookup(S.mixing, floor(Time() - 1850.0))

    Raises:
        TypeError: if ``table`` is a scalar.
    """

    table: RateOps[S]
    index: RateOps[S]
    clamp: bool = True

    def __init__(self, table: object, index: object, *, clamp: bool = True) -> None:
        resolved = as_rate(table)
        if isinstance(resolved, Const):
            raise TypeError(
                "Lookup table must be an array-valued rate expression (a Param, an array, or "
                f"a value computed from the parameters), got the scalar {resolved.value!r}."
            )
        object.__setattr__(self, "table", resolved)
        object.__setattr__(self, "index", as_rate(index))
        object.__setattr__(self, "clamp", bool(clamp))


@dataclass(frozen=True, slots=True)
class Multiply:
    """Multiply the previous aligned rate by ``value`` (optional ``where`` mask)."""

    value: RateOps[Step]
    where: Selector | None = None
    precedence: int | None = None

    def __init__(
        self,
        value: RateOps[Step] | Number,
        where: Selector | None = None,
        precedence: int | None = None,
    ) -> None:
        object.__setattr__(self, "value", as_rate(value))
        object.__setattr__(self, "where", where)
        object.__setattr__(self, "precedence", precedence)


@dataclass(frozen=True, slots=True)
class Overwrite:
    """Replace the previous aligned rate with ``value`` (optional ``where`` mask)."""

    value: RateOps[Step]
    where: Selector | None = None
    precedence: int | None = None

    def __init__(
        self,
        value: RateOps[Step] | Number,
        where: Selector | None = None,
        precedence: int | None = None,
    ) -> None:
        object.__setattr__(self, "value", as_rate(value))
        object.__setattr__(self, "where", where)
        object.__setattr__(self, "precedence", precedence)


@dataclass(frozen=True, slots=True)
class Transform:
    """Call ``fn(prev, *args)`` on the previous aligned rate."""

    fn: Callable[..., Any]
    args: tuple[RateOps[Step], ...]
    where: Selector | None = None
    precedence: int | None = None

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: RateOps[Step] | Number,
        where: Selector | None = None,
        precedence: int | None = None,
    ) -> None:
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "args", tuple(as_rate(arg) for arg in args))
        object.__setattr__(self, "where", where)
        object.__setattr__(self, "precedence", precedence)


def adjustment_level(adj: Adjustment) -> int:
    """Return the evaluation level for ``adj`` (``precedence`` or kind default)."""
    if adj.precedence is not None:
        return adj.precedence
    if isinstance(adj, Overwrite):
        return 0
    if isinstance(adj, Multiply):
        return 1
    return 2


def canonical_adjustments(adjust: tuple[Adjustment, ...]) -> tuple[Adjustment, ...]:
    """Stable-sort adjustments by ``(level, declaration index)``."""
    order = sorted(range(len(adjust)), key=lambda i: (adjustment_level(adjust[i]), i))
    return tuple(adjust[i] for i in order)


def _is_namedtuple_class(schema: type) -> bool:
    return (
        isinstance(schema, type)
        and issubclass(schema, tuple)
        and isinstance(getattr(schema, "_fields", None), tuple)
    )


def _field_annotations(schema: type) -> dict[str, Any]:
    try:
        return get_type_hints(schema)
    except (NameError, TypeError, AttributeError):
        return dict(getattr(schema, "__annotations__", {}))


def _nested_schema(schema: type, field: str) -> type | None:
    """Return the NamedTuple class annotated on ``field``, if any."""
    raw: object = _field_annotations(schema).get(field)
    if raw is None:
        raw = getattr(schema, "__annotations__", {}).get(field)
    if isinstance(raw, str):
        module = sys.modules.get(getattr(schema, "__module__", ""))
        if module is not None:
            raw = getattr(module, raw, raw)
    if isinstance(raw, type) and _is_namedtuple_class(raw):
        return raw
    return None


def _field_ref_tree(schema: type, prefix: tuple[str, ...]) -> Any:
    values: list[Any] = []
    fields = cast(tuple[str, ...], cast(Any, schema)._fields)
    for name in fields:
        path = (*prefix, name)
        nested = _nested_schema(schema, name)
        if nested is not None:
            values.append(_field_ref_tree(nested, path))
        else:
            values.append(FieldRef(path))
    return schema(*values)


def _item_tree(schema: type, root: RateOps[Any]) -> Any:
    values: list[Any] = []
    fields = cast(tuple[str, ...], cast(Any, schema)._fields)
    for name in fields:
        node = Item(root, name)
        nested = _nested_schema(schema, name)
        values.append(_item_tree(nested, node) if nested is not None else node)
    return schema(*values)


def field_refs[T: NamedTuple](expr: RateOps[Any], schema: type[T]) -> T:
    """A ``schema`` of rate nodes, one per field of ``expr``'s value.

    Nested NamedTuple field annotations become nested trees, so a bundle like
    ``D.migration.baseline`` is one node. The return is annotated as ``schema``
    so IDEs complete only its fields; the runtime values are rate nodes.

    With ``expr`` a :class:`Params`, each node is the parameter's
    :class:`FieldRef`, so ``field_refs(Params(), Rates).beta`` is
    ``Param("beta")``: typed parameter access. Any other ``expr`` gives
    :class:`Item` nodes reading its value, which is how one computation feeds
    many rates::

        D = field_refs(defer(f)(Params(), y=StateArray(), t=Time()), Derived)
        model.add_flow(TransitionFlow("infection", s, i, D.foi))

    ``f`` then runs once per vector-field call however many rates read ``D``,
    and a ``defer`` of parameters alone is evaluated once per run.
    """
    if not _is_namedtuple_class(schema):
        raise TypeError(f"field_refs expects a NamedTuple class, got {schema!r}.")
    if not isinstance(expr, RateOps):
        raise TypeError(f"field_refs expects a rate expression, got {type(expr).__name__}.")
    if isinstance(expr, Params):
        return cast(T, _field_ref_tree(schema, ()))
    return cast(T, _item_tree(schema, expr))


def as_rate(value: object) -> RateOps[Any]:
    """Coerce a scalar, array, save spec or rate node into a :class:`RateOps` expression.

    A save spec (``Compartments()``, ``FlowMass(...)``, ...) becomes the post-stage
    leaf :class:`~summer4.results.expr.Saved`.
    """
    if isinstance(value, RateOps):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return Const(float(value))
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return Const(float(value))
        return ArrayConst(value)
    from summer4.results.expr import _SAVE_SPECS, Saved

    if isinstance(value, _SAVE_SPECS):
        return Saved(value)
    raise TypeError(f"Cannot use {type(value).__name__} as a flow rate.")


def _is_value(value: object) -> bool:
    """True when ``value`` is already evaluated, not a rate-tree node.

    Python scalars stay symbolic (``tanh(0.5)`` is a node). Arrays, grouped
    rates, property data and outputs are applied immediately, which is how a
    parameter array inside a jitted loss meets the same operator a rate tree
    uses.
    """
    if value is None or isinstance(value, RateOps):
        return False
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return False
    import jax

    from summer4.flows.compiled import GroupedRate
    from summer4.jax.propertydata import PropertyData
    from summer4.results.output import Output

    return isinstance(value, (Output, GroupedRate, PropertyData, np.ndarray, jax.Array))


_MIXED_EXPR = (
    "Cannot combine an evaluated value with an unevaluated rate expression. "
    "Evaluate parameter-only expressions with eval_closed(expr, params)."
)


def _apply_value_unary(op: str, arg: object) -> Any:
    from summer4.flows.algebra import apply_unary
    from summer4.results.output import Output

    if isinstance(arg, Output):
        return arg._map_unary(op)
    return apply_unary(op, arg)


def _apply_value_binary(op: str, left: object, right: object) -> Any:
    from summer4.flows.algebra import apply_binary
    from summer4.results.output import Output

    if isinstance(left, RateOps) or isinstance(right, RateOps):
        raise TypeError(_MIXED_EXPR)
    if isinstance(left, Output) or isinstance(right, Output):
        return Output._combine(left, right, op)
    return apply_binary(op, left, right)


def _unary(op: str, arg: object) -> Any:
    post = _post_operands(arg)
    if post is not None:
        return UnaryOp(op, post[0])
    if _is_value(arg):
        return _apply_value_unary(op, arg)
    return UnaryOp(op, as_rate(arg))


def _binary(op: str, left: object, right: object) -> Any:
    post = _post_operands(left, right)
    if post is not None:
        return BinOp(op, post[0], post[1])
    if _is_value(left) or _is_value(right):
        return _apply_value_binary(op, left, right)
    return BinOp(op, as_rate(left), as_rate(right))


@overload
def exp[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def exp(arg: Quantity) -> RateOps[Post]: ...
@overload
def exp(arg: float) -> RateOps[Run]: ...
@overload
def exp(arg: Output) -> Output: ...
@overload
def exp(arg: EvaluatedValue) -> Any: ...
def exp(arg: object) -> Any:
    """Exponential. A rate node, or the value if ``arg`` is already evaluated."""
    return _unary("exp", arg)


@overload
def log[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def log(arg: Quantity) -> RateOps[Post]: ...
@overload
def log(arg: float) -> RateOps[Run]: ...
@overload
def log(arg: Output) -> Output: ...
@overload
def log(arg: EvaluatedValue) -> Any: ...
def log(arg: object) -> Any:
    """Natural log. A rate node, or the value if ``arg`` is already evaluated."""
    return _unary("log", arg)


@overload
def tanh[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def tanh(arg: Quantity) -> RateOps[Post]: ...
@overload
def tanh(arg: float) -> RateOps[Run]: ...
@overload
def tanh(arg: Output) -> Output: ...
@overload
def tanh(arg: EvaluatedValue) -> Any: ...
def tanh(arg: object) -> Any:
    """Hyperbolic tangent. A rate node, or the value if ``arg`` is already evaluated."""
    return _unary("tanh", arg)


@overload
def sqrt[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def sqrt(arg: Quantity) -> RateOps[Post]: ...
@overload
def sqrt(arg: float) -> RateOps[Run]: ...
@overload
def sqrt(arg: Output) -> Output: ...
@overload
def sqrt(arg: EvaluatedValue) -> Any: ...
def sqrt(arg: object) -> Any:
    """Square root. A rate node, or the value if ``arg`` is already evaluated."""
    return _unary("sqrt", arg)


@overload
def floor[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def floor(arg: Quantity) -> RateOps[Post]: ...
@overload
def floor(arg: float) -> RateOps[Run]: ...
@overload
def floor(arg: Output) -> Output: ...
@overload
def floor(arg: EvaluatedValue) -> Any: ...
def floor(arg: object) -> Any:
    """Round toward -inf. A rate node, or the value if ``arg`` is already evaluated.

    The derivative is zero, so ``floor`` does not stop ``jax.grad`` of a larger
    expression.
    """
    return _unary("floor", arg)


@overload
def maximum[S1: Post, S2: Post](left: RateOps[S1], right: RateOps[S2]) -> RateOps[S1 | S2]: ...
@overload
def maximum[S1: Post](left: RateOps[S1], right: Operand) -> RateOps[S1]: ...
@overload
def maximum[S2: Post](left: Operand, right: RateOps[S2]) -> RateOps[S2]: ...
@overload
def maximum(left: Quantity, right: RateOps[Any] | Quantity | Operand) -> RateOps[Post]: ...
@overload
def maximum(left: RateOps[Any] | Operand, right: Quantity) -> RateOps[Post]: ...
@overload
def maximum(left: float, right: float) -> RateOps[Run]: ...
@overload
def maximum(left: Output, right: Output | EvaluatedValue | float) -> Output: ...
@overload
def maximum(left: EvaluatedValue | float, right: Output) -> Output: ...
@overload
def maximum(left: EvaluatedValue | float, right: EvaluatedValue | float) -> Any: ...
def maximum(left: object, right: object) -> Any:
    """Pointwise maximum. A rate node, unless either side is already evaluated."""
    return _binary("maximum", left, right)


@overload
def minimum[S1: Post, S2: Post](left: RateOps[S1], right: RateOps[S2]) -> RateOps[S1 | S2]: ...
@overload
def minimum[S1: Post](left: RateOps[S1], right: Operand) -> RateOps[S1]: ...
@overload
def minimum[S2: Post](left: Operand, right: RateOps[S2]) -> RateOps[S2]: ...
@overload
def minimum(left: Quantity, right: RateOps[Any] | Quantity | Operand) -> RateOps[Post]: ...
@overload
def minimum(left: RateOps[Any] | Operand, right: Quantity) -> RateOps[Post]: ...
@overload
def minimum(left: float, right: float) -> RateOps[Run]: ...
@overload
def minimum(left: Output, right: Output | EvaluatedValue | float) -> Output: ...
@overload
def minimum(left: EvaluatedValue | float, right: Output) -> Output: ...
@overload
def minimum(left: EvaluatedValue | float, right: EvaluatedValue | float) -> Any: ...
def minimum(left: object, right: object) -> Any:
    """Pointwise minimum. A rate node, unless either side is already evaluated."""
    return _binary("minimum", left, right)


@overload
def clip[S1: Post, S2: Post, S3: Post](
    x: RateOps[S1], lo: RateOps[S2] | Operand | None = None, hi: RateOps[S3] | Operand | None = None
) -> RateOps[S1 | S2 | S3]: ...
@overload
def clip[S2: Post, S3: Post](
    x: Operand, lo: RateOps[S2], hi: RateOps[S3] | Operand | None = None
) -> RateOps[S2 | S3]: ...
@overload
def clip[S3: Post](x: Operand, lo: Operand | None, hi: RateOps[S3]) -> RateOps[S3]: ...
@overload
def clip(
    x: Quantity,
    lo: RateOps[Any] | Quantity | Operand | None = None,
    hi: RateOps[Any] | Quantity | Operand | None = None,
) -> RateOps[Post]: ...
@overload
def clip(
    x: RateOps[Any] | Operand, lo: Quantity, hi: RateOps[Any] | Quantity | Operand | None = None
) -> RateOps[Post]: ...
@overload
def clip(
    x: RateOps[Any] | Operand, lo: RateOps[Any] | Operand | None, hi: Quantity
) -> RateOps[Post]: ...
@overload
def clip(
    x: Output,
    lo: Output | EvaluatedValue | float | None = None,
    hi: Output | EvaluatedValue | float | None = None,
) -> Output: ...
@overload
def clip(
    x: EvaluatedValue | float,
    lo: Output | EvaluatedValue | float | None = None,
    hi: Output | EvaluatedValue | float | None = None,
) -> Any: ...
def clip(x: object, lo: object | None = None, hi: object | None = None) -> Any:
    """Clamp ``x`` to ``[lo, hi]`` via ``maximum`` / ``minimum``.

    Either bound may be omitted. Both omitted is an error. Bounds and ``x``
    follow the same split as :func:`maximum`: rate expressions stay symbolic,
    evaluated values (including a :class:`~summer4.results.output.Output`) are
    applied now. Mixing the two raises; evaluate the expression with
    :func:`~summer4.flows.compiled.eval_closed` first.
    """
    if lo is None and hi is None:
        raise ValueError("clip requires a lower bound, an upper bound, or both.")
    bounds = [bound for bound in (lo, hi) if bound is not None]
    post = _post_operands(x, *bounds)
    if post is not None:
        expr_post, *bounds_post = post
        if lo is not None:
            expr_post = BinOp("maximum", expr_post, bounds_post.pop(0))
        if hi is not None:
            expr_post = BinOp("minimum", expr_post, bounds_post.pop(0))
        return expr_post
    if _is_value(x) or _is_value(lo) or _is_value(hi):
        if isinstance(x, RateOps) or isinstance(lo, RateOps) or isinstance(hi, RateOps):
            raise TypeError(_MIXED_EXPR)
        out: Any = x
        if lo is not None:
            out = _apply_value_binary("maximum", out, lo)
        if hi is not None:
            out = _apply_value_binary("minimum", out, hi)
        return out
    expr = as_rate(x)
    if lo is not None:
        expr = BinOp("maximum", expr, as_rate(lo))
    if hi is not None:
        expr = BinOp("minimum", expr, as_rate(hi))
    return expr


def as_adjust(value: object) -> Adjustment:
    """Coerce a bare rate or explicit adjustment into an :class:`Adjustment`."""
    if isinstance(value, (Multiply, Overwrite, Transform)):
        return value
    return Multiply(as_rate(value))


def _normalize_adjust(adjust: AdjustSpec) -> tuple[Adjustment, ...]:
    if not adjust:
        return ()
    return tuple(as_adjust(item) for item in adjust)


def rate_children(expr: RateOps[Any]) -> tuple[RateOps[Any], ...]:
    """The rate-expression children of ``expr``: the one child walk every pass shares.

    Built-in nodes list their children here. Any other node returns what its
    ``__rate_children__()`` hook returns, or ``()`` when it defines none. A custom
    node with rate-expression children therefore needs ``__rate_children__`` and
    ``__rate_bytes__``.

    - ``BinOp``: ``left``, ``right``.
    - ``UnaryOp``: ``arg``.
    - ``Interp``: ``*breakpoints``, ``*values``, ``arg``.
    - ``GaussianPulse``: ``arg``, ``centre``, ``width``, ``height``.
    - ``TableInterp``: ``arg``. The knot arrays are constants.
    - ``Lookup``: ``table``, ``index``.
    - ``Capture``: ``inner``.
    - ``Defer``: positional arguments, then keyword values.
    - ``Item``: ``arg``.
    - Leaves (``Const``, ``Time``, ``FieldRef``, ``FlowRef``, ``Reduce``, ``ArrayConst``,
      ``Params``, ``StateArray``): none.
    """
    match expr:
        case BinOp(left=left, right=right):
            return (left, right)
        case UnaryOp(arg=arg):
            return (arg,)
        case Interp(breakpoints=breakpoints, values=values, arg=arg):
            return (*breakpoints, *values, arg)
        case GaussianPulse(arg=arg, centre=centre, width=width, height=height):
            return (arg, centre, width, height)
        case TableInterp(arg=arg):
            return (arg,)
        case Lookup(table=table, index=index):
            return (table, index)
        case Capture(inner=inner):
            return (inner,)
        case Item(arg=arg):
            return (arg,)
        case Time() | Const() | FieldRef() | FlowRef() | Reduce() | ArrayConst():
            return ()
        case Params() | StateArray():
            return ()
        case _:
            hook = getattr(expr, "__rate_children__", None)
            if callable(hook):
                return tuple(hook())
            return ()


def _flow_refs(expr: RateOps[Any]) -> set[str]:
    if isinstance(expr, FlowRef):
        return {expr.name}
    custom = getattr(expr, "__flow_refs__", None)
    if callable(custom):
        return set(custom())
    refs: set[str] = set()
    for child in rate_children(expr):
        refs |= _flow_refs(child)
    return refs


def _adjust_flow_refs(adj: Adjustment) -> set[str]:
    if isinstance(adj, Transform):
        refs: set[str] = set()
        for arg in adj.args:
            refs |= _flow_refs(arg)
        return refs
    return _flow_refs(adj.value)


def _flow_rate_refs(rate: RateOps[Any], adjust: Sequence[Adjustment]) -> set[str]:
    refs = _flow_refs(rate)
    for adj in adjust:
        refs |= _adjust_flow_refs(adj)
    return refs


def _field_paths(expr: RateOps[Any]) -> set[tuple[str, ...]]:
    if isinstance(expr, FieldRef):
        return {expr.path}
    custom = getattr(expr, "__field_paths__", None)
    if callable(custom):
        return set(custom())
    paths: set[tuple[str, ...]] = set()
    for child in rate_children(expr):
        paths |= _field_paths(child)
    return paths


def _adjust_field_paths(adj: Adjustment) -> set[tuple[str, ...]]:
    if isinstance(adj, Transform):
        paths: set[tuple[str, ...]] = set()
        for arg in adj.args:
            paths |= _field_paths(arg)
        return paths
    return _field_paths(adj.value)


def _lookup_path(root: object, path: tuple[str, ...]) -> object:
    current: object = root
    for name in path:
        if isinstance(current, Mapping):
            try:
                current = current[name]
            except KeyError as exc:
                raise KeyError(f"Parameters have no field {path!r}.") from exc
        else:
            try:
                current = getattr(current, name)
            except AttributeError as exc:
                raise AttributeError(f"Parameters have no field {path!r}.") from exc
    return current


def _selector_bytes(sel: Selector) -> bytes:
    """Stable encoding of a selector AST for digests / jit cache keys."""
    from summer4.properties import Trait

    match sel:
        case Trait(property=prop, name=name):
            return b"trait" + prop.encode() + b"\0" + name.encode()
        case IsIn(property=prop, names=names):
            return b"isin" + prop.encode() + b"\0" + repr(names).encode()
        case Present(property=prop):
            return b"present" + prop.encode()
        case Absent(property=prop):
            return b"absent" + prop.encode()
        case Everything():
            return b"everything"
        case Nothing():
            return b"nothing"
        case And(left=left, right=right):
            return b"and" + _selector_bytes(left) + _selector_bytes(right)
        case Or(left=left, right=right):
            return b"or" + _selector_bytes(left) + _selector_bytes(right)
        case Not(inner=inner):
            return b"not" + _selector_bytes(inner)
        case Source(inner=inner):
            return b"source" + _selector_bytes(inner)
        case Dest(inner=inner):
            return b"dest" + _selector_bytes(inner)
        case _:
            raise TypeError(f"Unsupported selector {type(sel).__name__}.")


def _rate_bytes(expr: RateOps[Any]) -> bytes:
    match expr:
        case Const(value=value):
            return b"const" + np.float64(value).tobytes()
        case Time():
            return b"time"
        case Params():
            return b"params"
        case StateArray():
            return b"statearray"
        case Item(arg=arg, key=key):
            return b"item" + repr(key).encode() + b"|" + _rate_bytes(arg)
        case FieldRef(path=path):
            return b"field" + repr(path).encode()
        case FlowRef(name=name, reduce=reduce):
            return b"flow" + name.encode() + b"|" + repr(reduce).encode()
        case BinOp(op=op, left=left, right=right):
            return b"binop:" + op.encode() + _rate_bytes(left) + _rate_bytes(right)
        case UnaryOp(op=op, arg=arg):
            return b"unary:" + op.encode() + _rate_bytes(arg)
        case Interp(
            kind=kind,
            breakpoints=breakpoints,
            values=values,
            arg=arg,
            sharpness=sharpness,
        ):
            return (
                b"interp"
                + str(kind).encode()
                + np.float64(sharpness).tobytes()
                + b"".join(_rate_bytes(bp) for bp in breakpoints)
                + b"".join(_rate_bytes(v) for v in values)
                + _rate_bytes(arg)
            )
        case GaussianPulse(arg=arg, centre=centre, width=width, height=height):
            return (
                b"gpulse"
                + _rate_bytes(arg)
                + _rate_bytes(centre)
                + _rate_bytes(width)
                + _rate_bytes(height)
            )
        case Reduce(group_by=group_by, where=where):
            if group_by is None:
                body = b"reduce-scalar"
            else:
                prop_name = group_by.name if isinstance(group_by, Property) else group_by
                body = b"reduce" + prop_name.encode()
            if where is None:
                return body + b"nowhere"
            return body + _selector_bytes(where)
        case Capture(name=name, inner=inner):
            return b"capture" + name.encode() + _rate_bytes(inner)
        case ArrayConst(value=value):
            return b"array" + np.ascontiguousarray(value, dtype=np.float64).tobytes()
        case TableInterp(
            kind=kind,
            times=times,
            values=values,
            over=over,
            arg=arg,
            sharpness=sharpness,
        ):
            return (
                b"tableinterp"
                + str(kind).encode()
                + np.float64(sharpness).tobytes()
                + over.name.encode()
                + repr(over.traits).encode()
                + _rate_bytes(times)
                + _rate_bytes(values)
                + _rate_bytes(arg)
            )
        case Lookup(table=table, index=index, clamp=clamp):
            flag = b"1" if clamp else b"0"
            return b"lookup" + flag + _rate_bytes(table) + _rate_bytes(index)
        case _:
            # Extension nodes (e.g. epi) supply their own stable encoding. There
            # is no safe fallback: digesting by class name alone would make two
            # models differing only in this node's fields compare equal, hash
            # equal, and share a ``jax.jit`` cache entry.
            custom = getattr(expr, "__rate_bytes__", None)
            if callable(custom):
                return bytes(custom())
            raise TypeError(
                f"Rate node {type(expr).__name__} does not define "
                "__rate_bytes__(self) -> bytes, so it cannot be digested for the "
                "jax.jit cache key. Implement it, encoding every field that "
                "affects the node's value."
            )


def _adjust_bytes(adj: Adjustment) -> bytes:
    if isinstance(adj, Transform):
        key = _callable_key(adj.fn).encode()
        return b"tf" + key + b"".join(_rate_bytes(arg) for arg in adj.args)
    kind = b"ow" if isinstance(adj, Overwrite) else b"mul"
    return kind + _rate_bytes(adj.value)
