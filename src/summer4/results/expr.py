"""Post-solve rate nodes: save specs, named outputs and post-ops as :class:`RateOps`.

These nodes stand for quantities that exist only after the solve. Each has stage
``"post"`` (the largest in ``run < step < post``). :func:`eval_post` evaluates a
tree of them, and of the ordinary nodes around them, against a solved
:class:`~summer4.results.result.Result` and gives the values
:meth:`~summer4.results.outputset.OutputSet.evaluate` gives for the same
expression.

This module never imports :mod:`summer4.results.outputset`; that module imports
this one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from summer4.flows._stage_markers import Post
from summer4.flows.rates import (
    BinOp,
    Defer,
    GaussianPulse,
    Interp,
    Item,
    Lookup,
    Params,
    RateOps,
    TableInterp,
    UnaryOp,
    _field_paths,
    _rate_bytes,
    _selector_bytes,
    rate_children,
)
from summer4.jax.propertydata import PropertyData
from summer4.properties import Property
from summer4.results.output import Output
from summer4.results.plan import (
    Compartments,
    FlowMass,
    GroupedOutput,
    Quantity,
    SavedExpr,
    _quantity_bytes,
)
from summer4.results.result import Result
from summer4.selectors import Selector, SelectorOps
from summer4.time import TimeGrouping

if TYPE_CHECKING:
    from summer4.flows.stages import Stage

OUTPUT_CALLS = frozenset(
    {
        "select",
        "sum_by",
        "rolling",
        "cumsum",
        "cumulative_integral",
        "midpoint",
        "integrate_intervals",
        "integrate",
        "at",
        "at_times",
    }
)
"""The :class:`~summer4.results.output.Output` methods a :class:`PostOp` may call by name."""

POST_METHODS = OUTPUT_CALLS | {
    "array",
    "scalar",
    "with_values",
    "between",
    "reduce_by",
    "resample",
}
"""Every name a rate expression offers as a post-op: :data:`OUTPUT_CALLS`, the three
array-valued ones, and the time-axis methods ``between``, ``reduce_by`` and ``resample``."""

_SAVE_SPECS = (Compartments, FlowMass, SavedExpr, GroupedOutput)


def _is_numeric(value: object) -> bool:
    if isinstance(value, (bool, int, float, np.generic, np.ndarray)):
        return True
    module = type(value).__module__
    return module.startswith("jax") or module.startswith("jaxlib")


def apply_deferred(fn: Callable[..., Any], args: list[Any], kwargs: dict[str, Any]) -> Any:
    """Call a ``defer`` function on evaluated arguments and apply its return contract.

    An :class:`Output` is returned as is. Any other value must be an array shaped
    like the first :class:`Output` argument; it is wrapped with that argument's
    times and dims. With no :class:`Output` argument (only arrays from
    :meth:`~summer4.results.output.Output.array`, numbers and parameters) the value is
    returned as is.

    A ``tuple`` (including a ``NamedTuple``) or a ``Mapping`` is a bundle of values:
    the contract is applied to each field separately, recursing into fields that
    are themselves bundles, so ``field_refs`` can name each field. A bundle is
    rebuilt as follows: a ``NamedTuple`` as the same ``NamedTuple`` type, any other
    tuple as a plain ``tuple``, a ``dict`` as a ``dict`` and any other ``Mapping``
    as a ``dict``. A bad field's error names its path, for example ``inner.a``.
    """
    result = fn(*args, **kwargs)
    label = getattr(fn, "__name__", repr(fn))
    first = next((value for value in (*args, *kwargs.values()) if isinstance(value, Output)), None)
    return _apply_nested(label, first, result, ())


def _apply_nested(label: str, first: Output | None, value: Any, path: tuple[str, ...]) -> Any:
    """:func:`_apply_contract` on a value, or on each field of a bundle, recursively."""
    if isinstance(value, tuple):
        names = getattr(value, "_fields", None) or tuple(range(len(value)))
        fields = [
            _apply_nested(label, first, item, (*path, str(name)))
            for name, item in zip(names, value, strict=True)
        ]
        if hasattr(value, "_fields"):
            return type(value)(*fields)
        return tuple(fields)
    if isinstance(value, Mapping):
        return {
            key: _apply_nested(label, first, item, (*path, str(key))) for key, item in value.items()
        }
    return _apply_contract(label, first, value, ".".join(path) if path else None)


def _apply_contract(label: str, first: Output | None, result: Any, where: str | None) -> Any:
    """The return contract of :func:`~summer4.flows.rates.defer` for one value."""
    import jax.numpy as jnp

    if isinstance(result, Output):
        return result
    if first is None:
        return result
    if isinstance(first.values, PropertyData):
        want = tuple(jnp.shape(first.values.data))
    else:
        want = tuple(jnp.shape(first.values))
    got = tuple(jnp.shape(result))
    if got != want:
        what = "returned" if where is None else f"returned, in field {where!r},"
        raise TypeError(
            f"defer({label}) {what} an array of shape {got}; it must return an Output "
            f"or an array of the first Output argument's shape {want}."
        )
    if isinstance(first.values, PropertyData):
        return first._with(values=PropertyData(first.values.pmap, result))
    return first._with(values=result)


def _arg_bytes(arg: object) -> bytes:
    """Stable encoding of one :class:`PostOp` argument, by type."""
    if isinstance(arg, RateOps):
        return b"r" + _rate_bytes(arg)
    if isinstance(arg, StrEnum):
        return b"e" + str(arg.value).encode()
    if arg is None or isinstance(arg, (bool, int, float, str)):
        return b"v" + repr(arg).encode()
    if isinstance(arg, (np.integer, np.bool_)):
        return b"v" + repr(arg.item()).encode()
    if isinstance(arg, Property):
        return b"p" + arg.name.encode() + b"\0" + repr(arg.traits).encode()
    if isinstance(arg, SelectorOps):
        return b"s" + _selector_bytes(cast(Selector, arg))
    if isinstance(arg, np.ndarray):
        return b"a" + _array_bytes(arg)
    if isinstance(arg, TimeGrouping):
        return b"g" + b"|".join(
            [
                _array_bytes(arg.segment_ids),
                _array_bytes(arg.counts),
                _array_bytes(arg.starts),
                repr((arg.n_groups, arg.labels, arg.rule)).encode(),
            ]
        )
    if isinstance(arg, (date, np.datetime64)):
        return b"t" + repr(arg).encode()
    raise TypeError(f"PostOp cannot digest an argument of type {type(arg).__name__}.")


def _array_bytes(value: Any) -> bytes:
    array = np.ascontiguousarray(value)
    return str(array.dtype).encode() + repr(array.shape).encode() + array.tobytes()


@dataclass(frozen=True, slots=True)
class Saved(RateOps[Post]):
    """A save spec as a leaf: the quantity the solve saves under its plan key."""

    quantity: Quantity

    def __rate_stage__(self) -> str:
        return "post"

    def __rate_children__(self) -> tuple[RateOps[Any], ...]:
        return ()

    def __rate_bytes__(self) -> bytes:
        return b"saved" + _quantity_bytes(self.quantity)


@dataclass(frozen=True, slots=True)
class OutputRef(RateOps[Post]):
    """Another named output of the same set."""

    name: str

    def __rate_stage__(self) -> str:
        return "post"

    def __rate_children__(self) -> tuple[RateOps[Any], ...]:
        return ()

    def __rate_bytes__(self) -> bytes:
        return b"oref" + self.name.encode()


@dataclass(frozen=True, slots=True, eq=False)
class PostOp(RateOps[Post]):
    """An :class:`~summer4.results.output.Output` method applied to ``arg``.

    ``method`` is one of :data:`POST_METHODS`. ``args`` and ``kwargs`` are the
    call's arguments; every :class:`RateOps` among them is evaluated first.
    Equality is identity (``args`` may hold an array), as for :class:`PostValue`.
    """

    method: str
    arg: RateOps[Post]
    args: tuple[Any, ...] = ()
    kwargs: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.method not in POST_METHODS:
            raise AttributeError(
                f"PostOp has no method {self.method!r}. Known: {sorted(POST_METHODS)}."
            )

    def __rate_stage__(self) -> str:
        return "post"

    def __rate_children__(self) -> tuple[RateOps[Any], ...]:
        found = [self.arg]
        found.extend(value for value in self.args if isinstance(value, RateOps))
        found.extend(value for _, value in self.kwargs if isinstance(value, RateOps))
        return tuple(found)

    def __rate_bytes__(self) -> bytes:
        parts = [b"post", self.method.encode(), b"|", _rate_bytes(self.arg)]
        for value in self.args:
            parts.append(b"|" + _arg_bytes(value))
        for key, value in self.kwargs:
            parts.append(b"|k" + key.encode() + b"=" + _arg_bytes(value))
        return b"".join(parts)


@dataclass(frozen=True, slots=True, eq=False)
class PostValue(RateOps[Post]):
    """A value passed through verbatim: a JAX array (or tracer), an ``int`` or a ``bool``."""

    value: Any

    def __rate_stage__(self) -> str:
        return "post"

    def __rate_children__(self) -> tuple[RateOps[Any], ...]:
        return ()

    def __rate_bytes__(self) -> bytes:
        value = self.value
        if type(value).__module__.startswith("jax"):
            import jax

            if isinstance(value, jax.core.Tracer):
                raise TypeError("a traced array has no digest")
        return b"pvalue" + _array_bytes(np.asarray(value))


def as_post(value: object) -> RateOps[Any]:
    """Coerce ``value`` into a post-stage-capable :class:`RateOps` expression.

    A :class:`RateOps` is returned as is and a save spec becomes :class:`Saved`.
    Any plain number or array (including JAX arrays and tracers) is wrapped in
    :class:`PostValue`, so it reaches the evaluation with its type and dtype
    exactly as written.
    """
    if isinstance(value, RateOps):
        return value
    if isinstance(value, _SAVE_SPECS):
        return Saved(value)
    if _is_numeric(value):
        return PostValue(value)
    raise TypeError(
        "An output expression combines save specs, output refs, numbers, arrays, "
        f"and parameter expressions. Got {type(value).__name__}."
    )


def _reads_params(expr: RateOps[Any]) -> bool:
    if isinstance(expr, Params) or _field_paths(expr):
        return True
    return any(_reads_params(child) for child in rate_children(expr))


def node_stage(node: RateOps[Any], cache: dict[int, Stage]) -> Stage:
    """The stage of ``node``, with ``cache`` (by identity) so each node is classified once.

    Same answer as :func:`~summer4.flows.stages.rate_stage`, which re-walks the
    subtree at every call. Keep ``cache`` only while the nodes it names are alive.
    """
    from summer4.flows.stages import join_stages, rate_stage

    cached = cache.get(id(node))
    if cached is not None:
        return cached
    if isinstance(node, (Saved, OutputRef, PostOp, PostValue)):
        found: Stage = "post"
    elif isinstance(
        node, (BinOp, UnaryOp, Interp, GaussianPulse, TableInterp, Lookup, Item, Defer)
    ):
        found = join_stages(*(node_stage(child, cache) for child in rate_children(node)))
    else:
        found = rate_stage(node)
    cache[id(node)] = found
    return found


def eval_post(
    expr: RateOps[Any],
    *,
    result: Result,
    params: object | None,
    key_for: Callable[[Quantity], str],
    computed: Mapping[str, Any],
    memo: dict[int, tuple[RateOps[Any], Any]],
    stages: dict[int, Stage] | None = None,
) -> Any:
    """Evaluate a post-stage expression against a solved ``result``.

    ``key_for`` maps a save spec to its key in ``result``; ``computed`` holds the
    values of the named outputs an :class:`OutputRef` may read. ``memo`` keeps
    this call's value of every interior node by identity, so a node object used
    twice runs once; pass one fresh dict per evaluation. ``stages`` caches each
    node's stage by identity for this call (a fresh dict when omitted), so the
    stage of a deep tree is computed once per node, not once per ancestor.
    """
    from summer4.flows.algebra import apply_binary, apply_unary
    from summer4.flows.compiled import eval_closed

    stage_cache: dict[int, Stage] = {} if stages is None else stages

    def walk(node: RateOps[Any]) -> Any:
        if isinstance(node, Saved):
            key = key_for(node.quantity)
            if key not in result:
                known = list(result.keys())
                raise KeyError(
                    f"Solved result has no leaf {key!r}. "
                    f"Run with save=outputs.plan(...). Known keys: {known}."
                )
            return result[key]
        if isinstance(node, OutputRef):
            try:
                return computed[node.name]
            except KeyError:
                raise KeyError(f"Output {node.name!r} is not evaluated yet.") from None
        if isinstance(node, PostValue):
            return node.value
        stage = node_stage(node, stage_cache)
        if stage == "run":
            if params is None and _reads_params(node):
                raise ValueError(
                    "This output multiplies by a parameter, but evaluate() "
                    "was given params=None."
                )
            return eval_closed(node, params)
        if stage == "step":
            raise TypeError(
                f"{type(node).__name__} is a step-stage expression and cannot be evaluated "
                "after the solve; it should have been lifted into a saved expression."
            )
        hit = memo.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        value = interior(node)
        memo[id(node)] = (node, value)
        return value

    def interior(node: RateOps[Any]) -> Any:
        if isinstance(node, UnaryOp):
            child = walk(node.arg)
            if isinstance(child, Output):
                return child._map_unary(node.op)
            return apply_unary(node.op, child)
        if isinstance(node, BinOp):
            left = walk(node.left)
            right = walk(node.right)
            if isinstance(left, Output) or isinstance(right, Output):
                return Output._combine(left, right, node.op)
            return apply_binary(node.op, left, right)
        if isinstance(node, PostOp):
            child = walk(node.arg)
            args = [walk(a) if isinstance(a, RateOps) else a for a in node.args]
            kwargs = {k: walk(v) if isinstance(v, RateOps) else v for k, v in node.kwargs}
            if not isinstance(child, Output):
                raise TypeError(
                    f"{node.method}() applies to an Output, got {type(child).__name__}."
                )
            fn: Callable[..., Any] = getattr(child, node.method)
            return fn(*args, **kwargs)
        if isinstance(node, Defer):
            pos = [walk(a) for a in node.args]
            kw = {k: walk(v) for k, v in node.kwargs}
            return apply_deferred(node.fn, pos, kw)
        if isinstance(node, Item):
            value = walk(node.arg)
            try:
                if isinstance(node.key, str) and not isinstance(value, Mapping):
                    return getattr(value, node.key)
                return value[node.key]
            except (AttributeError, KeyError, IndexError, TypeError):
                raise TypeError(
                    f"Cannot take field {node.key!r} of a {type(value).__name__}: only a "
                    "deferred function's tuple, NamedTuple or mapping result has fields. "
                    "After the solve, an output read by a field must be a `defer`red "
                    "function's bundle."
                ) from None
        raise TypeError(f"Cannot evaluate a {type(node).__name__} after the solve.")

    return walk(expr)
