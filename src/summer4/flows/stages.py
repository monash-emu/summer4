"""Run-start / per-step staging for parameter transforms and rate hoisting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from jax.tree_util import register_pytree_node_class

from summer4.flows._stage_markers import Post as Post  # re-exported
from summer4.flows._stage_markers import Run as Run
from summer4.flows._stage_markers import Step as Step
from summer4.flows.actualize import FlowEdges, split_roots
from summer4.flows.rates import (
    ArrayConst,
    BinOp,
    Capture,
    Const,
    FieldRef,
    FlowRef,
    GaussianPulse,
    Interp,
    Item,
    Lookup,
    Multiply,
    Overwrite,
    Params,
    RateOps,
    Reduce,
    StateArray,
    TableInterp,
    Time,
    Transform,
    UnaryOp,
    rate_children,
)

PrepareFn = Callable[[Any], Any]
Stage = Literal["run", "step", "post"]

# Stages form an ordered lattice: run < step < post.
_STAGE_ORDER: dict[Stage, int] = {"run": 0, "step": 1, "post": 2}


def join_stages(*stages: Stage) -> Stage:
    """Return the largest of ``stages`` in the order ``run < step < post``; ``"run"`` if none."""
    result: Stage = "run"
    for stage in stages:
        if _STAGE_ORDER[stage] > _STAGE_ORDER[result]:
            result = stage
    return result


def box_float_leaves(params: Any) -> Any:
    """Promote Python ``float`` leaves to float arrays for equinox ``filter_jit``.

    Equinox treats plain Python floats as static, so a ``{str: float}`` params
    dict would recompile Diffrax on every draw. Nested pytrees (dicts,
    NamedTuples, …) are walked; ``int`` / ``bool`` leaves are left alone.
    Uses float64 when JAX x64 is enabled, otherwise the default float width.
    """
    import jax
    import jax.numpy as jnp
    from jax.tree_util import tree_map

    enable_x64 = bool(cast(Any, jax.config).jax_enable_x64)
    dtype = jnp.float64 if enable_x64 else jnp.float32

    def _leaf(x: Any) -> Any:
        if isinstance(x, float):
            return jnp.asarray(x, dtype=dtype)
        return x

    return tree_map(_leaf, params)


@register_pytree_node_class
@dataclass(frozen=True, slots=True)
class Prepared:
    """Params (and optional hoisted rate values) fixed for one ``run`` call."""

    params: Any
    hoisted: tuple[Any, ...] = ()

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return (self.params, self.hoisted), None

    @classmethod
    def tree_unflatten(cls, aux: None, children: tuple[Any, ...]) -> Prepared:
        del aux
        params, hoisted = children
        return cls(params=params, hoisted=hoisted)


@dataclass(frozen=True, slots=True, eq=False)
class HoistEntry:
    """One slotted run-stage rate node (or Interp knot stack part)."""

    node: RateOps[Any]
    part: Literal["value", "breakpoints", "values"]


@dataclass(frozen=True, slots=True, eq=False)
class HoistTable:
    """Compile-time map from ``(id(node), part)`` to a slot index in ``Prepared.hoisted``."""

    entries: tuple[HoistEntry, ...]
    slot: Mapping[tuple[int, str], int]


def rate_stage(expr: RateOps[Any]) -> Stage:
    """Classify a rate expression as run-stage (parameters only) or step-stage."""
    if isinstance(expr, (Const, ArrayConst, FieldRef, Params)):
        return "run"
    if isinstance(expr, (Time, FlowRef, Reduce, Capture, StateArray)):
        return "step"
    if isinstance(expr, (BinOp, UnaryOp, Interp, GaussianPulse, TableInterp, Lookup, Item)):
        # The largest stage of its children. A TableInterp's knot arrays are
        # constants, so its stage is its argument's.
        return join_stages(*(rate_stage(c) for c in rate_children(expr)))
    stage_fn = getattr(expr, "__rate_stage__", None)
    if callable(stage_fn):
        result = stage_fn()
        if result not in _STAGE_ORDER:
            raise TypeError(f"__rate_stage__ must return 'run', 'step' or 'post', got {result!r}.")
        return result  # type: ignore[no-any-return]
    return "step"


def contains_post(expr: RateOps[Any]) -> bool:
    """True when any node in ``expr``'s tree is post-stage, including under fixed-stage nodes.

    :func:`rate_stage` trusts a node's own ``__rate_stage__`` hook, so a node that
    reports ``"step"`` or ``"run"`` whatever its children are (``ForceOfInfection``,
    ``ReduceWeights``) hides a post-solve node below it. This walks every
    :func:`rate_children` edge once (by identity) and checks each node's hook.
    """
    seen: set[int] = set()
    keep_alive: list[RateOps[Any]] = []
    pending: list[RateOps[Any]] = [expr]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        keep_alive.append(node)
        hook = getattr(node, "__rate_stage__", None)
        if callable(hook) and hook() == "post":
            return True
        pending.extend(rate_children(node))
    return False


def _is_leaf(expr: RateOps[Any]) -> bool:
    return isinstance(expr, (Const, ArrayConst, FieldRef, Params))


def build_hoist_table(roots: Sequence[RateOps[Any]]) -> HoistTable:
    """Walk rate roots and slot run-stage non-leaf subtrees (and Interp knot stacks)."""
    entries: list[HoistEntry] = []
    slot: dict[tuple[int, str], int] = {}

    def add(node: RateOps[Any], part: Literal["value", "breakpoints", "values"]) -> None:
        key = (id(node), part)
        if key in slot:
            return
        slot[key] = len(entries)
        entries.append(HoistEntry(node=node, part=part))

    def walk(node: RateOps[Any]) -> None:
        # A table evaluates to a GroupedRate. Hoisting that object would put a
        # non-array in ``Prepared.hoisted``. Walk the argument instead so a
        # parameter-only piece inside it still hoists.
        if isinstance(node, TableInterp):
            walk(node.arg)
            return
        stage = rate_stage(node)
        if stage == "run" and not _is_leaf(node):
            add(node, "value")
            return
        if isinstance(node, Interp):
            if all(rate_stage(bp) == "run" for bp in node.breakpoints):
                add(node, "breakpoints")
            if all(rate_stage(v) == "run" for v in node.values):
                add(node, "values")
            walk(node.arg)
            bp_slotted = (id(node), "breakpoints") in slot
            val_slotted = (id(node), "values") in slot
            if not bp_slotted:
                for bp in node.breakpoints:
                    walk(bp)
            if not val_slotted:
                for v in node.values:
                    walk(v)
            return
        if isinstance(node, Lookup):
            # A step-stage Lookup: the table may still read only parameters, so
            # walk it too; a computed stack is then built once per run.
            walk(node.table)
            walk(node.index)
            return
        if isinstance(node, Capture):
            # Do not descend: a capture must evaluate where it sits.
            return
        for child in rate_children(node):
            walk(child)

    for root in roots:
        walk(root)
    return HoistTable(entries=tuple(entries), slot=slot)


def roots_of(flows: Mapping[str, FlowEdges], order: tuple[str, ...]) -> list[RateOps[Any]]:
    """Collect rate roots from every flow's rate, adjustments and split proportions, in order."""
    roots: list[RateOps[Any]] = []
    for name in order:
        flow = flows[name]
        roots.append(flow.rate)
        for adj in flow.adjust:
            if isinstance(adj, (Multiply, Overwrite)):
                roots.append(adj.value)
            elif isinstance(adj, Transform):
                roots.extend(adj.args)
        roots.extend(split_roots(flow))
    return roots
