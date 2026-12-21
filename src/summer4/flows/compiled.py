"""Compiled flow models and JAX vector fields."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from summer4.flows._stage_markers import Run
from summer4.flows.actualize import (
    EntryEdges,
    ExitEdges,
    FlowEdges,
    TransitionEdges,
    actualize,
    flow_rate_refs,
    split_roots,
    topo_sort,
)
from summer4.flows.algebra import apply_binary, apply_unary
from summer4.flows.edges import EdgeMap
from summer4.flows.initial import InitialPopulation, InitPlan
from summer4.flows.join import DynamicSplit
from summer4.flows.rates import (
    BinOp,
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
    _adjust_bytes,
    _callable_key,
    _lookup_path,
    _rate_bytes,
)
from summer4.flows.stages import (
    HoistTable,
    Prepared,
    PrepareFn,
    box_float_leaves,
    contains_post,
    rate_stage,
)
from summer4.flows.types import FlowLike
from summer4.properties import Property
from summer4.propertymap import PropertyMap
from summer4.selectors import Selector

_NA: int = -1


Memo = dict[int, tuple[Any, Any]]
"""Per-call values of non-leaf rate nodes: ``id(node) -> (node, value)``."""

_MEMO_SKIP = (Const, Time, FieldRef, Params, StateArray)


@dataclass(frozen=True, slots=True)
class GroupedRate:
    """Rate whose last axis is aligned to one or more properties' traits.

    Arithmetic preserves ``properties``. Two ``GroupedRate`` values combine only
    when their groupings match; combining with a scalar keeps this grouping.
    Mismatched groupings raise rather than broadcasting silently.
    """

    data: object
    properties: tuple[Property, ...]
    __array_priority__ = 1000

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        from summer4.flows.algebra import dispatch_ufunc

        # ``@`` is a matmul ufunc once ``__array_ufunc__`` exists. GroupedRate
        # already owns that operator; refusing it here would break ``M @ grouped``.
        if (
            getattr(ufunc, "__name__", None) == "matmul"
            and method == "__call__"
            and not kwargs
            and len(inputs) == 2
        ):
            left, right = inputs
            if left is self:
                return self.__matmul__(right)
            if right is self:
                return self.__rmatmul__(left)
            return NotImplemented
        return dispatch_ufunc(ufunc, method, inputs, kwargs, mode="value")

    def __array_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        from summer4.flows.algebra import dispatch_array_function

        return dispatch_array_function(func, types, args, kwargs, mode="value")

    def _require_same_grouping(self, other: GroupedRate) -> None:
        if self.properties != other.properties:
            left = ", ".join(p.name for p in self.properties) or "(none)"
            right = ", ".join(p.name for p in other.properties) or "(none)"
            raise ValueError(f"GroupedRate groupings differ: ({left}) vs ({right}).")

    def _combine(self, other: object, op: Any) -> GroupedRate:
        if isinstance(other, GroupedRate):
            self._require_same_grouping(other)
            return GroupedRate(op(self.data, other.data), self.properties)
        return GroupedRate(op(self.data, other), self.properties)

    def __add__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: a + b)

    def __radd__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: b + a)

    def __sub__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: b - a)

    def __mul__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: a * b)

    def __rmul__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: b * a)

    def __truediv__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: a / b)

    def __rtruediv__(self, other: object) -> GroupedRate:
        return self._combine(other, lambda a, b: b / a)

    def __pow__(self, other: object) -> GroupedRate:
        result = apply_binary("pow", self, other)
        if not isinstance(result, GroupedRate):
            raise TypeError(f"pow did not preserve GroupedRate, got {type(result).__name__}.")
        return result

    def __rpow__(self, other: object) -> GroupedRate:
        result = apply_binary("pow", other, self)
        if not isinstance(result, GroupedRate):
            raise TypeError(f"pow did not preserve GroupedRate, got {type(result).__name__}.")
        return result

    def __matmul__(self, other: object) -> GroupedRate:
        """``grouped @ M`` — right-multiply the last axis by a square matrix."""
        import jax.numpy as jnp

        data = jnp.asarray(self.data)
        mat = jnp.asarray(other)
        return GroupedRate(data @ mat, self.properties)

    def __rmatmul__(self, other: object) -> GroupedRate:
        """``M @ grouped`` — left-multiply the last axis by a square matrix."""
        import jax.numpy as jnp

        data = jnp.asarray(self.data)
        mat = jnp.asarray(other)
        return GroupedRate(mat @ data, self.properties)


def _gather_idx(flow: FlowEdges) -> NDArray[np.int32]:
    match flow:
        case EntryEdges(dest_idx=idx):
            return idx
        case TransitionEdges(src_idx=idx) | ExitEdges(src_idx=idx):
            return idx


def _pair_info(
    flow: FlowEdges,
) -> tuple[NDArray[np.int32] | None, NDArray[np.int32] | None, int | None]:
    match flow:
        case TransitionEdges(pair_src_codes=src, pair_dest_codes=dest, pair_n_traits=n):
            return src, dest, n
        case _:
            return None, None, None


def _sum_mass_over(
    mass: Any,
    edge_idx: NDArray[np.int32],
    pmap: PropertyMap,
    prop: Property,
) -> Any:
    """Segment-sum edge mass by ``prop`` trait codes (skip absent)."""
    import jax
    import jax.numpy as jnp

    col_i = pmap.column_index(prop)
    codes = np.asarray(pmap.codes[edge_idx, col_i], dtype=np.int32)
    n_traits = len(prop.traits)
    valid = codes >= 0
    safe = np.where(valid, codes, 0)
    mass_j = jnp.asarray(mass)
    valid_j = jnp.asarray(valid)
    safe_j = jnp.asarray(safe)
    weighted = mass_j * valid_j
    n_edges = mass_j.shape[-1]

    def _row(row: Any) -> Any:
        return jax.ops.segment_sum(row, safe_j, num_segments=n_traits)

    if mass_j.ndim == 1:
        return _row(weighted)
    flat = jnp.reshape(weighted, (-1, n_edges))
    summed = jax.vmap(_row)(flat)
    return jnp.reshape(summed, mass_j.shape[:-1] + (n_traits,))


def _norm_sigmoid(x: Any, sharpness: float) -> Any:
    """Normalized logistic on ``[0, 1]`` with summer2 curvature semantics.

    ``sharpness=1`` is linear-equivalent after normalization; larger values
    shrink the transition width toward a step at the segment midpoint. Ends
    map to 0 and 1 exactly.
    """
    import jax.numpy as jnp

    def uncorrected(u: Any) -> Any:
        return 1.0 / (1.0 + jnp.exp(sharpness * (0.5 - u)))

    offset = uncorrected(0.0)
    scale = 1.0 / (1.0 - (offset * 2.0))
    return (uncorrected(x) - offset) * scale


def _eval_interp(
    kind: object,
    breakpoints: Any,
    values: Any,
    x: Any,
    sharpness: float,
) -> Any:
    import jax
    import jax.numpy as jnp

    from summer4.flows.rates import InterpKind

    resolved = kind if isinstance(kind, InterpKind) else InterpKind(str(kind))
    xs = jnp.asarray(breakpoints)
    vals = jnp.asarray(values)
    x_arr = jnp.asarray(x)
    if resolved is InterpKind.LINEAR:
        # One ``interp`` for every column. ``vmap`` stays a single equation, so
        # the program does not grow with the number of knots or columns.
        if vals.ndim == 2:

            def _column(col: Any) -> Any:
                return jnp.interp(x_arr, xs, col)

            return jax.vmap(_column, in_axes=1, out_axes=0)(vals)
        return jnp.interp(x_arr, xs, vals)
    if resolved is InterpKind.STEP:
        idx = jnp.searchsorted(xs, x_arr, side="right")
        return vals[idx]
    # sigmoidal — clamp outside the knot range, blend inside.
    lo = xs[0]
    hi = xs[-1]
    # Find left knot index in [0, n-2] for interior points.
    raw = jnp.searchsorted(xs, x_arr, side="right") - 1
    idx = jnp.clip(raw, 0, xs.shape[0] - 2)
    x0 = xs[idx]
    x1 = xs[idx + 1]
    y0 = vals[idx]
    y1 = vals[idx + 1]
    rel = (x_arr - x0) / (x1 - x0)
    blend = _norm_sigmoid(rel, sharpness)
    interior = y0 + blend * (y1 - y0)
    return jnp.where(x_arr <= lo, vals[0], jnp.where(x_arr >= hi, vals[-1], interior))


def _eval_rate(
    expr: RateOps[Any],
    *,
    derived: Any,
    flow_values: Mapping[str, Any],
    flow_meta: Mapping[str, FlowEdges],
    pmap: PropertyMap,
    t: object,
    y_arr: Any,
    captures: dict[str, GroupedRate],
    hoisted: Prepared | None = None,
    table: HoistTable | None = None,
    memo: Memo | None = None,
) -> Any:
    """Evaluate ``expr``: a hoisted slot first, then the per-call memo, then the node.

    ``derived`` is the prepared parameters (what ``Params()`` and ``FieldRef``
    read). ``memo`` holds this call's values of non-leaf nodes by identity, so a
    node object shared by several rates (or a saved expression) runs once.
    """
    if table is not None and hoisted is not None:
        value_slot = table.slot.get((id(expr), "value"))
        if value_slot is not None:
            return hoisted.hoisted[value_slot]
    use_memo = memo is not None and not isinstance(expr, _MEMO_SKIP)
    if use_memo:
        assert memo is not None
        hit = memo.get(id(expr))
        if hit is not None and hit[0] is expr:
            return hit[1]
    value = _eval_rate_node(
        expr,
        derived=derived,
        flow_values=flow_values,
        flow_meta=flow_meta,
        pmap=pmap,
        t=t,
        y_arr=y_arr,
        captures=captures,
        hoisted=hoisted,
        table=table,
        memo=memo,
    )
    if use_memo:
        assert memo is not None
        memo[id(expr)] = (expr, value)
    return value


def _eval_rate_node(
    expr: RateOps[Any],
    *,
    derived: Any,
    flow_values: Mapping[str, Any],
    flow_meta: Mapping[str, FlowEdges],
    pmap: PropertyMap,
    t: object,
    y_arr: Any,
    captures: dict[str, GroupedRate],
    hoisted: Prepared | None = None,
    table: HoistTable | None = None,
    memo: Memo | None = None,
) -> Any:
    import jax.numpy as jnp

    from summer4.flows.rates import _RATE_EVALUATORS, ArrayConst, Capture
    from summer4.jax.propertydata import PropertyData

    def child(node: RateOps[Any]) -> Any:
        return _eval_rate(
            node,
            derived=derived,
            flow_values=flow_values,
            flow_meta=flow_meta,
            pmap=pmap,
            t=t,
            y_arr=y_arr,
            captures=captures,
            hoisted=hoisted,
            table=table,
            memo=memo,
        )

    match expr:
        case Const(value=value):
            return value
        case Time():
            return t
        case Params():
            return derived
        case StateArray():
            return y_arr
        case Item(arg=arg, key=key):
            value = child(arg)
            try:
                if isinstance(key, str) and not isinstance(value, Mapping):
                    return getattr(value, key)
                return value[key]
            except (AttributeError, KeyError, IndexError, TypeError):
                raise TypeError(
                    f"Cannot take field {key!r} of a {type(value).__name__}: only a "
                    "deferred function's tuple, NamedTuple or mapping result has fields."
                ) from None
        case FieldRef(path=path):
            return _lookup_path(derived, path)
        case ArrayConst(value=value):
            return jnp.asarray(value)
        case FlowRef(name=name, reduce=reduce):
            if name not in flow_values:
                raise KeyError(f"Flow {name!r} has not been evaluated yet.")
            values = flow_values[name]
            if reduce == "sum":
                return jnp.sum(jnp.asarray(values))
            if isinstance(reduce, tuple) and reduce[0] == "sum_by":
                producer = flow_meta[name]
                edge_idx = _gather_idx(producer)
                prop = pmap.get_property(reduce[1])
                data = _sum_mass_over(values, edge_idx, pmap, prop)
                return GroupedRate(data=data, properties=(prop,))
            return values
        case Reduce(group_by=None, where=where):
            if where is None:
                return jnp.sum(y_arr, axis=-1)
            # Constant host-built index array, one batched gather and sum.
            idx = pmap.select(where)
            return jnp.sum(jnp.take(y_arr, jnp.asarray(idx), axis=-1), axis=-1)
        case Reduce(group_by=group_by, where=where):
            assert group_by is not None  # the scalar form is handled above
            prop = pmap.get_property(group_by.name if isinstance(group_by, Property) else group_by)
            pd = PropertyData(pmap, y_arr)
            if where is not None:
                pd = pd.keep(where, 0.0)
            reduced = pd.sum_by(prop)
            return GroupedRate(data=reduced.data, properties=(prop,))
        case Capture(name=name, inner=inner):
            value = child(inner)
            if isinstance(value, GroupedRate):
                captures[name] = value
            else:
                raise TypeError(
                    f"Capture({name!r}) inner must evaluate to GroupedRate, "
                    f"got {type(value).__name__}."
                )
            return value
        case BinOp(op=op, left=left, right=right):
            return apply_binary(op, child(left), child(right))
        case UnaryOp(op=op, arg=arg):
            return apply_unary(op, child(arg))
        case Interp(
            kind=kind,
            breakpoints=breakpoints,
            values=values,
            arg=arg,
            sharpness=sharpness,
        ):
            bp_slot = table.slot.get((id(expr), "breakpoints")) if table is not None else None
            val_slot = table.slot.get((id(expr), "values")) if table is not None else None
            if bp_slot is not None and hoisted is not None:
                stacked_bps = hoisted.hoisted[bp_slot]
            else:
                stacked_bps = jnp.stack([jnp.asarray(child(bp)) for bp in breakpoints])
            if val_slot is not None and hoisted is not None:
                stacked = hoisted.hoisted[val_slot]
            else:
                stacked = jnp.stack([jnp.asarray(child(value)) for value in values])
            return _eval_interp(kind, stacked_bps, stacked, child(arg), sharpness)
        case TableInterp(
            kind=kind,
            times=times,
            values=values,
            arg=arg,
            sharpness=sharpness,
            over=over,
        ):
            data = _eval_interp(kind, child(times), child(values), child(arg), sharpness)
            return GroupedRate(data=data, properties=(over,))
        case Lookup(table=ref, index=index, clamp=clamp):
            arr = jnp.asarray(child(ref))
            raw = jnp.asarray(child(index))
            i = jnp.asarray(jnp.trunc(raw), dtype=jnp.int32)
            if clamp:
                i = jnp.clip(i, 0, arr.shape[0] - 1)
            return jnp.take(arr, i, axis=0)
        case GaussianPulse(arg=arg, centre=centre, width=width, height=height):
            x = child(arg)
            c = child(centre)
            w = child(width)
            h = child(height)
            return h * jnp.exp(-0.5 * ((x - c) / w) ** 2)
        case _:
            evaluator = _RATE_EVALUATORS.get(type(expr))
            if evaluator is not None:
                return evaluator(
                    expr,
                    eval_child=child,
                    derived=derived,
                    pmap=pmap,
                    t=t,
                    y_arr=y_arr,
                    captures=captures,
                )
            raise TypeError(f"Unsupported rate expression {type(expr).__name__}.")


def _reject_post_roots(flow: FlowEdges) -> None:
    """Raise if a rate, adjustment value or split proportion of ``flow`` is post-stage.

    Post-solve outputs exist only after the solve, so no flow can read one.
    """
    roots: list[RateOps[Any]] = [flow.rate]
    for adj in flow.adjust:
        if isinstance(adj, (Multiply, Overwrite)):
            roots.append(adj.value)
        elif isinstance(adj, Transform):
            roots.extend(adj.args)
    roots.extend(split_roots(flow))
    for root in roots:
        if contains_post(root):
            raise ValueError(
                f"Flow {flow.name}: a rate cannot read a post-solve output. "
                "Outputs exist only after the solve; "
                "assign this expression to an OutputSet instead."
            )


def eval_closed(expr: RateOps[Run], derived: object) -> Any:
    """Evaluate a parameter-only rate expression against ``derived``.

    ``tanh(Param("s"))`` can multiply a flow and, once evaluated, a saved
    :class:`~summer4.results.output.Output`. This is that evaluation: constants
    and parameters only, including the unary and binary nodes built from them.
    An expression that reads time, compartment state, or another flow raises
    ``ValueError`` — it has to run inside the vector field, where those inputs
    exist. ``Output`` arithmetic then takes the array this returns.
    """
    if not isinstance(expr, RateOps):
        raise TypeError(f"eval_closed expects a rate expression, got {type(expr).__name__}.")
    stage = rate_stage(expr)
    if stage == "post" or contains_post(expr):
        raise ValueError(
            "eval_closed only evaluates parameter-only expressions "
            "(constants and parameters, including exp, log, tanh and pow of them). "
            "This expression depends on a post-solve output, which exists only after the solve."
        )
    if stage != "run":
        raise ValueError(
            "eval_closed only evaluates parameter-only expressions "
            "(constants and parameters, including exp, log, tanh and pow of them). "
            "This expression depends on time, compartment state, or another flow, "
            "so it has to be evaluated inside the vector field."
        )
    return _eval_rate(
        expr,
        derived=derived,
        flow_values={},
        flow_meta={},
        pmap=cast(PropertyMap, None),
        t=None,
        y_arr=None,
        captures={},
    )


def _as_array(value: Any) -> Any:
    import jax.numpy as jnp

    from summer4.jax.propertydata import PropertyData

    if isinstance(value, GroupedRate):
        return value.data
    if isinstance(value, PropertyData):
        return value.data
    return jnp.asarray(value)


def _group_codes_to_index(
    pmap: PropertyMap,
    gather_idx: NDArray[np.int32],
    properties: tuple[Property, ...],
) -> NDArray[np.int32]:
    """Map each gather row onto the last-axis index of a :class:`GroupedRate`."""
    if not properties:
        raise ValueError("GroupedRate alignment requires at least one property.")
    if len(properties) == 1:
        prop = properties[0]
        col_i = pmap.column_index(prop)
        codes = np.asarray(pmap.codes[gather_idx, col_i], dtype=np.int32)
        if np.any(codes == _NA):
            raise ValueError(
                f"Cannot align grouped rate over {prop.name!r}: "
                "some gather rows lack that property."
            )
        return codes

    groups = pmap.group_by(*properties)
    key_to_idx: dict[tuple[int, ...], int] = {}
    for i, traits in enumerate(groups):
        key_to_idx[tuple(t.code for t in traits)] = i
    cols = np.column_stack(
        [
            np.asarray(pmap.codes[gather_idx, pmap.column_index(p)], dtype=np.int32)
            for p in properties
        ]
    )
    if np.any(cols == _NA):
        names = ", ".join(p.name for p in properties)
        raise ValueError(
            f"Cannot align grouped rate over ({names}): some gather rows lack a property."
        )
    indices = np.empty(len(gather_idx), dtype=np.int32)
    for i, row in enumerate(cols):
        key = tuple(int(c) for c in row)
        try:
            indices[i] = key_to_idx[key]
        except KeyError as exc:
            names = ", ".join(p.name for p in properties)
            raise ValueError(
                f"Cannot align grouped rate over ({names}): "
                f"combination {key} is not present on the map."
            ) from exc
    return indices


def _align_grouped_rate(
    rate: GroupedRate,
    gather_idx: NDArray[np.int32],
    pmap: PropertyMap,
) -> Any:
    indices = _group_codes_to_index(pmap, gather_idx, rate.properties)
    return _as_array(rate)[..., indices]


def _align_rate(
    rate: Any,
    *,
    gather_idx: NDArray[np.int32],
    n_edges: int,
    pmap: PropertyMap,
    pair_src_codes: NDArray[np.int32] | None,
    pair_dest_codes: NDArray[np.int32] | None,
    pair_n_traits: int | None,
) -> Any:
    if isinstance(rate, GroupedRate):
        return _align_grouped_rate(rate, gather_idx, pmap)
    arr = _as_array(rate)
    shape = tuple(getattr(arr, "shape", ()))
    pmap_size = pmap.size
    if (
        pair_n_traits is not None
        and pair_src_codes is not None
        and pair_dest_codes is not None
        and len(shape) >= 2
        and shape[-2] == pair_n_traits
        and shape[-1] == pair_n_traits
    ):
        return arr[..., pair_dest_codes, pair_src_codes]
    if shape == () or shape == (1,):
        return arr
    if shape[-1] == pmap_size:
        return arr[..., gather_idx]
    if shape[-1] == n_edges:
        return arr
    hint = ""
    if pmap.parent_row is not None and shape[-1] == int(pmap.parent_row.max()) + 1:
        hint = (
            " It matches the size of the map this one was stratified from; "
            "lift it with arr[..., pmap.parent_row]."
        )
    raise ValueError(
        f"Rate last axis {shape[-1]} matches neither pmap.size {pmap_size} "
        f"nor n_edges {n_edges}.{hint}"
    )


def _eval_aligned(
    expr: RateOps[Any],
    *,
    flow: FlowEdges,
    derived: Any,
    flow_values: Mapping[str, Any],
    flow_meta: Mapping[str, FlowEdges],
    pmap: PropertyMap,
    gather_idx: NDArray[np.int32],
    t: object,
    y_arr: Any,
    captures: dict[str, GroupedRate],
    hoisted: Prepared | None = None,
    table: HoistTable | None = None,
    memo: Memo | None = None,
) -> Any:
    raw = _eval_rate(
        expr,
        derived=derived,
        flow_values=flow_values,
        flow_meta=flow_meta,
        pmap=pmap,
        t=t,
        y_arr=y_arr,
        captures=captures,
        hoisted=hoisted,
        table=table,
        memo=memo,
    )
    pair_src, pair_dest, pair_n = _pair_info(flow)
    return _align_rate(
        raw,
        gather_idx=gather_idx,
        n_edges=int(flow.weight.size),
        pmap=pmap,
        pair_src_codes=pair_src,
        pair_dest_codes=pair_dest,
        pair_n_traits=pair_n,
    )


def _apply_adjustments(
    rate: Any,
    flow: FlowEdges,
    *,
    derived: Any,
    flow_values: Mapping[str, Any],
    flow_meta: Mapping[str, FlowEdges],
    pmap: PropertyMap,
    gather_idx: NDArray[np.int32],
    t: object,
    y_arr: Any,
    captures: dict[str, GroupedRate],
    hoisted: Prepared | None = None,
    table: HoistTable | None = None,
    memo: Memo | None = None,
) -> Any:
    import jax.numpy as jnp

    prev: Any = rate
    for adj, mask in zip(flow.adjust, flow.adjust_masks, strict=True):
        if isinstance(adj, Transform):
            args = [
                _eval_aligned(
                    arg,
                    flow=flow,
                    derived=derived,
                    flow_values=flow_values,
                    flow_meta=flow_meta,
                    pmap=pmap,
                    gather_idx=gather_idx,
                    t=t,
                    y_arr=y_arr,
                    captures=captures,
                    hoisted=hoisted,
                    table=table,
                    memo=memo,
                )
                for arg in adj.args
            ]
            new: Any = adj.fn(prev, *args)
        else:
            value = _eval_aligned(
                adj.value,
                flow=flow,
                derived=derived,
                flow_values=flow_values,
                flow_meta=flow_meta,
                pmap=pmap,
                gather_idx=gather_idx,
                t=t,
                y_arr=y_arr,
                captures=captures,
                hoisted=hoisted,
                table=table,
                memo=memo,
            )
            new = value if isinstance(adj, Overwrite) else prev * value
        prev = jnp.where(jnp.asarray(mask), new, prev) if mask is not None else new
    return prev


def _dynamic_split_weight(
    static: Any,
    dyn: DynamicSplit,
    eval_value: Callable[[RateOps[Any]], Any],
    *,
    batch_shape: tuple[int, ...],
    name: str,
) -> Any:
    """Edge weights for a split whose proportions are rate expressions.

    Each edge's static weight is multiplied by its destination trait's proportion
    for every rate-valued split property, then renormalised within its group, so
    proportions act as relative weights. A group whose proportions are all zero
    carries no flow. Edges alone in their group keep their static weight.
    """
    import jax.numpy as jnp

    factor: Any = None
    for row, (prop, values) in enumerate(zip(dyn.names, dyn.values, strict=True)):
        evaluated = []
        for trait, expr in zip(dyn.traits[row], values, strict=True):
            value = jnp.asarray(eval_value(expr))
            try:
                value = jnp.broadcast_to(value, batch_shape)
            except ValueError as exc:
                raise ValueError(
                    f"Flow {name!r}: split[{prop!r}][{trait!r}] must evaluate to a scalar "
                    f"(per batch), got shape {value.shape}."
                ) from exc
            evaluated.append(value)
        table = jnp.stack(evaluated, axis=-1)
        codes = dyn.codes[row]
        gathered = table[..., np.maximum(codes, 0)]
        term = jnp.where(jnp.asarray(codes >= 0), gathered, 1.0)
        factor = term if factor is None else factor * term
    raw = static * factor
    totals = jnp.zeros((*raw.shape[:-1], dyn.n_groups), dtype=raw.dtype)
    totals = totals.at[..., dyn.group].add(raw)
    total = totals[..., dyn.group]
    positive = total > 0.0
    # Double-where keeps gradients finite where a group's total is zero.
    safe_total = jnp.where(positive, total, 1.0)
    weight = jnp.where(positive, raw / safe_total, 0.0)
    return jnp.where(jnp.asarray(dyn.singleton), static, weight)


def _scatter_add(target: Any, indices: NDArray[np.int32], values: Any) -> Any:
    return target.at[..., indices].add(values)


def _fuse_scatter_add(
    target: Any,
    index_parts: Sequence[NDArray[np.int32]],
    value_parts: Sequence[Any],
) -> Any:
    """One ``scatter-add`` over concatenated edge contributions.

    Empty ``index_parts`` leaves ``target`` unchanged. Index arrays stay host
    ``int32`` constants; values are concatenated on the last axis so batched
    leading dimensions on ``y`` still broadcast.
    """
    import jax.numpy as jnp

    if not index_parts:
        return target
    all_idx = np.concatenate([np.asarray(p, dtype=np.int32) for p in index_parts])
    all_vals = jnp.concatenate(list(value_parts), axis=-1)
    return _scatter_add(target, all_idx, all_vals)


def _infer_over(expr: RateOps[Any], pmap: PropertyMap) -> Property | None:
    """The property ``expr``'s value is grouped by, read from the expression; else ``None``.

    Grouped nodes are ``TableInterp`` (``over``), ``Reduce(group_by=)``,
    ``FlowRef(...).sum_by(p)`` and custom nodes with a ``group_by`` property (such
    as ``ForceOfInfection``). Arithmetic, ``Capture``, ``Defer`` and ``Item`` pass
    their children's grouping through. Evaluation checks the answer.
    """
    from summer4.flows.rates import Capture, Defer, rate_children

    match expr:
        case TableInterp(over=over):
            return over
        case Reduce(group_by=None):
            return None
        case Reduce(group_by=group_by):
            assert group_by is not None
            return pmap.get_property(group_by.name if isinstance(group_by, Property) else group_by)
        case FlowRef(reduce=("sum_by", name)):
            return pmap.get_property(name)
        case FlowRef() | Time() | Const() | FieldRef() | Params() | StateArray():
            return None
        case BinOp() | UnaryOp() | Capture() | Defer() | Item() | Lookup() | Interp():
            for child in rate_children(expr):
                found = _infer_over(child, pmap)
                if found is not None:
                    return found
            return None
        case _:
            custom = getattr(expr, "group_by", None)
            if isinstance(custom, Property):
                return custom
            for child in rate_children(expr):
                found = _infer_over(child, pmap)
                if found is not None:
                    return found
            return None


def _collect_capture_meta(expr: RateOps[Any], pmap: PropertyMap) -> dict[str, tuple[Property, ...]]:
    """Walk a rate tree for captures: ``Capture`` nodes and nodes exposing ``__capture_meta__``.

    A plain ``Capture(name, inner)`` records the grouping inferred from
    ``inner``, so a :class:`~summer4.results.plan.GroupedOutput` of it is
    labelled by its property like a ``ForceOfInfection`` capture.
    """
    from summer4.flows.rates import Capture, rate_children

    out: dict[str, tuple[Property, ...]] = {}
    if isinstance(expr, Capture):
        over = _infer_over(expr.inner, pmap)
        if over is not None:
            out[expr.name] = (over,)
    meta_fn = getattr(expr, "__capture_meta__", None)
    if callable(meta_fn):
        name, props = meta_fn()
        out[name] = props
    custom = getattr(expr, "__capture_children__", None)
    children = custom() if callable(custom) else rate_children(expr)
    for child in children:
        out.update(_collect_capture_meta(child, pmap))
    return out


def _rate_flow_deps(flows: Mapping[str, FlowEdges]) -> frozenset[str]:
    """Flow names referenced by any rate / adjustment via ``FlowRef``."""
    names: set[str] = set()
    for flow in flows.values():
        names |= flow_rate_refs(flow)
    return frozenset(names)


def _flow_digest(flow: FlowEdges, edge_map: EdgeMap) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(flow.name.encode())
    hasher.update(type(flow).__name__.encode())
    hasher.update(edge_map.table.codes.tobytes())
    hasher.update(np.ascontiguousarray(flow.weight).tobytes())
    hasher.update(np.ascontiguousarray(flow.scale).tobytes())
    hasher.update(_rate_bytes(flow.rate))
    hasher.update(b"abs1" if flow.absolute else b"abs0")
    for adj, mask in zip(flow.adjust, flow.adjust_masks, strict=True):
        hasher.update(_adjust_bytes(adj))
        hasher.update(b"nomask" if mask is None else np.ascontiguousarray(mask).tobytes())
    dyn = getattr(flow, "dynamic_split", None)
    if dyn is not None:
        hasher.update(dyn.digest_bytes())
    return hasher.digest()


def _model_digest(
    pmap: PropertyMap,
    order: tuple[str, ...],
    flows: Mapping[str, FlowEdges],
    edge_maps: Mapping[str, EdgeMap],
    prepare_fn: PrepareFn | None = None,
    hoist: bool = True,
    init_plan: InitPlan | None = None,
    fuse_compartment_updates: bool = True,
) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(pmap.codes.tobytes())
    if pmap.parent_row is not None:
        hasher.update(pmap.parent_row.tobytes())
    for name in order:
        hasher.update(_flow_digest(flows[name], edge_maps[name]))
    hasher.update(b"pf")
    hasher.update(_callable_key(prepare_fn).encode() if prepare_fn is not None else b"0")
    hasher.update(b"hoist1" if hoist else b"hoist0")
    hasher.update(b"fuse1" if fuse_compartment_updates else b"fuse0")
    hasher.update(init_plan.digest_bytes() if init_plan is not None else b"noinit")
    return hasher.digest()


@dataclass(frozen=True, slots=True)
class SaveContext:
    """Snapshot of one field evaluation, which save quantities read.

    ``derived`` is the prepared parameters. ``evaluate`` evaluates a rate
    expression at this ``t`` and state, sharing the call's hoisted values and
    memo, so a saved expression that a flow also uses is not recomputed.
    """

    t: Any
    y: Any
    dy: Any
    derived: Any
    flows: Mapping[str, Any]
    captures: Mapping[str, GroupedRate] = field(default_factory=dict)
    evaluate: Callable[[RateOps[Any]], Any] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CompiledModel:
    """Static compiled flows over one :class:`PropertyMap`.

    Entirely static: pass as ``jax.jit(..., static_argnums=0)`` rather than
    registering a pytree. The digest covers float arrays (``weight``, ``scale``,
    adjust masks) as well as topology, so two models that differ only in split
    proportions do not collide in the jit cache.

    ``prepare_fn``, :class:`Transform` callables and :func:`defer` functions hash by
    identity, so a lambda defined inside a loop retraces every call.
    """

    pmap: PropertyMap
    order: tuple[str, ...]
    flows: Mapping[str, FlowEdges]
    edge_maps: Mapping[str, EdgeMap]
    prepare_fn: PrepareFn | None = None
    hoist_table: HoistTable | None = None
    hoist: bool = True
    fuse_compartment_updates: bool = True
    init_plan: InitPlan | None = None
    capture_meta: Mapping[str, tuple[Property, ...]] = field(default_factory=dict)
    _digest: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_digest",
            _model_digest(
                self.pmap,
                self.order,
                self.flows,
                self.edge_maps,
                prepare_fn=self.prepare_fn,
                hoist=self.hoist,
                init_plan=self.init_plan,
                fuse_compartment_updates=self.fuse_compartment_updates,
            ),
        )

    def prepare(self, params: object) -> Prepared:
        """Run-start stage: apply ``prepare_fn`` and evaluate hoisted rate slots.

        Python ``float`` leaves are promoted to floating JAX arrays so Diffrax's
        equinox ``filter_jit`` treats them as dynamic across parameter draws.
        """
        if isinstance(params, Prepared):
            return Prepared(box_float_leaves(params.params), params.hoisted)
        p = params if self.prepare_fn is None else self.prepare_fn(params)
        p = box_float_leaves(p)
        table = self.hoist_table
        if table is None or not table.entries:
            return Prepared(p, ())
        import jax.numpy as jnp

        hoisted: list[Any] = []
        memo: Memo = {}
        for entry in table.entries:
            if entry.part == "value":
                hoisted.append(
                    _eval_rate(
                        entry.node,
                        derived=p,
                        flow_values={},
                        flow_meta={},
                        pmap=self.pmap,
                        t=None,
                        y_arr=None,
                        captures={},
                        memo=memo,
                    )
                )
            elif entry.part == "breakpoints":
                assert isinstance(entry.node, Interp)
                stacked = jnp.stack(
                    [
                        jnp.asarray(
                            _eval_rate(
                                bp,
                                derived=p,
                                flow_values={},
                                flow_meta={},
                                pmap=self.pmap,
                                t=None,
                                y_arr=None,
                                captures={},
                                memo=memo,
                            )
                        )
                        for bp in entry.node.breakpoints
                    ]
                )
                hoisted.append(stacked)
            else:
                assert isinstance(entry.node, Interp)
                stacked = jnp.stack(
                    [
                        jnp.asarray(
                            _eval_rate(
                                val,
                                derived=p,
                                flow_values={},
                                flow_meta={},
                                pmap=self.pmap,
                                t=None,
                                y_arr=None,
                                captures={},
                                memo=memo,
                            )
                        )
                        for val in entry.node.values
                    ]
                )
                hoisted.append(stacked)
        return Prepared(p, tuple(hoisted))

    def initial_state(self, params: object) -> Any:
        """Evaluate the attached initial population (ledger ``L5``)."""
        from summer4.jax.propertydata import PropertyData

        if self.init_plan is None:
            raise ValueError(
                "No initial population: call FlowModel.set_initial_population or pass y0."
            )
        prepared = params if isinstance(params, Prepared) else self.prepare(params)
        result = self.init_plan.evaluate(prepared.params)
        assert isinstance(result, PropertyData)
        return result

    def edges(self, name: str) -> EdgeMap:
        """Return the :class:`EdgeMap` for the named flow."""
        try:
            return self.edge_maps[name]
        except KeyError:
            raise KeyError(f"Unknown flow {name!r}. Known: {list(self.edge_maps)}") from None

    def observe(
        self,
        t: object,
        y: object,
        params: object,
        *,
        keep: frozenset[str] | None = None,
    ) -> SaveContext:
        """Evaluate the field once and return ``dy`` plus per-flow masses.

        ``keep`` restricts which flow masses appear in
        :attr:`SaveContext.flows` after the step. Rate expressions still see
        every intermediate mass during the loop; pruning happens at the end.
        Pass ``None`` to keep every flow (the default).
        """
        import jax.numpy as jnp

        from summer4.jax.propertydata import PropertyData
        from summer4.jax.state import State, unpack_state

        if not isinstance(params, Prepared):
            params = self.prepare(params)
        prepared = params
        y_arr, rebox = unpack_state(y, self.pmap)
        derived = prepared.params
        memo: Memo = {}
        dy: Any = jnp.zeros_like(y_arr)
        flow_values: dict[str, Any] = {}
        captures: dict[str, GroupedRate] = {}
        pmap = self.pmap
        table = self.hoist_table if self.hoist else None
        fuse = self.fuse_compartment_updates
        idx_parts: list[NDArray[np.int32]] = []
        val_parts: list[Any] = []
        for name in self.order:
            flow = self.flows[name]
            gather = _gather_idx(flow)
            rate: Any = _eval_aligned(
                flow.rate,
                flow=flow,
                derived=derived,
                flow_values=flow_values,
                flow_meta=self.flows,
                pmap=pmap,
                gather_idx=gather,
                t=t,
                y_arr=y_arr,
                captures=captures,
                hoisted=prepared,
                table=table,
                memo=memo,
            )
            rate = rate * jnp.asarray(flow.scale)
            rate = _apply_adjustments(
                rate,
                flow,
                derived=derived,
                flow_values=flow_values,
                flow_meta=self.flows,
                pmap=pmap,
                gather_idx=gather,
                t=t,
                y_arr=y_arr,
                captures=captures,
                hoisted=prepared,
                table=table,
                memo=memo,
            )
            weight: Any = jnp.asarray(flow.weight)
            dyn = getattr(flow, "dynamic_split", None)
            if dyn is not None:
                weight = _dynamic_split_weight(
                    weight,
                    dyn,
                    lambda expr: _eval_rate(
                        expr,
                        derived=derived,
                        flow_values=flow_values,
                        flow_meta=self.flows,
                        pmap=pmap,
                        t=t,
                        y_arr=y_arr,
                        captures=captures,
                        hoisted=prepared,
                        table=table,
                        memo=memo,
                    ),
                    batch_shape=tuple(y_arr.shape[:-1]),
                    name=name,
                )
            match flow:
                case EntryEdges(dest_idx=dest_idx):
                    mass = rate * weight
                    flow_values[name] = mass
                    if fuse:
                        idx_parts.append(dest_idx)
                        val_parts.append(mass)
                    else:
                        dy = _scatter_add(dy, dest_idx, mass)
                case ExitEdges(src_idx=src_idx):
                    src_y = y_arr[..., src_idx]
                    contrib = rate if flow.absolute else rate * src_y
                    mass = contrib * weight
                    flow_values[name] = mass
                    if fuse:
                        idx_parts.append(src_idx)
                        val_parts.append(-mass)
                    else:
                        dy = _scatter_add(dy, src_idx, -mass)
                case TransitionEdges(src_idx=src_idx, dest_idx=dest_idx):
                    src_y = y_arr[..., src_idx]
                    contrib = rate if flow.absolute else rate * src_y
                    mass = contrib * weight
                    flow_values[name] = mass
                    if fuse:
                        idx_parts.append(src_idx)
                        val_parts.append(-mass)
                        idx_parts.append(dest_idx)
                        val_parts.append(mass)
                    else:
                        dy = _scatter_add(dy, src_idx, -mass)
                        dy = _scatter_add(dy, dest_idx, mass)
        if fuse:
            dy = _fuse_scatter_add(dy, idx_parts, val_parts)
        all_flow_values = flow_values  # unpruned, for saved expressions
        if keep is not None:
            retain = keep | _rate_flow_deps(self.flows)
            flow_values = {k: v for k, v in flow_values.items() if k in retain}
        y_boxed = rebox(y_arr) if not isinstance(y, (PropertyData, State)) else y
        if isinstance(y, State):
            y_out: Any = y
            dy_out: Any = State(
                compartments=PropertyData(y.compartments.pmap, dy),
                ledgers=y.ledgers,
            )
        elif isinstance(y, PropertyData):
            y_out = y
            dy_out = y._with_data(dy)
        else:
            y_out = y_boxed
            dy_out = dy

        def evaluate(expr: RateOps[Any]) -> Any:
            return _eval_rate(
                expr,
                derived=derived,
                flow_values=all_flow_values,
                flow_meta=self.flows,
                pmap=pmap,
                t=t,
                y_arr=y_arr,
                captures=captures,
                hoisted=prepared,
                table=table,
                memo=memo,
            )

        return SaveContext(
            t=t,
            y=y_out,
            dy=dy_out,
            derived=derived,
            flows=flow_values,
            captures=captures,
            evaluate=evaluate,
        )

    def vector_field(self, t: object, y: object, params: object) -> Any:
        """Return ``dy/dt`` for state ``y`` (JAX arrays, PropertyData, or State)."""
        return self.observe(t, y, params).dy

    def expand(self, plan: Any) -> Any:
        """Fill an empty (EVERYTHING) plan, and give each saved expression its ``over``.

        ``EVERYTHING`` saves compartments, every flow and every captured grouped
        rate. A :class:`~summer4.results.plan.SavedExpr` with ``over=None`` whose
        expression is grouped by a property gets that property.
        """
        from summer4.results.plan import (
            Compartments,
            FlowMass,
            GroupedOutput,
            SavedExpr,
            SavePlan,
            SaveRequest,
        )

        if not isinstance(plan, SavePlan):
            raise TypeError(f"Expected SavePlan, got {type(plan).__name__}.")
        if plan.requests:
            resolved: dict[str, SaveRequest] = {}
            changed = False
            for key, req in plan.requests.items():
                what = req.what
                if isinstance(what, SavedExpr) and what.over is None:
                    over = _infer_over(what.expr, self.pmap)
                    if over is not None:
                        req = replace(req, what=SavedExpr(what.expr, over=over))
                        changed = True
                resolved[key] = req
            if not changed:
                return plan
            return SavePlan(
                requests=resolved,
                ts=plan.ts,
                dense=plan.dense,
                solver_stats=plan.solver_stats,
            )
        requests: dict[str, SaveRequest] = {
            "compartments": SaveRequest(Compartments()),
        }
        for name in self.order:
            requests[name] = SaveRequest(FlowMass(flow=name))
        for cap_name in self.capture_meta:
            requests[cap_name] = SaveRequest(GroupedOutput(name=cap_name))
        return SavePlan(
            requests=requests,
            ts=plan.ts,
            dense=plan.dense,
            solver_stats=plan.solver_stats,
        )

    def describe(
        self,
        plan: Any,
        *,
        params: object | None = None,
        t0: float = 0.0,
        y0: object | None = None,
        n_saves: int | None = None,
        dt: float = 1.0,
        steps: int | None = None,
    ) -> Any:
        """Return output shapes and memory footprint without solving.

        Each output is sized from its own save group's ``ts`` (per-request times
        override the plan default).

        Pass ``params`` (or a pytree of ``jax.ShapeDtypeStruct`` stand-ins) when
        the model's rates or saved expressions read them. ``None`` remains valid
        for models that ignore params.
        """
        import jax

        from summer4.jax.propertydata import PropertyData
        from summer4.results.eval import build_save_fn
        from summer4.results.groups import group_requests
        from summer4.results.plan import OutputShape, PlanDescription, SavePlan

        expanded = self.expand(plan)
        if not isinstance(expanded, SavePlan):
            raise TypeError("expand must return SavePlan")
        if y0 is None:
            y0 = PropertyData.wrap(self.pmap, np.zeros(self.pmap.size))
        save_fn = build_save_fn(expanded, pmap=self.pmap, edge_maps=dict(self.edge_maps))
        keep = expanded.flow_reads()

        def _one(t: object, y: object, params: object) -> Any:
            ctx = self.observe(t, y, params, keep=keep)
            return save_fn(ctx)

        try:
            shaped = jax.eval_shape(_one, t0, y0, params)
        except Exception as exc:
            raise ValueError(
                f"SavePlan failed shape inference (every saved quantity must have a "
                f"static shape): {exc}"
            ) from exc

        if n_saves is not None:
            default_ts = t0 + float(dt) * np.arange(int(n_saves), dtype=np.float64)
        elif expanded.ts is not None:
            default_ts = np.asarray(expanded.ts, dtype=np.float64)
        elif steps is not None:
            default_ts = t0 + float(dt) * np.arange(int(steps) + 1, dtype=np.float64)
        else:
            default_ts = np.asarray([t0], dtype=np.float64)

        groups = group_requests(expanded, default_ts)
        key_to_n = {key: int(g.ts.size) for g in groups for key in g.keys}

        outputs: list[OutputShape] = []
        total = 0
        for key in expanded.requests:
            leaf = shaped[key]
            if hasattr(leaf, "data"):
                leaf = leaf.data
            shape = tuple(int(s) for s in getattr(leaf, "shape", ()))
            n = key_to_n[key]
            full_shape = (n, *shape)
            dtype = str(getattr(leaf, "dtype", "float64"))
            itemsize = np.dtype(dtype).itemsize if dtype else 8
            nbytes = int(np.prod(full_shape)) * int(itemsize)
            outputs.append(OutputShape(key=key, shape=full_shape, dtype=dtype, nbytes=nbytes))
            total += nbytes
        return PlanDescription(
            outputs=tuple(outputs),
            n_saves=int(default_ts.size),
            total_nbytes=total,
        )

    def run(
        self,
        params: object,
        y0: object | None = None,
        *,
        t0: float,
        t1: float | None = None,
        dt: float,
        steps: int | None = None,
        save: Any = None,
        solver: str | Any | None = None,
        epoch: Any = None,
        rtol: float | None = None,
        atol: float | None = None,
        max_steps: int | None = None,
        throw: bool | None = None,
        outputs: Any = None,
    ) -> Any:
        """Integrate and return a :class:`~summer4.results.Result`.

        With ``outputs`` (an :class:`~summer4.results.OutputSet`), solve for
        what it needs and return its evaluated outputs instead. That is::

            result = model.run(params, ..., save=outputs.plan(save))
            return outputs.evaluate(result, params)

        Exactly one of ``t1`` / ``steps``. With no ``solver`` the default is used:
        ``summer4.solvers.default_solver()``, which is one line::

            Diffrax(
                diffrax.Tsit5(),
                stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
            )

        ``rtol`` / ``atol`` override those two tolerances. ``set_default_solver(...)`` and
        the ``SUMMER4_SOLVER`` environment variable change the default for the process; an
        explicit ``solver`` always wins. ``dt`` is required: with an adaptive solver it is
        the first step size (``dt0``), and it also sets the default save grid
        (``t0, t0 + dt, ...``) when the ``SavePlan`` has no ``ts``. The solver takes
        whatever steps accuracy needs between saves (up to ``max_steps``). Pass
        ``solver="euler"`` for fixed steps of exactly ``dt``.

        ``solver`` is a backend —
        :class:`~summer4.solvers.Diffrax` holding your own diffrax solver,
        stepsize controller, adjoint and event; :class:`~summer4.solvers.Euler`;
        or any :class:`~summer4.solvers.SolverBackend` — or sugar for one: a
        name (``"euler"``, ``"heun"``, ``"tsit5"``, ``"dopri5"``) or a bare
        diffrax solver, with ``rtol`` / ``atol`` building a ``PIDController``.
        With no ``y0``, uses :meth:`initial_state` when an initial population
        is attached.

        ``throw`` is passed to diffrax when a bool is given; the default
        (``None`` → ``False``) leaves failure visible on
        :attr:`~summer4.results.SolverInfo.ok` instead of raising.

        Exactly equivalent to::

            prepared = model.prepare(params)
            y0 = model.initial_state(prepared) if y0 is None else y0
            plan = model.expand(EVERYTHING if save is None else save)
            spec = SolveSpec.window(t0=t0, t1=t1, dt=dt, steps=steps,
                                    max_steps=max_steps, throw=throw, dense=plan.dense)
            backend = resolve_solver(solver, rtol=rtol, atol=atol)
            out = backend.solve(model, y0=y0, params=prepared, spec=spec, plan=plan)
            return model.assemble_result(plan, out, spec=spec, epoch=epoch)
        """
        from summer4.results.plan import EVERYTHING, SavePlan
        from summer4.solvers.base import SolveSpec
        from summer4.solvers.resolve import resolve_solver

        if outputs is not None:
            from summer4.results.outputset import OutputSet

            if not isinstance(outputs, OutputSet):
                raise TypeError(f"outputs must be an OutputSet, got {type(outputs).__name__}.")
            if save is not None and not isinstance(save, SavePlan):
                raise TypeError(f"save must be a SavePlan, got {type(save).__name__}.")
            result = self.run(
                params,
                y0,
                t0=t0,
                t1=t1,
                dt=dt,
                steps=steps,
                save=outputs.plan(save),
                solver=solver,
                epoch=epoch,
                rtol=rtol,
                atol=atol,
                max_steps=max_steps,
                throw=throw,
            )
            return outputs.evaluate(result, params)

        prepared = self.prepare(params)
        if y0 is None:
            y0 = self.initial_state(prepared)
        if save is None:
            save = EVERYTHING
        if not isinstance(save, SavePlan):
            raise TypeError(f"save must be a SavePlan, got {type(save).__name__}.")
        plan = self.expand(save)
        spec = SolveSpec.window(
            t0=t0,
            t1=t1,
            dt=dt,
            steps=steps,
            max_steps=max_steps,
            throw=throw,
            dense=bool(plan.dense),
        )
        backend = resolve_solver(solver, rtol=rtol, atol=atol)
        out = backend.solve(self, y0=y0, params=prepared, spec=spec, plan=plan)
        return self.assemble_result(plan, out, spec=spec, epoch=epoch)

    def assemble_result(
        self,
        plan: Any,
        out: Any,
        *,
        spec: Any,
        epoch: Any = None,
    ) -> Any:
        """Wrap a backend's :class:`~summer4.solvers.SolveOutput` as a :class:`Result`.

        ``plan`` is the expanded plan the backend saved (:meth:`expand`) and
        ``spec`` the :class:`~summer4.solvers.SolveSpec` it integrated; each
        saved array becomes an :class:`~summer4.results.Output` on its group's
        save times, and the end state becomes ``Result.final_state``.
        """
        from summer4.jax.propertydata import PropertyData
        from summer4.results.eval import dims_for_quantity, values_for
        from summer4.results.groups import group_requests
        from summer4.results.output import Output
        from summer4.results.plan import GroupedOutput
        from summer4.results.result import Result
        from summer4.time import Epoch, TimeAxis, TimeAxisKind

        default_ts = spec.save_ts(plan)
        groups = group_requests(plan, default_ts)
        key_to_group = {key: g for g in groups for key in g.keys}
        axis_epoch = epoch if isinstance(epoch, Epoch) else epoch

        outputs: dict[str, Output] = {}
        for key, req in plan.requests.items():
            dims: tuple[str, ...]
            if isinstance(req.what, GroupedOutput) and req.what.name in self.capture_meta:
                props = self.capture_meta[req.what.name]
                dims = ("time", props[0].name) if props else ("time",)
            else:
                dims = dims_for_quantity(req.what)
            group = key_to_group[key]
            outputs[key] = Output(
                times=TimeAxis(values=group.ts, epoch=axis_epoch, kind=TimeAxisKind.GRID),
                values=values_for(req, out.saved[key], self),
                dims=dims,
            )

        return Result(
            times=TimeAxis(values=default_ts, epoch=axis_epoch, kind=TimeAxisKind.GRID),
            outputs=outputs,
            solver=out.stats,
            dense=out.dense,
            _state_pmap=self.pmap if out.dense is not None else None,
            final_state=(
                None if out.final_state is None else PropertyData(self.pmap, out.final_state)
            ),
            final_time=out.final_time,
        )

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompiledModel):
            return NotImplemented
        return self._digest == other._digest


class FlowModel:
    """Named flows over one :class:`PropertyMap`, compiled to a vector field."""

    def __init__(self, pmap: PropertyMap) -> None:
        self.pmap = pmap
        self.flows: list[FlowLike] = []
        self._initial_population: InitialPopulation | None = None

    def add_flow(self, flow: FlowLike) -> FlowRef:
        """Register a named flow and return a :class:`FlowRef` to it.

        Names must be unique. Use the returned ref in later rate expressions
        (``death.sum_by()``, ``death.sum_by(location)``).
        """
        if any(existing.name == flow.name for existing in self.flows):
            raise ValueError(f"Duplicate flow name {flow.name!r}.")
        self.flows.append(flow)
        return FlowRef(flow.name)

    def _index_of(self, name: str) -> int:
        for i, flow in enumerate(self.flows):
            if flow.name == name:
                return i
        known = ", ".join(repr(f.name) for f in self.flows)
        raise KeyError(f"Unknown flow {name!r}. Known: {{{known}}}")

    def stratify(self, prop: Property, where: Selector | None = None) -> None:
        """Stratify this model's map in place; declared flows re-resolve at ``compile()``.

        Does not validate flows eagerly — the same errors as a map-first build
        surface when :meth:`compile` runs. A :class:`CompiledModel` produced
        before this call is unchanged (frozen against the old map).
        """
        self.pmap = self.pmap.stratify(prop, where)

    def copy(self) -> FlowModel:
        """Return an independent builder with the same map, flows and initial population."""
        other = FlowModel(self.pmap)
        other.flows = list(self.flows)
        other._initial_population = self._initial_population
        return other

    def update_flow(self, name: str, /, **changes: object) -> FlowRef:
        """Replace fields of a declared flow (source, dest, rate, split, pairing, adjust, ...)."""
        if "name" in changes:
            raise ValueError("Flow names cannot be changed.")
        i = self._index_of(name)
        flow = self.flows[i]
        allowed = {f.name for f in fields(flow)}
        unknown = set(changes) - allowed
        if unknown:
            raise TypeError(
                f"Unknown field(s) {sorted(unknown)} for {type(flow).__name__}. "
                f"Allowed: {sorted(allowed)}"
            )
        self.flows[i] = replace(flow, **cast(Any, changes))
        return FlowRef(name)

    def adjust_flow(self, name: str, /, *adjustments: object) -> FlowRef:
        """Append adjustments to a declared flow; precedence decides evaluation order."""
        if not adjustments:
            raise ValueError("adjust_flow requires at least one adjustment.")
        i = self._index_of(name)
        flow = self.flows[i]
        return self.update_flow(name, adjust=(*flow.adjust, *adjustments))

    def set_initial_population(
        self,
        base: Mapping[Any, Any] | InitialPopulation | Sequence[tuple[Any, Any]],
        splits: Sequence[Any] = (),
    ) -> InitialPopulation:
        """Attach a declarative initial population (replaces any previous)."""
        if isinstance(base, InitialPopulation):
            if splits:
                raise ValueError("Pass splits= only when base is a mapping, not InitialPopulation.")
            pop = base
        else:
            from summer4.flows.initial import Split

            pop = InitialPopulation(base, splits=tuple(splits))
            del Split
        self._initial_population = pop
        return pop

    def compile(
        self,
        *,
        prepare_fn: PrepareFn | None = None,
        hoist: bool = True,
        fuse_compartment_updates: bool = True,
        fuse_reductions: bool = True,
        init: InitialPopulation | None = None,
        strict_pairing: bool = True,
    ) -> CompiledModel:
        """Actualize joins once and return a :class:`CompiledModel`.

        ``fuse_compartment_updates`` (default True) applies all compartment
        updates with one sparse ``scatter-add`` after the per-flow mass loop.
        Set False to restore the previous per-flow scatters (A/B and debugging).
        Source-state gathers stay per-flow: concatenating them and slicing
        adds ``slice``→``pad`` cost under ``grad`` (see
        ``futureplans/vf-gather-and-mul-followups.md``).

        ``fuse_reductions`` (default True) rewrites each rate (and ``Multiply`` /
        ``Overwrite`` value) that is a weighted sum of two or more scalar
        ``Reduce(where=...)`` terms, ``sum_k c_k * Reduce(where=sel_k)`` with
        constant or parameter-only ``c_k``, into one gather and dot product with a
        per-compartment weight vector built once per run
        (:mod:`summer4.flows.fuse_reduce`). Results agree to floating-point
        rounding. Set False to keep the term-by-term form (A/B and debugging).

        To compute several values from the parameters, time and state at once
        (what a ``derived_fn`` did before step 41), read them through
        ``field_refs(defer(f)(Params(), y=StateArray(), t=Time()), Schema)``.
        """
        from summer4.flows.stages import HoistTable, build_hoist_table, roots_of

        if not self.flows:
            raise ValueError("FlowModel has no flows.")
        if init is not None and self._initial_population is not None:
            raise ValueError(
                "Initial population set twice: both set_initial_population and compile(init=)."
            )
        pop = init if init is not None else self._initial_population
        init_plan = pop.compile(self.pmap) if pop is not None else None
        actualized = topo_sort(
            [actualize(flow, self.pmap, strict_pairing=strict_pairing) for flow in self.flows]
        )
        for flow in actualized:
            _reject_post_roots(flow)
        flows = {flow.name: flow for flow in actualized}
        if fuse_reductions:
            from summer4.flows.fuse_reduce import fuse_flows

            flows = fuse_flows(flows, self.pmap)
            actualized = [flows[flow.name] for flow in actualized]
        order = tuple(flow.name for flow in actualized)
        edge_maps = {flow.name: flow.edge_map for flow in actualized}
        capture_meta: dict[str, tuple[Property, ...]] = {}
        for flow in actualized:
            capture_meta.update(_collect_capture_meta(flow.rate, self.pmap))
            for adj in flow.adjust:
                if hasattr(adj, "value"):
                    capture_meta.update(_collect_capture_meta(adj.value, self.pmap))
                elif hasattr(adj, "args"):
                    for arg in adj.args:
                        capture_meta.update(_collect_capture_meta(arg, self.pmap))
            for root in split_roots(flow):
                capture_meta.update(_collect_capture_meta(root, self.pmap))
        if hoist:
            hoist_table = build_hoist_table(roots_of(flows, order))
        else:
            hoist_table = HoistTable(entries=(), slot={})
        return CompiledModel(
            pmap=self.pmap,
            order=order,
            flows=flows,
            edge_maps=edge_maps,
            prepare_fn=prepare_fn,
            hoist_table=hoist_table,
            hoist=hoist,
            fuse_compartment_updates=fuse_compartment_updates,
            init_plan=init_plan,
            capture_meta=capture_meta,
        )


def _euler_jax(
    vf: Callable[..., Any],
    t0: object,
    y0: object,
    params: object,
    dt: float,
    steps: int,
) -> Any:
    import jax
    import jax.numpy as jnp

    from summer4.jax.propertydata import PropertyData
    from summer4.jax.state import State, unpack_state

    y_arr, rebox = unpack_state(y0)
    t0_j: Any = jnp.asarray(t0)
    dt_j: Any = jnp.asarray(dt)

    def body(carry: tuple[Any, Any], unused: Any) -> tuple[tuple[Any, Any], None]:
        del unused
        t, y = carry
        y_in = rebox(y)
        dy = vf(t, y_in, params)
        if isinstance(dy, State):
            dy_arr = dy.compartments.data
        elif isinstance(dy, PropertyData):
            dy_arr = dy.data
        else:
            dy_arr = dy
        return (t + dt_j, y + dt_j * dy_arr), None

    (_t_final, y_final), _ = jax.lax.scan(body, (t0_j, y_arr), xs=None, length=int(steps))
    return rebox(y_final)


def euler(
    vf: Callable[..., Any],
    t0: object,
    y0: object,
    params: object,
    *,
    dt: float,
    steps: int,
) -> Any:
    """Forward Euler via ``lax.scan``: ``y <- y + dt * vf(t, y, params)``.

    Returns the final state only. For trajectories use :meth:`CompiledModel.run`.
    For a NumPy reference stepper see :func:`numpy_euler`.
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    return _euler_jax(vf, t0, y0, params, dt, steps)


def numpy_euler(
    vf: Callable[..., Any],
    t0: object,
    y0: object,
    params: object,
    *,
    dt: float,
    steps: int,
) -> Any:
    """NumPy reference Euler loop. Used in tests; not the compiled JAX path."""
    from summer4.jax.propertydata import PropertyData
    from summer4.jax.state import State, unpack_state

    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    y: Any = y0
    t: Any = t0
    dt_f = float(dt)
    for _ in range(int(steps)):
        dy = vf(t, y, params)
        y_arr, rebox = unpack_state(y)
        if isinstance(dy, State):
            dy_data = dy.compartments.data
        elif isinstance(dy, PropertyData):
            dy_data = dy.data
        else:
            dy_data = dy
        y = rebox(np.asarray(y_arr) + dt_f * np.asarray(dy_data))
        t = np.asarray(t) + dt_f
    return y
