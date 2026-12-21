"""Named outputs as a DAG over save specs, other outputs, and parameters.

Leaves are save specs (:class:`~summer4.results.plan.Compartments`,
:class:`~summer4.results.plan.FlowMass`, and the other quantities). A chain
such as ``Compartments().sum_by()`` or ``FlowMass("infection").midpoint()`` is
still that leaf: the reduction runs in :meth:`OutputSet.evaluate`, not in the
solver. Interior nodes are arithmetic and the same post-ops on
:meth:`OutputSet.ref`. :meth:`OutputSet.plan` contributes only the distinct
leaves, so a calibration run does not materialise series it never saves.

The DAG is static. Evaluating it inside ``jit`` unrolls one step per named
output; the arithmetic itself is traced. ``cumsum(start=)`` and
``cumulative_integral()`` still need a concrete time axis, as
:meth:`~summer4.results.output.Output.cumsum` does.
"""

from __future__ import annotations

import itertools
import string
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from summer4.flows._stage_markers import Post
from summer4.flows.rates import BinOp, Defer, Item, RateOps, UnaryOp, rate_children
from summer4.properties import Property, Trait
from summer4.results.expr import (
    _SAVE_SPECS,
    OutputRef,
    PostOp,
    PostValue,
    Saved,
    _is_numeric,
    eval_post,
    node_stage,
)
from summer4.results.output import Output
from summer4.results.plan import (
    Compartments,
    FlowMass,
    Quantity,
    SavedExpr,
    SavePlan,
    SaveRequest,
)
from summer4.results.result import Result
from summer4.selectors import Dest, Selector, Source

if TYPE_CHECKING:
    from summer4.flows.stages import Stage


def _ref_list(expr: RateOps[Any]) -> list[str]:
    """Names this expression reads, in walk order, without duplicates."""
    found: list[str] = []
    seen: set[int] = set()

    def walk(node: RateOps[Any]) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, OutputRef) and node.name not in found:
            found.append(node.name)
        for child in rate_children(node):
            walk(child)

    walk(expr)
    return found


def _leaves(expr: RateOps[Any]) -> list[Quantity]:
    """The save specs this expression reads, in walk order (a shared node is walked once)."""
    found: list[Quantity] = []
    seen: set[int] = set()

    def walk(node: RateOps[Any]) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, Saved):
            found.append(node.quantity)
        for child in rate_children(node):
            walk(child)

    walk(expr)
    return found


def _same(left: Quantity, right: Quantity) -> bool:
    return left == right


def _as_named_array(name: str, value: Any) -> Any:
    """An array-valued named output, as a JAX array (a pytree leaf of the Result)."""
    import jax.numpy as jnp

    if not _is_numeric(value):
        raise TypeError(
            f"Output {name!r} evaluated to {type(value).__name__}, not an Output or an array."
        )
    return jnp.asarray(value)


type FlowValues = Literal["rate", "midpoint"]
type Naming = str | Callable[[str, tuple[Trait, ...]], str]
type By = Property | Sequence[Property | tuple[Property, ...]]

DEFAULT_NAMING = "X{prop}_{trait}"
"""summer2 port naming: ``prevXage_15Xreach_reachable``."""


def _groupings(by: By) -> list[tuple[Property, ...]]:
    if isinstance(by, Property):
        return [(by,)]
    groupings: list[tuple[Property, ...]] = []
    for item in by:
        grouping = (item,) if isinstance(item, Property) else tuple(item)
        if not grouping or not all(isinstance(p, Property) for p in grouping):
            raise TypeError(
                "by= takes a Property, or a sequence of Properties and tuples of Properties; "
                f"got {item!r}."
            )
        groupings.append(grouping)
    return groupings


_SUFFIX_FIELDS = frozenset({"prop", "trait"})


def _template_fields(template: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(template) if field is not None}


def _stratum_name(naming: Naming, name: str, traits: tuple[Trait, ...]) -> str:
    """One stratum's output name.

    ``naming`` is a callable ``(name, traits) -> str``; a **suffix template**
    using only ``{prop}`` and ``{trait}``, formatted once per property and
    appended to ``name`` (``"X{prop}_{trait}"``); or a **whole-name template**
    using ``{name}`` and property names, each replaced by that property's trait
    (``"{name}_from_{state}_age_{age}"``).
    """
    if callable(naming):
        return naming(name, traits)
    fields = _template_fields(naming)
    if fields <= _SUFFIX_FIELDS:
        return name + "".join(naming.format(prop=t.property, trait=t.name) for t in traits)
    values = {t.property: t.name for t in traits}
    values["name"] = name
    missing = sorted(fields - set(values))
    if missing:
        raise KeyError(
            f"naming template {naming!r} names {missing}, which this grouping does not have. "
            f"Known fields: {sorted(values)}."
        )
    return naming.format(**values)


class OutputSet:
    """Declarative named outputs. Assign leaves and expressions; evaluate after a solve.

    .. code-block:: python

        outputs = OutputSet()
        outputs["population"] = Compartments()
        outputs["incidence"] = FlowMass("infection").midpoint()
        outputs["per_capita"] = outputs.ref("incidence") / outputs.ref("population")
        outputs["scaled"] = outputs.ref("incidence") * Param("scale")
        outputs["notified"] = defer(delayed)(outputs.ref("incidence"), Param("delay"))

        result = model.run(params, y0, save=outputs.plan(SavePlan(ts=times)))
        named = outputs.evaluate(result, params)

    ``plan`` saves each distinct leaf once. The save key is the first output
    name that uses that spec; a second spec in the same expression is
    ``name__2``. ``group_by`` on a save spec is that spec's save-time field,
    not a post-op; group afterwards with ``outputs.ref(name).sum_by(...)``.
    A name whose expression is only post-ops on that leaf still
    uses the name as the save key, and the solved ``Result`` holds the *raw*
    leaf there. :meth:`evaluate` is what returns the named values, including
    those post-ops. Do not read a post-processed name off the solve result.

    Two names that share a spec share one save. A key already in ``base`` is
    kept, including its times, when the quantity matches, and rejected when it
    does not. Derived names are not save keys.
    """

    def __init__(
        self,
        *,
        flow_values: FlowValues = "rate",
        naming: Naming = DEFAULT_NAMING,
    ) -> None:
        if flow_values not in ("rate", "midpoint"):
            raise ValueError(f"flow_values must be 'rate' or 'midpoint', got {flow_values!r}.")
        self._order: list[str] = []
        self._exprs: dict[str, RateOps[Post]] = {}
        self._lifted: dict[int, tuple[RateOps[Any], RateOps[Post]]] = {}
        self._hidden: set[str] = set()
        self.flow_values: FlowValues = flow_values
        self.naming: Naming = naming

    def __setitem__(self, name: str, value: Quantity | RateOps[Post]) -> None:
        self.set(name, value)

    def set(
        self, name: str, value: Quantity | RateOps[Post], *, keep: bool = True
    ) -> RateOps[Post]:
        """Assign ``name`` and return its expression; ``outputs[name] = value`` is ``keep=True``.

        ``value`` is a save spec (stored as a :class:`~summer4.results.expr.Saved` leaf)
        or a rate expression of any stage:

        - **run** (parameters and constants only): stored as it is; :meth:`evaluate`
          returns its value in ``Result.arrays``;
        - **step** (time, state or flows): the solve saves it, as a ``SavedExpr``;
        - **post** (reads outputs): each largest step-stage subtree is saved by the
          solve and the rest is computed after it.

        ``keep=False`` makes ``name`` an intermediate (summer2's
        ``save_results=False``): other outputs can read it with :meth:`ref`, and
        targets can score it, but :meth:`evaluate` does not return it and
        :meth:`kept` does not list it, so ``posterior_runs`` does not record it.
        Assigning a name again replaces its expression and its ``keep``.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"Output name must be a non-empty string, got {name!r}.")
        if isinstance(value, _SAVE_SPECS):
            expr: RateOps[Post] = Saved(value)
        elif isinstance(value, RateOps):
            expr = self._lift(value, {})
        else:
            raise TypeError(
                f"Output {name!r} must be a save spec, a rate expression, or an expression "
                f"built from outputs.ref(...). Got {type(value).__name__}."
            )
        if name not in self._exprs:
            self._order.append(name)
        self._exprs[name] = expr
        if keep:
            self._hidden.discard(name)
        else:
            self._hidden.add(name)
        return expr

    def _lift(self, node: RateOps[Any], stages: dict[int, Stage]) -> RateOps[Post]:
        """``node`` with each largest step-stage subtree replaced by ``Saved(SavedExpr(...))``.

        A node with nothing lifted beneath it is returned as the same object, and
        every rebuilt node is remembered by identity across calls, so a node shared
        by two outputs is still one object afterwards (and is evaluated once).
        """
        hit = self._lifted.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        stage = node_stage(node, stages)
        rebuilt: RateOps[Post]
        if stage == "run":
            rebuilt = node
        elif stage == "step":
            rebuilt = Saved(SavedExpr(node))
        elif isinstance(node, (Saved, OutputRef, PostValue)):
            rebuilt = node
        elif isinstance(node, BinOp):
            left, right = self._lift(node.left, stages), self._lift(node.right, stages)
            same = left is node.left and right is node.right
            rebuilt = node if same else BinOp(node.op, left, right)
        elif isinstance(node, UnaryOp):
            arg = self._lift(node.arg, stages)
            rebuilt = node if arg is node.arg else UnaryOp(node.op, arg)
        elif isinstance(node, Item):
            arg = self._lift(node.arg, stages)
            rebuilt = node if arg is node.arg else Item(arg, node.key)
        elif isinstance(node, PostOp):
            arg = self._lift(node.arg, stages)
            args = tuple(self._lift_value(v, stages) for v in node.args)
            kwargs = tuple((k, self._lift_value(v, stages)) for k, v in node.kwargs)
            same = (
                arg is node.arg
                and all(a is b for a, b in zip(args, node.args, strict=True))
                and all(a[1] is b[1] for a, b in zip(kwargs, node.kwargs, strict=True))
            )
            rebuilt = node if same else PostOp(node.method, arg, args, kwargs)
        elif isinstance(node, Defer):
            args = tuple(self._lift(a, stages) for a in node.args)
            kw = tuple((k, self._lift(v, stages)) for k, v in node.kwargs)
            same = all(a is b for a, b in zip(args, node.args, strict=True)) and all(
                a[1] is b[1] for a, b in zip(kw, node.kwargs, strict=True)
            )
            rebuilt = node if same else Defer(node.fn, *args, name=node.name, **dict(kw))
        else:
            # Any other node: fine as long as nothing beneath it needs saving.
            for child in rate_children(node):
                if self._lift(child, stages) is not child:
                    raise TypeError(
                        f"Cannot save the time-, state- or flow-dependent part of this output "
                        f"under a {type(node).__name__} node that also reads other outputs. "
                        "Assign that part to its own output and read it with outputs.ref(...)."
                    )
            rebuilt = node
        self._lifted[id(node)] = (node, rebuilt)
        return rebuilt

    def _lift_value(self, value: Any, stages: dict[int, Stage]) -> Any:
        return self._lift(value, stages) if isinstance(value, RateOps) else value

    def __getitem__(self, name: str) -> RateOps[Post]:
        try:
            return self._exprs[name]
        except KeyError:
            known = list(self._order)
            raise KeyError(f"OutputSet has no output {name!r}. Known: {known}.") from None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._exprs

    def __iter__(self) -> Iterator[str]:
        return iter(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def keys(self) -> tuple[str, ...]:
        """Every name, kept or not, in assignment order."""
        return tuple(self._order)

    def kept(self) -> tuple[str, ...]:
        """The names :meth:`evaluate` returns by default: those not assigned with ``keep=False``."""
        return tuple(name for name in self._order if name not in self._hidden)

    def ref(self, name: str) -> RateOps[Post]:
        """Refer to a named output, including one assigned later.

        The result is a post-stage rate expression: it takes the post-ops
        (``.sum_by()``, ``.rolling(7)``, ``.at(30.0)``, ...), arithmetic with
        numbers, arrays and parameter expressions, NumPy ufuncs and ``defer``.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"Output name must be a non-empty string, got {name!r}.")
        return OutputRef(name)

    def subset(self, names: Iterable[str]) -> OutputSet:
        """A copy in which only ``names`` are kept; every other name becomes an intermediate.

        The expressions and save leaves are shared, so the copy solves for
        exactly what this set does. Use it where a whole set is recorded or
        scored, such as ``posterior_runs(outputs=...)``.
        """
        wanted = list(dict.fromkeys(names))
        missing = [name for name in wanted if name not in self._exprs]
        if missing:
            raise KeyError(f"OutputSet has no outputs {missing}. Known: {list(self._order)}.")
        copy = OutputSet(flow_values=self.flow_values, naming=self.naming)
        keep = set(wanted)
        for name in self._order:
            copy.set(name, self._exprs[name], keep=name in keep)
        return copy

    # --- requests: summer2-style one-call outputs ---------------------------------------
    #
    # Each request is one ``set`` call; the docstring gives the expression it
    # assigns. Assign that expression yourself whenever a request does not fit.

    def compartments(
        self,
        name: str,
        where: Selector | None = None,
        *,
        by: By = (),
        naming: Naming | None = None,
        keep: bool = True,
    ) -> RateOps[Post]:
        """Total size of the compartments matching ``where``, per save time.

        Stands for (summer2 ``request_output_for_compartments``)::

            outputs.set(name, Compartments().select(where).sum_by(), keep=keep)

        Every compartment request reads the one shared ``Compartments()`` save.
        ``by`` adds one output per stratum, named by ``naming`` (default: the
        set's); see :meth:`fan_out`.
        """
        leaf = Saved(Compartments())
        base = leaf if where is None else leaf.select(where)
        expr = self.set(name, base.sum_by(), keep=keep)
        self._fan_out(name, base, by, side=None, post=None, naming=naming, keep=keep)
        return expr

    def flow(
        self,
        name: str,
        flow: str | tuple[str, ...],
        *,
        source: Selector | None = None,
        dest: Selector | None = None,
        values: FlowValues | None = None,
        by: By = (),
        side: Literal["source", "dest"] = "source",
        naming: Naming | None = None,
        keep: bool = True,
    ) -> RateOps[Post]:
        """Total of ``flow`` over the edges whose source matches ``source`` and dest ``dest``.

        Stands for (summer2 ``request_output_for_flow``)::

            sel = Source(source) & Dest(dest)          # whichever are given
            expr = FlowMass(flow).select(sel).sum_by()
            expr = expr.midpoint()                     # only when values="midpoint"
            outputs.set(name, expr, keep=keep)

        ``values`` defaults to the set's ``flow_values``: ``"rate"`` is the
        instantaneous rate at each save time (people per unit time);
        ``"midpoint"`` is summer2's flow-output convention. Every request on one
        flow reads one shared ``FlowMass(flow)`` save. ``by`` adds one output per
        stratum of the ``side`` compartment, named by ``naming`` (default: the
        set's); see :meth:`fan_out`. One request gives summer2-port names such as
        ``all_cause_mortality_from_<state>_age_<age>``::

            outputs.flow("all_cause_mortality", "all_cause_mortality", by=[(state, age)],
                         naming="{name}_from_{state}_age_{age}")
        """
        values = self.flow_values if values is None else values
        if values not in ("rate", "midpoint"):
            raise ValueError(f"values must be 'rate' or 'midpoint', got {values!r}.")
        leaf = Saved(FlowMass(flow))
        parts: list[Selector] = []
        if source is not None:
            parts.append(Source(source))
        if dest is not None:
            parts.append(Dest(dest))
        base: RateOps[Post] = leaf
        if parts:
            sel = parts[0] if len(parts) == 1 else parts[0] & parts[1]
            base = leaf.select(sel)
        post: Literal["midpoint"] | None = "midpoint" if values == "midpoint" else None
        total = base.sum_by()
        expr = self.set(name, total.midpoint() if post else total, keep=keep)
        self._fan_out(name, base, by, side=side, post=post, naming=naming, keep=keep)
        return expr

    def aggregate(self, name: str, sources: Sequence[str], *, keep: bool = True) -> RateOps[Post]:
        """Sum of the named outputs ``sources``.

        Stands for (summer2 ``request_aggregate_output``)::

            outputs.set(name, sum(outputs.ref(s) for s in sources), keep=keep)
        """
        if isinstance(sources, str):
            raise TypeError("aggregate() takes a sequence of output names, not one string.")
        names = list(sources)
        if not names:
            raise ValueError(
                f"aggregate({name!r}) needs at least one source. summer2 gave zeros for an "
                "empty list; write 0.0 * outputs.ref(<any output>) for that."
            )
        expr = self.ref(names[0])
        for other in names[1:]:
            expr = expr + self.ref(other)
        return self.set(name, expr, keep=keep)

    def cumulative_integral(
        self, name: str, source: str, *, start: Any = None, keep: bool = True
    ) -> RateOps[Post]:
        """Running integral of the rate ``source`` from ``start`` (a save time).

        Stands for (summer2 ``request_cumulative_output`` on a rate)::

            outputs.set(name, outputs.ref(source).cumulative_integral(start=start), keep=keep)

        Use it on a rate, such as a ``"rate"`` flow output. For amounts per
        interval (summer2-style ``"midpoint"`` flow values), use :meth:`cumsum`.
        """
        return self.set(name, self.ref(source).cumulative_integral(start=start), keep=keep)

    def cumsum(
        self, name: str, source: str, *, start: Any = None, keep: bool = True
    ) -> RateOps[Post]:
        """Running sum of the amounts ``source`` from ``start`` (a save time).

        Stands for (summer2 ``request_cumulative_output`` on amounts)::

            outputs.set(name, outputs.ref(source).cumsum(start=start), keep=keep)

        Use it on amounts per interval, such as summer2-style ``"midpoint"``
        flow values; on a rate, use :meth:`cumulative_integral`.
        """
        return self.set(name, self.ref(source).cumsum(start=start), keep=keep)

    def function(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        keep: bool = True,
        **kwargs: Any,
    ) -> RateOps[Post]:
        """``fn`` applied after the solve to outputs and parameters.

        Stands for (summer2 ``request_function_output``)::

            outputs.set(name, defer(fn)(*args, **kwargs), keep=keep)

        with every string argument replaced by ``outputs.ref(string)``. Other
        arguments are passed as ``defer`` takes them: ``Param``, numbers,
        arrays and output expressions. ``fn`` follows ``defer``'s return
        contract (an ``Output``, or an array shaped like the first one).
        """
        from summer4.flows.rates import defer

        def lift(arg: Any) -> Any:
            return self.ref(arg) if isinstance(arg, str) else arg

        deferred = defer(fn)(*(lift(a) for a in args), **{k: lift(v) for k, v in kwargs.items()})
        return self.set(name, deferred, keep=keep)

    def fan_out(
        self,
        name: str,
        expr: RateOps[Any],
        by: By,
        *,
        side: Literal["source", "dest"] | None = None,
        naming: Naming | None = None,
        keep: bool = True,
    ) -> tuple[str, ...]:
        """One output per stratum of ``expr``, named with ``naming`` (default: the set's).

        ``expr`` is an output with a compartment or edge axis, such as
        ``Compartments().select(where)`` or ``FlowMass("f")`` (``side`` picks
        the edge end for a flow). ``by`` is a property or a sequence of
        groupings, each a property or a tuple of properties:
        ``by=[age, reach, (age, reach)]`` adds ``{name}Xage_0``, …,
        ``{name}Xreach_r``, …, and ``{name}Xage_0Xreach_r``, …. Each grouping
        is one hidden ``sum_by`` output, and each stratum a row of it::

            outputs.set(f"{name}[age]", expr.sum_by(age), keep=False)
            outputs.set(f"{name}Xage_0", outputs.ref(f"{name}[age]").select(age["0"]).sum_by())

        ``naming`` is one of:

        - a **suffix template** using only ``{prop}`` and ``{trait}``, formatted
          once per property and appended to ``name`` (the default
          ``"X{prop}_{trait}"``);
        - a **whole-name template** using ``{name}`` and the grouping's property
          names, each replaced by that property's trait:
          ``"{name}_from_{state}_age_{age}"`` with ``by=[(state, age)]``;
        - a callable ``(name, traits) -> str``.

        ``naming=None`` uses the set's ``naming``, so one set can mix requests
        named in different styles without a loop. Two strata given the same
        name raise ``ValueError``. Returns the names added.
        """
        return self._fan_out(name, expr, by, side=side, post=None, naming=naming, keep=keep)

    def _fan_out(
        self,
        name: str,
        expr: RateOps[Any],
        by: By,
        *,
        side: Literal["source", "dest"] | None,
        post: Literal["midpoint"] | None,
        naming: Naming | None = None,
        keep: bool,
    ) -> tuple[str, ...]:
        naming = self.naming if naming is None else naming
        added: list[str] = []
        for grouping in _groupings(by):
            group_name = f"{name}[{','.join(p.name for p in grouping)}]"
            grouped = expr.sum_by(*grouping) if side is None else expr.sum_by(*grouping, side=side)
            if post == "midpoint":
                grouped = grouped.midpoint()
            self.set(group_name, grouped, keep=False)
            for combo in itertools.product(*(p.traits for p in grouping)):
                traits = tuple(p.trait(t) for p, t in zip(grouping, combo, strict=True))
                sel: Selector = traits[0]
                for trait in traits[1:]:
                    sel = sel & trait
                stratum = _stratum_name(naming, name, traits)
                if stratum in added:
                    raise ValueError(
                        f"naming gives two strata of {name!r} the name {stratum!r}; "
                        "name every grouping property in the template."
                    )
                self.set(stratum, self.ref(group_name).select(sel).sum_by(), keep=keep)
                added.append(stratum)
        return tuple(added)

    def _bindings(self) -> list[tuple[Quantity, str]]:
        bound: list[tuple[Quantity, str]] = []
        used: set[str] = set()
        for name in self._order:
            for qty in _leaves(self._exprs[name]):
                if any(_same(qty, existing) for existing, _key in bound):
                    continue
                key = name
                n = 2
                while key in used:
                    key = f"{name}__{n}"
                    n += 1
                used.add(key)
                bound.append((qty, key))
        return bound

    def _topo(self) -> list[str]:
        visiting: set[str] = set()
        visited: set[str] = set()
        order: list[str] = []
        stack: list[str] = []

        def visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                cycle = stack[stack.index(name) :] + [name]
                raise ValueError("OutputSet cycle: " + " -> ".join(cycle) + ".")
            if name not in self._exprs:
                known = list(self._order)
                raise KeyError(f"OutputSet has no output {name!r}. Known: {known}.")
            visiting.add(name)
            stack.append(name)
            for dep in _ref_list(self._exprs[name]):
                visit(dep)
            stack.pop()
            visiting.remove(name)
            visited.add(name)
            order.append(name)

        for name in self._order:
            visit(name)
        return order

    def plan(self, base: SavePlan | None = None) -> SavePlan:
        """Return ``base`` plus one request per distinct leaf.

        Derived names are omitted. An existing request is kept when its
        quantity equals the leaf, so :meth:`~summer4.results.targets.TargetSet.plan`
        times survive ``outputs.plan(targets.plan(base))`` and the reverse.
        """
        self._topo()
        base = SavePlan() if base is None else base
        requests = dict(base.requests)
        for qty, key in self._bindings():
            if key in requests and not _same(requests[key].what, qty):
                raise ValueError(
                    f"OutputSet save key {key!r} is already {requests[key].what!r}, "
                    f"not {qty!r}."
                )
            if key not in requests:
                requests[key] = SaveRequest(qty)
        return SavePlan(
            requests=requests,
            ts=base.ts,
            dense=base.dense,
            solver_stats=base.solver_stats,
        )

    def evaluate(
        self,
        result: Result,
        params: object | None = None,
        *,
        names: Iterable[str] | None = None,
    ) -> Result:
        """Compute the kept outputs (or ``names``) from ``result`` and ``params``.

        Only ``names`` and the outputs they read are computed; ``names``
        defaults to :meth:`kept`. Pass ``names=outputs.keys()`` to get the
        intermediates as well.

        ``result`` must contain the leaf keys from :meth:`plan`. ``params`` is
        the object :func:`~summer4.flows.compiled.eval_closed` reads for a
        ``Param`` or other parameter-only rate expression. The returned
        :class:`~summer4.results.result.Result` is keyed by output name, in
        assignment order, and is safe to build under ``jit``. A name whose
        expression evaluates to a plain array (built with
        :meth:`~summer4.flows.rates.RateOps.array` or
        :meth:`~summer4.flows.rates.RateOps.scalar`) is in
        ``Result.arrays``; ``named[name]`` finds either kind.
        """
        order = self._topo()
        bindings = self._bindings()
        wanted = self.kept() if names is None else tuple(dict.fromkeys(names))
        unknown = [name for name in wanted if name not in self._exprs]
        if unknown:
            raise KeyError(f"OutputSet has no outputs {unknown}. Known: {list(self._order)}.")
        needed: set[str] = set()
        pending = list(wanted)
        while pending:
            current = pending.pop()
            if current not in needed:
                needed.add(current)
                pending.extend(_ref_list(self._exprs[current]))
        order = [name for name in order if name in needed]

        def key_for(qty: Quantity) -> str:
            for existing, key in bindings:
                if _same(existing, qty):
                    return key
            raise KeyError(f"No save key for leaf {qty!r}.")

        computed: dict[str, Any] = {}
        returned_names = set(wanted)
        memo: dict[int, tuple[RateOps[Any], Any]] = {}
        stages: dict[int, Stage] = {}
        for name in order:
            value = eval_post(
                self._exprs[name],
                result=result,
                params=params,
                key_for=key_for,
                computed=computed,
                memo=memo,
                stages=stages,
            )
            if isinstance(value, (tuple, Mapping)):
                if name not in returned_names:
                    # A hidden bundle: kept for the ``OutputRef`` readers that name its fields.
                    computed[name] = value
                    continue
                raise TypeError(
                    f"Output {name!r} evaluated to a {type(value).__name__}, a bundle of values; "
                    "name one field, for example `field_refs(expr, Schema).x`."
                )
            if not isinstance(value, Output):
                value = _as_named_array(name, value)
            computed[name] = value
        returned = [name for name in self._order if name in set(wanted)]
        ordered = {name: computed[name] for name in returned if isinstance(computed[name], Output)}
        arrays = {
            name: computed[name] for name in returned if not isinstance(computed[name], Output)
        }
        return Result(
            times=result.times,
            outputs=ordered,
            arrays=arrays,
            solver=result.solver,
            _state_pmap=result._state_pmap,
            final_state=result.final_state,
            final_time=result.final_time,
        )
