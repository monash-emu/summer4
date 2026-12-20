"""Post-solve rate nodes (``results/expr.py``) give the values ``OutputSet.evaluate`` gives."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from summer4 import (
    Compartments,
    Defer,
    FlowMass,
    FlowModel,
    Output,
    OutputSet,
    Param,
    Property,
    PropertyData,
    PropertyMap,
    Result,
    SavePlan,
    Time,
    TransitionFlow,
    defer,
    maximum,
    tanh,
)
from summer4.flows.rates import Const, Item, Params, RateOps, _rate_bytes
from summer4.flows.stages import rate_stage
from summer4.results.expr import (
    OUTPUT_CALLS,
    POST_METHODS,
    OutputRef,
    PostOp,
    PostValue,
    Saved,
    as_post,
    eval_post,
)
from summer4.results.outputset import OutputExpr, _is_numeric, _Kind
from summer4.results.plan import Quantity

STATE = Property("state", ("S", "I"))
AGE = Property("age", ("child", "adult"))
PARAMS = {"scale": 3.0, "s": 0.5}
POP = Compartments()
FLOW = FlowMass("infection")


def _solve() -> Result:
    pmap = PropertyMap.from_property(STATE).stratify(AGE)
    model = FlowModel(pmap)
    model.add_flow(TransitionFlow("infection", STATE["S"], STATE["I"], 0.2))
    cm = model.compile()
    y0 = PropertyData.wrap(pmap, np.ones(pmap.size))
    y0 = y0.at[STATE["S"] & AGE["child"]].set(50.0)
    y0 = y0.at[STATE["I"] & AGE["child"]].set(5.0)
    base = OutputSet()
    base["pop"] = POP
    base["flow"] = FLOW
    return cm.run({}, y0, t0=0.0, steps=6, dt=1.0, save=base.plan(SavePlan()))


RESULT = _solve()


def _data(value: Any) -> Any:
    if isinstance(value, Output):
        value = value.values
    if isinstance(value, PropertyData):
        value = value.data
    return jnp.asarray(value)


def _old_set(expr: Any) -> OutputSet:
    outputs = OutputSet()
    outputs["pop"] = POP
    outputs["flow"] = FLOW
    outputs["tot"] = outputs.ref("pop").sum_by()
    outputs["x"] = expr(outputs)
    return outputs


def _key_for(outputs: OutputSet) -> Callable[[Quantity], str]:
    bindings = outputs._bindings()

    def key_for(qty: Quantity) -> str:
        for existing, key in bindings:
            if existing == qty:
                return key
        raise KeyError(qty)

    return key_for


def _old(build: Any, params: Any) -> Any:
    return _data(_old_set(build).evaluate(RESULT, params, names=["x"])["x"])


def _new(node: RateOps, params: Any, memo: dict[int, tuple[RateOps, Any]] | None = None) -> Any:
    outputs = _old_set(lambda o: o.ref("tot"))
    named = outputs.evaluate(RESULT, params, names=["pop", "flow", "tot"])
    computed = {name: named[name] for name in ("pop", "flow", "tot")}
    value = eval_post(
        node,
        result=RESULT,
        params=params,
        key_for=_key_for(outputs),
        computed=computed,
        memo={} if memo is None else memo,
    )
    return _data(value)


TOT = OutputRef("tot")
POP_N = OutputRef("pop")
FLOW_N = OutputRef("flow")
FLOW_TOT = PostOp("sum_by", FLOW_N)


def _kernel(series: Any, scale: Any, shift: Any = 0.0) -> Any:
    return _data(series) * scale + shift


def _sum_pair(a: Any, b: Any) -> Any:
    return _data(a) - _data(b)


def _array_fn(a: Any, k: Any) -> Any:
    return a * k


class Pair(NamedTuple):
    lo: Any
    hi: Any


def _pair(a: Any) -> Pair:
    return Pair(a * 2.0, a * 3.0)


# (kind, old builder, new node)
CASES: list[tuple[_Kind, str, Any, RateOps]] = [
    ("leaf", "leaf", lambda o: POP, Saved(POP)),
    ("leaf", "flow leaf", lambda o: FLOW, Saved(FLOW)),
    ("ref", "ref", lambda o: o.ref("tot"), TOT),
    ("const", "const float", lambda o: 2.5 * o.ref("tot"), as_post(2.5) * TOT),
    (
        "const",
        "const jax array",
        lambda o: o.ref("tot") + jnp.asarray(2.0),
        TOT + as_post(jnp.asarray(2.0)),
    ),
    (
        "const",
        "const numpy vector",
        lambda o: o.ref("tot") * np.arange(1.0, 8.0),
        TOT * as_post(np.arange(1.0, 8.0)),
    ),
    ("param", "param", lambda o: o.ref("tot") * Param("scale"), TOT * Param("scale")),
    (
        "param",
        "param expression",
        lambda o: o.ref("tot") * tanh(Param("s")) + Param("scale"),
        TOT * tanh(Param("s")) + Param("scale"),
    ),
    ("unary", "neg", lambda o: -o.ref("tot"), -TOT),
    ("unary", "abs", lambda o: abs(o.ref("tot") - 400.0), abs(TOT - 400.0)),
    (
        "binary",
        "binary",
        lambda o: o.ref("tot") / (o.ref("flow").sum_by() + 1.0),
        TOT / (FLOW_TOT + 1.0),
    ),
    (
        "binary",
        "rsub",
        lambda o: 1000.0 - o.ref("tot"),
        1000.0 - TOT,
    ),
    (
        "binary",
        "pow",
        lambda o: o.ref("tot") ** 2,
        TOT ** as_post(2),
    ),
    (
        "call",
        "select",
        lambda o: o.ref("pop").select(STATE["I"]),
        PostOp("select", POP_N, (STATE["I"],)),
    ),
    ("call", "sum_by", lambda o: o.ref("pop").sum_by(), PostOp("sum_by", POP_N)),
    ("call", "sum_by age", lambda o: o.ref("pop").sum_by(AGE), PostOp("sum_by", POP_N, (AGE,))),
    (
        "call",
        "sum_by side",
        lambda o: o.ref("flow").sum_by(AGE, side="dest"),
        PostOp("sum_by", FLOW_N, (AGE,), (("side", "dest"),)),
    ),
    (
        "call",
        "rolling",
        lambda o: o.ref("tot").rolling(3, how="sum", center=True, min_periods=1),
        PostOp(
            "rolling",
            TOT,
            (3,),
            (("how", "sum"), ("center", True), ("min_periods", 1)),
        ),
    ),
    (
        "call",
        "cumsum",
        lambda o: o.ref("tot").cumsum(start=1.0),
        PostOp("cumsum", TOT, (), (("start", 1.0), ("end", None))),
    ),
    (
        "call",
        "cumulative_integral",
        lambda o: o.ref("tot").cumulative_integral(start=1.0),
        PostOp(
            "cumulative_integral",
            TOT,
            (),
            (("start", 1.0), ("end", None), ("method", "trapezoid")),
        ),
    ),
    (
        "call",
        "midpoint",
        lambda o: o.ref("flow").sum_by().midpoint(),
        PostOp("midpoint", FLOW_TOT),
    ),
    (
        "call",
        "integrate_intervals",
        lambda o: o.ref("tot").integrate_intervals("simpson"),
        PostOp("integrate_intervals", TOT, ("simpson",)),
    ),
    (
        "call",
        "integrate",
        lambda o: o.ref("tot").integrate(),
        PostOp("integrate", TOT, ("trapezoid",)),
    ),
    ("call", "at", lambda o: o.ref("tot").at(2.0), PostOp("at", TOT, (2.0,))),
    (
        "call",
        "at_times",
        lambda o: o.ref("tot").at_times(np.array([0.0, 2.0, 5.0])),
        PostOp("at_times", TOT, (np.array([0.0, 2.0, 5.0]),)),
    ),
    (
        "defer",
        "defer positional and keyword",
        lambda o: defer(_kernel)(o.ref("tot"), Param("scale"), shift=2.0),
        Defer(_kernel, TOT, Param("scale"), shift=2.0),
    ),
    (
        "defer",
        "defer two outputs",
        lambda o: defer(_sum_pair)(o.ref("tot"), o.ref("pop").sum_by()),
        Defer(_sum_pair, TOT, PostOp("sum_by", POP_N)),
    ),
    ("array", "array", lambda o: o.ref("tot").array(), PostOp("array", TOT)),
    (
        "scalar",
        "scalar",
        lambda o: o.ref("tot").at(2.0).scalar(),
        PostOp("scalar", PostOp("at", TOT, (2.0,))),
    ),
    (
        "with_values",
        "with_values",
        lambda o: o.ref("tot").with_values(o.ref("tot").array() * 2.0),
        PostOp("with_values", TOT, (PostOp("array", TOT) * 2.0,)),
    ),
    (
        "defer",
        "defer on arrays only",
        lambda o: defer(_array_fn)(o.ref("tot").array(), Param("scale")),
        Defer(_array_fn, PostOp("array", TOT), Param("scale")),
    ),
]


def test_parity_table_covers_every_kind_and_call() -> None:
    kinds = {case[0] for case in CASES}
    assert kinds == set(_Kind.__value__.__args__)
    called = {case[1] for case in CASES}
    for method in OUTPUT_CALLS:
        assert any(
            isinstance(case[3], PostOp) and case[3].method == method for case in CASES
        ), method
    assert called  # names are unique
    assert len(called) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[c[1] for c in CASES])
def test_eval_post_matches_output_set(case: tuple[_Kind, str, Any, RateOps]) -> None:
    _kind, _label, build, node = case
    want = _old(build, PARAMS)
    got = _new(node, PARAMS)
    assert jnp.shape(got) == jnp.shape(want)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6)


@pytest.mark.parametrize("case", CASES, ids=[c[1] for c in CASES])
def test_eval_post_matches_output_set_under_jit(case: tuple[_Kind, str, Any, RateOps]) -> None:
    _kind, _label, build, node = case
    want = jax.jit(lambda p: _old(build, p))(PARAMS)
    got = jax.jit(lambda p: _new(node, p))(PARAMS)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got), np.asarray(_old(build, PARAMS)), rtol=1e-5)


def test_parity_values_are_not_trivial() -> None:
    tot = np.asarray(_new(TOT, PARAMS))
    np.testing.assert_allclose(_new(TOT * Param("scale"), PARAMS), 3.0 * tot)
    np.testing.assert_allclose(_new(PostOp("at", TOT, (2.0,)), PARAMS), tot[2])
    assert tot.shape == (7,)


def test_shared_node_is_evaluated_once() -> None:
    calls: list[int] = []

    def counted(series: Any) -> Any:
        calls.append(1)
        return _data(series) * 2.0

    shared = Defer(counted, TOT)
    both = shared + shared
    memo: dict[int, tuple[RateOps, Any]] = {}
    got = _new(both, PARAMS, memo)
    np.testing.assert_allclose(np.asarray(got), 4.0 * np.asarray(_new(TOT, PARAMS)))
    assert len(calls) == 1
    assert memo[id(shared)][0] is shared

    calls.clear()
    _new(both, PARAMS)  # a fresh memo per call: evaluated again
    assert len(calls) == 1


def test_run_stage_subtree_needs_params_only_when_it_reads_them() -> None:
    clipped = maximum(TOT, 2.5)
    old = _old_set(lambda o: maximum(o.ref("tot"), 2.5)).evaluate(RESULT, None, names=["x"])["x"]
    np.testing.assert_allclose(np.asarray(_new(clipped, None)), np.asarray(_data(old)))
    with pytest.raises(ValueError, match="params=None"):
        _new(TOT * Param("scale"), None)
    with pytest.raises(ValueError, match="params=None"):
        _new(Defer(_array_fn, PostOp("array", TOT), Params()), None)


def test_step_stage_subtree_is_an_internal_error() -> None:
    with pytest.raises(TypeError, match="Time"):
        _new(TOT * Time(), PARAMS)
    with pytest.raises(TypeError, match="Time"):
        _new(Time(), PARAMS)


def test_unknown_or_unevaluated_names_are_reported() -> None:
    with pytest.raises(KeyError, match="not evaluated yet"):
        _new(OutputRef("nope"), PARAMS)
    with pytest.raises(KeyError, match="Solved result has no leaf 'missing'"):
        eval_post(
            Saved(POP),
            result=RESULT,
            params=None,
            key_for=lambda _qty: "missing",
            computed={},
            memo={},
        )


def test_post_op_rejects_a_non_output_receiver_and_unknown_methods() -> None:
    with pytest.raises(AttributeError, match="nope"):
        PostOp("nope", TOT)
    with pytest.raises(TypeError, match=r"at\(\) applies to an Output"):
        _new(PostOp("at", PostOp("array", TOT), (2.0,)), PARAMS)
    with pytest.raises(TypeError, match=r"scalar\(\) applies to an Output"):
        _new(PostOp("scalar", PostOp("array", TOT)), PARAMS)
    assert OUTPUT_CALLS | {"array", "scalar", "with_values"} == POST_METHODS
    assert len(OUTPUT_CALLS) == 10


def test_item_reads_a_key_or_a_field() -> None:
    arr = PostOp("array", TOT)
    tot = np.asarray(_new(TOT, PARAMS))
    mapping = Defer(lambda a: {"k": a * 2.0}, arr)
    np.testing.assert_allclose(_new(Item(mapping, "k"), PARAMS), 2.0 * tot)
    pair = Defer(_pair, arr)
    np.testing.assert_allclose(_new(Item(pair, "hi"), PARAMS), 3.0 * tot)
    np.testing.assert_allclose(_new(Item(pair, 0), PARAMS), 2.0 * tot)


def test_nodes_are_post_stage_with_children() -> None:
    node = PostOp("with_values", TOT, (PostOp("array", TOT) * Param("scale"),), (("k", POP_N),))
    assert rate_stage(node) == "post"
    assert rate_stage(Saved(POP)) == "post"
    assert rate_stage(PostValue(3)) == "post"
    assert rate_stage(TOT + Param("scale")) == "post"
    kids = node.__rate_children__()
    assert kids[0] is TOT
    assert isinstance(kids[1], RateOps) and kids[2] is POP_N


def test_as_post_dispatch() -> None:
    assert as_post(POP) == Saved(POP)
    assert as_post(TOT) is TOT
    assert isinstance(as_post(3), PostValue) and as_post(3).value == 3
    assert isinstance(as_post(True), PostValue) and as_post(True).value is True
    assert isinstance(as_post(np.int64(4)), PostValue)
    assert as_post(2.5) == Const(2.5)
    assert isinstance(as_post(jnp.ones(3)), PostValue)
    with pytest.raises(TypeError, match="str"):
        as_post("x")
    assert _is_numeric(jnp.ones(2))


def test_post_value_passes_ints_and_traced_arrays_through() -> None:
    seen: list[Any] = []

    def record(series: Any, n: Any) -> Any:
        seen.append(n)
        return _data(series) * n

    got = _new(Defer(record, TOT, PostValue(3)), PARAMS)
    np.testing.assert_allclose(np.asarray(got), 3.0 * np.asarray(_new(TOT, PARAMS)))
    assert seen[0] == 3 and isinstance(seen[0], int)

    def under_jit(x: Any) -> Any:
        node = PostValue(x)
        with pytest.raises(TypeError, match="traced array has no digest"):
            node.__rate_bytes__()
        with pytest.raises(TypeError, match="traced array has no digest"):
            _rate_bytes(TOT + node)
        return _new(TOT * node, PARAMS)

    got = jax.jit(under_jit)(jnp.asarray(2.0))
    np.testing.assert_allclose(np.asarray(got), 2.0 * np.asarray(_new(TOT, PARAMS)))


def test_bytes_distinguish_what_changes_the_numbers() -> None:
    base = PostOp("rolling", TOT, (3,), (("how", "mean"),))
    same = PostOp("rolling", TOT, (3,), (("how", "mean"),))
    assert _rate_bytes(base) == _rate_bytes(same)
    assert _rate_bytes(base) != _rate_bytes(PostOp("rolling", TOT, (4,), (("how", "mean"),)))
    assert _rate_bytes(base) != _rate_bytes(PostOp("rolling", TOT, (3,), (("how", "sum"),)))
    assert _rate_bytes(base) != _rate_bytes(PostOp("rolling", POP_N, (3,), (("how", "mean"),)))
    assert _rate_bytes(PostOp("select", POP_N, (STATE["I"],))) != _rate_bytes(
        PostOp("select", POP_N, (STATE["S"],))
    )
    assert _rate_bytes(PostOp("sum_by", POP_N, (AGE,))) != _rate_bytes(
        PostOp("sum_by", POP_N, (STATE,))
    )
    a = PostOp("at_times", TOT, (np.array([0.0, 1.0]),))
    b = PostOp("at_times", TOT, (np.array([0.0, 2.0]),))
    assert _rate_bytes(a) != _rate_bytes(b)
    assert _rate_bytes(OutputRef("a")) != _rate_bytes(OutputRef("b"))
    assert _rate_bytes(Saved(POP)) != _rate_bytes(Saved(FLOW))
    assert _rate_bytes(Saved(POP)) == _rate_bytes(Saved(Compartments()))
    assert _rate_bytes(PostValue(jnp.arange(3.0))) != _rate_bytes(PostValue(jnp.arange(4.0)))
    with pytest.raises(TypeError, match="dict"):
        _rate_bytes(PostOp("at", TOT, ({"when": 1},)))


def test_importing_expr_first_works_in_a_fresh_interpreter() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import summer4.results.expr as e; print(min(e.OUTPUT_CALLS))"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "at"


def test_outputset_still_uses_the_moved_helpers() -> None:
    from summer4.results import expr, outputset

    assert outputset._CALLS is expr.OUTPUT_CALLS
    assert outputset._is_numeric is expr._is_numeric
    assert outputset._apply_deferred is expr.apply_deferred
    assert isinstance(OutputExpr.ref("a"), OutputExpr)
