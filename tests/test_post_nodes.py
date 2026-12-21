"""Post-solve rate nodes (``results/expr.py``) give the values ``OutputSet.evaluate`` gives."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from typing import Any, ClassVar, NamedTuple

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
from summer4.flows.rates import (
    BinOp,
    Const,
    Item,
    Params,
    RateOps,
    _rate_bytes,
    clip,
)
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
    node_stage,
)
from summer4.results.outputset import _is_numeric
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


def _base_set() -> OutputSet:
    outputs = OutputSet()
    outputs["pop"] = POP
    outputs["flow"] = FLOW
    outputs["tot"] = outputs.ref("pop").sum_by()
    return outputs


def _key_for(outputs: OutputSet) -> Callable[[Quantity], str]:
    bindings = outputs._bindings()

    def key_for(qty: Quantity) -> str:
        for existing, key in bindings:
            if existing == qty:
                return key
        raise KeyError(qty)

    return key_for


def _eval(node: RateOps, params: Any, memo: dict[int, tuple[RateOps, Any]] | None = None) -> Any:
    """``eval_post`` on ``node`` against the solved ``RESULT``; the raw value."""
    outputs = _base_set()
    named = outputs.evaluate(RESULT, params, names=["pop", "flow", "tot"])
    computed = {name: named[name] for name in ("pop", "flow", "tot")}
    return eval_post(
        node,
        result=RESULT,
        params=params,
        key_for=_key_for(outputs),
        computed=computed,
        memo={} if memo is None else memo,
    )


def _new(node: RateOps, params: Any, memo: dict[int, tuple[RateOps, Any]] | None = None) -> Any:
    return _data(_eval(node, params, memo))


TOT = OutputRef("tot")
POP_N = OutputRef("pop")
FLOW_N = OutputRef("flow")
FLOW_TOT = FLOW_N.sum_by()

# The solved values, computed with Output methods directly (no expression machinery).
POP_OUT = RESULT["pop"]
FLOW_OUT = RESULT["flow"]
TOT_OUT = POP_OUT.sum_by()
FLOW_TOT_OUT = FLOW_OUT.sum_by()
TANH_S = float(jnp.tanh(0.5))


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


# (label, post-stage node, the value it must evaluate to, built from Output methods)
CASES: list[tuple[str, RateOps, Any]] = [
    ("leaf", Saved(POP), POP_OUT),
    ("flow leaf", Saved(FLOW), FLOW_OUT),
    ("ref", TOT, TOT_OUT),
    ("const float", 2.5 * TOT, 2.5 * TOT_OUT),
    ("const jax array", TOT + jnp.asarray(2.0), TOT_OUT + jnp.asarray(2.0)),
    (
        "const numpy vector",
        TOT * np.arange(1.0, 8.0),
        TOT_OUT * np.arange(1.0, 8.0),
    ),
    ("param", TOT * Param("scale"), TOT_OUT * 3.0),
    (
        "param expression",
        TOT * tanh(Param("s")) + Param("scale"),
        TOT_OUT * TANH_S + 3.0,
    ),
    ("neg", -TOT, -TOT_OUT),
    ("abs", abs(TOT - 400.0), abs(TOT_OUT - 400.0)),
    ("binary", TOT / (FLOW_TOT + 1.0), TOT_OUT / (FLOW_TOT_OUT + 1.0)),
    ("rsub", 1000.0 - TOT, 1000.0 - TOT_OUT),
    ("pow", TOT**2, TOT_OUT**2),
    ("select", POP_N.select(STATE["I"]), POP_OUT.select(STATE["I"])),
    ("sum_by", POP_N.sum_by(), POP_OUT.sum_by()),
    ("sum_by age", POP_N.sum_by(AGE), POP_OUT.sum_by(AGE)),
    ("sum_by side", FLOW_N.sum_by(AGE, side="dest"), FLOW_OUT.sum_by(AGE, side="dest")),
    (
        "rolling",
        TOT.rolling(3, how="sum", center=True, min_periods=1),
        TOT_OUT.rolling(3, how="sum", center=True, min_periods=1),
    ),
    ("cumsum", TOT.cumsum(start=1.0), TOT_OUT.cumsum(start=1.0)),
    (
        "cumulative_integral",
        TOT.cumulative_integral(start=1.0),
        TOT_OUT.cumulative_integral(start=1.0),
    ),
    ("midpoint", FLOW_TOT.midpoint(), FLOW_TOT_OUT.midpoint()),
    (
        "integrate_intervals",
        TOT.integrate_intervals("simpson"),
        TOT_OUT.integrate_intervals("simpson"),
    ),
    ("integrate", TOT.integrate(), TOT_OUT.integrate()),
    ("at", TOT.at(2.0), TOT_OUT.at(2.0)),
    (
        "at_times",
        TOT.at_times(np.array([0.0, 2.0, 5.0])),
        TOT_OUT.at_times(np.array([0.0, 2.0, 5.0])),
    ),
    (
        "defer positional and keyword",
        defer(_kernel)(TOT, Param("scale"), shift=2.0),
        TOT_OUT.with_values(_kernel(TOT_OUT, 3.0, shift=2.0)),
    ),
    (
        "defer two outputs",
        defer(_sum_pair)(TOT, POP_N.sum_by()),
        TOT_OUT.with_values(_sum_pair(TOT_OUT, POP_OUT.sum_by())),
    ),
    ("array", TOT.array(), TOT_OUT.array()),
    ("scalar", TOT.at(2.0).scalar(), TOT_OUT.at(2.0).scalar()),
    (
        "with_values",
        TOT.with_values(TOT.array() * 2.0),
        TOT_OUT.with_values(TOT_OUT.array() * 2.0),
    ),
    (
        "defer on arrays only",
        defer(_array_fn)(TOT.array(), Param("scale")),
        _array_fn(TOT_OUT.array(), 3.0),
    ),
]


def _assert_same(got: Any, want: Any) -> None:
    """Same kind (``Output`` or array); for an ``Output`` the same times, dims and dtype."""
    assert isinstance(got, Output) == isinstance(want, Output)
    if isinstance(want, Output):
        assert got.dims == want.dims
        np.testing.assert_array_equal(np.asarray(got.times.values), np.asarray(want.times.values))
    assert _data(got).dtype == _data(want).dtype
    assert jnp.shape(_data(got)) == jnp.shape(_data(want))
    np.testing.assert_allclose(np.asarray(_data(got)), np.asarray(_data(want)), rtol=1e-6)


def test_parity_table_covers_every_call() -> None:
    labels = [case[0] for case in CASES]
    assert len(set(labels)) == len(labels)  # names are unique
    for method in OUTPUT_CALLS:
        assert any(
            isinstance(case[1], PostOp) and case[1].method == method for case in CASES
        ), method
    for method in ("array", "scalar", "with_values"):
        assert any(isinstance(case[1], PostOp) and case[1].method == method for case in CASES)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_eval_post_gives_the_output_method_values(case: tuple[str, RateOps, Any]) -> None:
    _label, node, want = case
    _assert_same(_eval(node, PARAMS), want)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_eval_post_gives_the_same_values_under_jit(case: tuple[str, RateOps, Any]) -> None:
    _label, node, want = case
    got = jax.jit(lambda p: _new(node, p))(PARAMS)
    np.testing.assert_allclose(np.asarray(got), np.asarray(_data(want)), rtol=1e-5)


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
    want = Output._combine(TOT_OUT, 2.5, "maximum")
    np.testing.assert_allclose(np.asarray(_new(clipped, None)), np.asarray(_data(want)))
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
    assert OUTPUT_CALLS | {"array", "scalar", "with_values"} < POST_METHODS
    assert {"array", "scalar", "with_values", "between", "reduce_by", "resample"} == (
        POST_METHODS - OUTPUT_CALLS
    )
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
    # Plain values pass through as PostValue with their type and dtype as written.
    for plain in (2.5, np.float32(2.5), np.arange(3), np.array([True, False]), jnp.ones(3)):
        node = as_post(plain)
        assert isinstance(node, PostValue) and node.value is plain
    assert as_post(Const(2.5)) == Const(2.5)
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


def test_outputset_uses_the_expr_helpers() -> None:
    from summer4.results import expr, outputset

    assert outputset._is_numeric is expr._is_numeric
    assert OutputSet().ref("a") == OutputRef("a")


def test_post_op_equality_is_identity_so_array_arguments_are_safe() -> None:
    first = PostOp("at_times", TOT, (np.array([0.0, 1.0]),))
    second = PostOp("at_times", TOT, (np.array([0.0, 1.0]),))
    assert first == first and first != second
    assert len({first, second}) == 2


class _CountingRun(RateOps):
    """Test node whose stage hook counts its calls, by instance id."""

    calls: ClassVar[dict[int, int]] = {}

    def __rate_stage__(self) -> str:
        self.calls[id(self)] = self.calls.get(id(self), 0) + 1
        return "run"

    def __rate_bytes__(self) -> bytes:
        return b"counting-run"


def test_node_stage_calls_a_stage_hook_once_per_shared_node() -> None:
    leaf = _CountingRun()
    node: Any = leaf
    for _ in range(12):
        node = node + node  # a 2**12-path DAG over one node
    _CountingRun.calls.clear()  # building classified operands too
    assert node_stage(node, {}) == "run"
    assert _CountingRun.calls == {id(leaf): 1}


def test_eval_post_classifies_each_node_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import summer4.flows.stages as stages_mod

    counts: dict[int, int] = {}
    real = stages_mod.rate_stage

    def counting(expr: RateOps) -> Any:
        counts[id(expr)] = counts.get(id(expr), 0) + 1
        return real(expr)

    monkeypatch.setattr(stages_mod, "rate_stage", counting)
    shared = Param("s")  # a run-stage subtree reached by every layer of the DAG
    node: Any = TOT
    for _ in range(10):
        node = node + shared * node
    outputs = _base_set()
    named = outputs.evaluate(RESULT, PARAMS, names=["pop", "flow", "tot"])
    counts.clear()
    eval_post(
        node,
        result=RESULT,
        params=PARAMS,
        key_for=_key_for(outputs),
        computed={n: named[n] for n in ("pop", "flow", "tot")},
        memo={},
    )
    assert counts  # the shared Param subtree was classified through rate_stage
    assert max(counts.values()) == 1


def test_eval_post_fills_the_stage_cache() -> None:
    node = TOT
    for _ in range(40):
        node = node + 1.0
    stages: dict[int, Any] = {}
    outputs = _base_set()
    named = outputs.evaluate(RESULT, PARAMS, names=["pop", "flow", "tot"])
    eval_post(
        node,
        result=RESULT,
        params=PARAMS,
        key_for=_key_for(outputs),
        computed={n: named[n] for n in ("pop", "flow", "tot")},
        memo={},
        stages=stages,
    )
    assert stages[id(node)] == "post"
    assert len(stages) >= 41


def test_operators_coerce_with_as_post_whenever_an_operand_is_post() -> None:
    prod = TOT * 2
    assert isinstance(prod.right, PostValue) and type(prod.right.value) is int
    two = 2 * TOT
    assert isinstance(two.left, PostValue) and type(two.left.value) is int
    single = TOT * np.float32(1.5)
    assert isinstance(single.right, PostValue) and type(single.right.value) is np.float32
    with_array = TOT * jnp.ones(3)
    assert isinstance(with_array.right, PostValue)
    assert isinstance(Saved(POP) + 1, BinOp)
    assert isinstance(np.maximum(TOT, jnp.ones(3)).right, PostValue)
    assert isinstance(maximum(TOT, np.ones(3)).right, PostValue)
    assert isinstance(clip(TOT, 1.0, 3.0), BinOp)


def test_a_deferred_function_receives_plain_values_as_written() -> None:
    seen: dict[str, Any] = {}

    def record(series: Any, a: Any, b: Any, c: Any, d: Any) -> Any:
        seen.update(a=a, b=b, c=c, d=d)
        return _data(series)

    node = defer(record)(TOT, 3, True, np.arange(3), np.float32(1.5))
    _eval(node, PARAMS)
    assert type(seen["a"]) is int and seen["a"] == 3
    assert type(seen["b"]) is bool and seen["b"] is True
    assert np.asarray(seen["c"]).dtype == np.arange(3).dtype
    assert type(seen["d"]) is np.float32
