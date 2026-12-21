"""OutputSet: a named DAG over save leaves, and Result.to_frame."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from summer4 import (
    Compartments,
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
    SaveRequest,
    Target,
    TargetSet,
    Time,
    TimeAxis,
    TransitionFlow,
    defer,
    maximum,
    tanh,
)
from summer4.flows.rates import BinOp, Const, FieldRef, Interp, Params, as_rate, field_refs
from summer4.results.expr import OutputRef, PostOp, Saved
from summer4.results.plan import SavedExpr


def _axis(times: np.ndarray) -> TimeAxis:
    return TimeAxis(values=times, epoch=None, kind="explicit")


def _scalar_result(name: str, values: np.ndarray) -> Result:
    times = np.arange(values.shape[0], dtype=np.float64)
    axis = _axis(times)
    output = Output(times=axis, values=values, dims=("time",))
    return Result(times=axis, outputs={name: output})


def test_plan_saves_leaves_only_and_dedups_specs() -> None:
    state = Property("state", ("S", "I"))
    outputs = OutputSet()
    outputs["by_age"] = Compartments(where=state["I"])
    outputs["infected"] = Compartments(where=state["I"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["prevalence"] = outputs.ref("infected") / outputs.ref("population")
    plan = outputs.plan()
    assert set(plan.requests) == {"by_age", "population"}
    assert plan.requests["by_age"].what == Compartments(where=state["I"])
    assert "prevalence" not in plan.requests
    assert "infected" not in plan.requests


def test_several_leaves_in_one_expression_get_suffixed_keys() -> None:
    state = Property("state", ("S", "I"))
    outputs = OutputSet()
    outputs["ratio"] = Compartments(where=state["I"]).sum_by() / Compartments().sum_by()
    assert set(outputs.plan().requests) == {"ratio", "ratio__2"}


def test_plan_keeps_existing_times_and_rejects_a_different_quantity() -> None:
    state = Property("state", ("S", "I"))
    outputs = OutputSet()
    outputs["I"] = Compartments(where=state["I"])
    base = SavePlan(
        requests={"I": SaveRequest(Compartments(where=state["I"]), ts=np.array([0.0, 2.0]))}
    )
    merged = outputs.plan(base)
    np.testing.assert_array_equal(merged.requests["I"].ts, np.array([0.0, 2.0]))

    clash = SavePlan(requests={"I": SaveRequest(FlowMass("death"))})
    with pytest.raises(ValueError, match="already"):
        outputs.plan(clash)


def test_plan_merges_with_target_times() -> None:
    state = Property("state", ("S", "I"))
    outputs = OutputSet()
    outputs["I"] = Compartments(where=state["I"])
    targets = TargetSet(targets=(Target(key="I", times=np.array([0.0, 4.0]), values=np.zeros(2)),))
    plan = targets.plan(outputs.plan(SavePlan()))
    np.testing.assert_array_equal(plan.requests["I"].ts, np.array([0.0, 4.0]))
    again = outputs.plan(plan)
    np.testing.assert_array_equal(again.requests["I"].ts, np.array([0.0, 4.0]))


def test_cycle_and_missing_ref_are_named() -> None:
    outputs = OutputSet()
    outputs["a"] = outputs.ref("b")
    outputs["b"] = outputs.ref("a") + 1.0
    with pytest.raises(ValueError, match="a -> b -> a"):
        outputs.plan()

    missing = OutputSet()
    missing["a"] = missing.ref("nope")
    with pytest.raises(KeyError, match="nope"):
        missing.evaluate(_scalar_result("a", np.ones(2)), None)


def test_forward_ref_and_parameter_scale_under_jit_and_grad() -> None:
    outputs = OutputSet()
    outputs["scaled"] = 2.0 * outputs.ref("pop") * Param("scale")
    outputs["warped"] = outputs.ref("pop") * tanh(Param("s"))
    outputs["pop"] = Compartments()
    values = np.array([4.0, 4.0, 4.0])
    result = _scalar_result("pop", values)

    named = outputs.evaluate(result, {"scale": 2.0, "s": 0.0})
    np.testing.assert_allclose(np.asarray(named["scaled"].values), 16.0)
    np.testing.assert_allclose(np.asarray(named["warped"].values), 0.0, atol=1e-6)
    assert list(named.keys()) == ["scaled", "warped", "pop"]

    def loss(scale: Any) -> Any:
        out = outputs.evaluate(result, {"scale": scale, "s": 0.0})
        return jnp.sum(jnp.asarray(out["scaled"].values))

    # 2 * pop * scale, pop is 4 three times: value 48 at scale 2, grad 24.
    assert float(jax.jit(loss)(jnp.array(2.0))) == pytest.approx(48.0)
    assert float(jax.grad(loss)(jnp.array(2.0))) == pytest.approx(24.0)


def test_assignment_rejects_a_bare_number() -> None:
    outputs = OutputSet()
    with pytest.raises(TypeError, match="save spec"):
        outputs["x"] = 1.0  # type: ignore[assignment]


def test_chain_on_a_spec_is_an_expression() -> None:
    expr = Compartments().sum_by()
    assert isinstance(expr, PostOp)
    assert expr.method == "sum_by"
    assert expr.arg == Saved(Compartments())


def _aged_model() -> tuple[Property, Property, Any, PropertyData]:
    state = Property("state", ("S", "I"))
    age = Property("age", ("child", "adult"))
    pmap = PropertyMap.from_property(state).stratify(age)
    model = FlowModel(pmap)
    model.add_flow(TransitionFlow("infection", state["S"], state["I"], 0.2))
    cm = model.compile()
    y0 = PropertyData.wrap(pmap, np.ones(pmap.size))
    y0 = y0.at[state["S"] & age["child"]].set(50.0)
    y0 = y0.at[state["I"] & age["child"]].set(5.0)
    return state, age, cm, y0


def test_evaluate_matches_manual_output_algebra() -> None:
    state, _age, cm, y0 = _aged_model()
    outputs = OutputSet()
    outputs["by_age"] = Compartments(where=state["I"])
    outputs["infected"] = Compartments(where=state["I"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["incidence"] = FlowMass("infection").sum_by().midpoint()
    outputs["prevalence"] = outputs.ref("infected") / outputs.ref("population")
    outputs["cum"] = outputs.ref("incidence").cumsum(start=2.0)
    outputs["scaled"] = outputs.ref("incidence") * Param("scale")

    plan = outputs.plan(SavePlan())
    assert set(plan.requests) == {"by_age", "population", "incidence"}
    res = cm.run({}, y0, t0=0.0, steps=5, dt=1.0, save=plan)
    # The solve stores the raw leaf under the first name that used the spec.
    assert np.asarray(res["population"].values.data).ndim == 2
    assert np.asarray(res["incidence"].values.data).ndim == 2

    named = outputs.evaluate(res, {"scale": 3.0})
    infected = res["by_age"].sum_by()
    population = res["population"].sum_by()
    raw_total = res["incidence"].sum_by()
    np.testing.assert_allclose(np.asarray(named["infected"].values), np.asarray(infected.values))
    np.testing.assert_allclose(
        np.asarray(named["population"].values), np.asarray(population.values)
    )
    assert np.asarray(named["population"].values).ndim == 1
    raw = np.asarray(raw_total.values)
    mid = np.asarray(named["incidence"].values)
    assert mid[0] == pytest.approx(float(raw[0]))
    np.testing.assert_allclose(mid[1:], 0.5 * (raw[1:] + raw[:-1]))
    np.testing.assert_allclose(
        np.asarray(named["prevalence"].values),
        np.asarray(infected.values) / np.asarray(population.values),
    )
    cum = np.asarray(named["cum"].values)
    assert cum[1] == 0.0
    assert cum[2] == pytest.approx(mid[2])
    np.testing.assert_allclose(np.asarray(named["scaled"].values), 3.0 * mid)

    wide = named.to_frame(shape="wide", backend="pandas")
    assert list(wide.columns)[:4] == [
        "by_age[state=I_age=child]",
        "by_age[state=I_age=adult]",
        "infected",
        "population",
    ]
    np.testing.assert_allclose(
        wide["prevalence"].to_numpy(), np.asarray(named["prevalence"].values)
    )

    long = named.to_frame(names=["by_age"], shape="long", backend="polars")
    assert long.height == len(np.asarray(named["by_age"].times.values)) * 2
    assert "age" in long.columns
    assert set(long["age"].unique().to_list()) == {"child", "adult"}


def test_wide_frame_rejects_mixed_times() -> None:
    outputs = OutputSet()
    outputs["pop"] = Compartments()
    outputs["early"] = outputs.ref("pop").at_times(np.array([0.0, 1.0]))
    result = _scalar_result("pop", np.arange(4, dtype=np.float64))
    named = outputs.evaluate(result, None)
    with pytest.raises(ValueError, match="same times"):
        named.to_frame(shape="wide")
    long = named.to_frame(shape="long", backend="pandas")
    assert set(long["output"]) == {"pop", "early"}
    assert len(long) == 4 + 2


# --- one node set (step 38) ------------------------------------------------------------


def test_param_path_escape_for_a_post_op_name() -> None:
    assert Param("x")["at"] == FieldRef(("x", "at"))
    assert Param("x").y.z == FieldRef(("x", "y", "z"))
    assert callable(Param("x").at)  # the post-op method, not a path
    with pytest.raises(TypeError, match="str field name"):
        Param("x")[0]


def test_a_rate_expression_cannot_be_iterated() -> None:
    with pytest.raises(TypeError, match="cannot be iterated"):
        list(Param("a"))
    with pytest.raises(TypeError, match="cannot be iterated"):
        iter(Time())


def test_a_post_op_on_a_non_post_expression_names_the_stage() -> None:
    with pytest.raises(TypeError, match=r"rolling\(\) applies to an output.*step stage"):
        Time().rolling(7)
    with pytest.raises(TypeError, match=r"at\(\) applies to an output.*run stage"):
        Param("a").at(1.0)


def test_a_flow_rate_that_reads_an_output_fails_at_compile() -> None:
    outputs = OutputSet()
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    with pytest.raises(ValueError, match="cannot read a post-solve output"):
        model.add_flow(TransitionFlow("f", state["S"], state["I"], Param("b") * outputs.ref("inc")))
        model.compile()


def _pop_set() -> tuple[OutputSet, Result]:
    outputs = OutputSet()
    outputs["pop"] = Compartments()
    return outputs, _scalar_result("pop", np.arange(1.0, 5.0))


def test_a_post_reference_combines_with_arrays_and_numbers() -> None:
    outputs, result = _pop_set()
    outputs["jax"] = outputs.ref("pop") * jnp.ones(4)
    outputs["maxed"] = maximum(outputs.ref("pop"), np.full(4, 2.5))
    outputs["np_max"] = np.maximum(outputs.ref("pop"), jnp.full(4, 2.5))
    outputs["pow"] = outputs.ref("pop") ** 2
    outputs["ints"] = outputs.ref("pop") + np.arange(4)
    named = outputs.evaluate(result, None)  # no parameters needed for any of these
    pop = np.arange(1.0, 5.0)
    np.testing.assert_allclose(np.asarray(named["jax"].values), pop)
    np.testing.assert_allclose(np.asarray(named["maxed"].values), np.maximum(pop, 2.5))
    np.testing.assert_allclose(np.asarray(named["np_max"].values), np.maximum(pop, 2.5))
    np.testing.assert_allclose(np.asarray(named["pow"].values), pop**2)
    np.testing.assert_allclose(np.asarray(named["ints"].values), pop + np.arange(4))
    outputs["scalar"] = maximum(outputs.ref("pop"), 2.5)
    named = outputs.evaluate(result, None, names=["scalar"])
    np.testing.assert_allclose(np.asarray(named["scalar"].values), np.maximum(pop, 2.5))


def test_a_deferred_function_receives_ints_and_bools_as_written() -> None:
    outputs, result = _pop_set()
    seen: dict[str, Any] = {}

    def record(series: Output, n: Any, flag: Any) -> Any:
        seen.update(n=n, flag=flag)
        return series

    outputs["x"] = defer(record)(outputs.ref("pop"), 3, True)
    outputs.evaluate(result, None, names=["x"])
    assert type(seen["n"]) is int and type(seen["flag"]) is bool


def test_a_node_assigned_under_two_names_is_evaluated_once() -> None:
    outputs, result = _pop_set()
    calls: list[int] = []

    def counted(series: Output) -> Any:
        calls.append(1)
        return series

    shared = defer(counted)(outputs.ref("pop"))
    outputs["a"] = shared
    outputs["b"] = shared
    outputs["c"] = shared + shared
    assert outputs["a"] is outputs["b"]
    outputs.evaluate(result, None, names=["a", "b", "c"])
    assert len(calls) == 1


def test_lifting_keeps_a_shared_step_subtree_one_object() -> None:
    outputs = OutputSet()
    outputs["pop"] = Compartments()
    step = Param("b") * Time()
    outputs["x"] = outputs.ref("pop") * step
    outputs["y"] = outputs.ref("pop") + step
    x, y = outputs["x"], outputs["y"]
    assert isinstance(x, BinOp) and isinstance(y, BinOp)
    assert isinstance(x.right, Saved) and x.right is y.right
    assert isinstance(x.right.quantity, SavedExpr)
    assert len(outputs.plan().requests) == 2  # pop, and one save of the step expression


def test_a_step_subtree_under_an_unsupported_post_node_is_refused() -> None:
    outputs = OutputSet()
    outputs["pop"] = Compartments()
    bad = Interp("linear", (Const(0.0), Const(1.0)), (Const(0.0), Const(1.0)), outputs.ref("pop"))
    assert outputs.set("fine", bad) is bad  # nothing to save beneath it: stored as is
    worse = Interp("linear", (Const(0.0), Const(1.0)), (Time(), Const(1.0)), outputs.ref("pop"))
    with pytest.raises(TypeError, match="Interp"):
        outputs["worse"] = worse


def test_a_parameter_only_output_is_an_array_and_differentiates() -> None:
    outputs, result = _pop_set()
    outputs["r0"] = Param("b") / Param("g")
    named = outputs.evaluate(result, {"b": 0.3, "g": 0.1})
    assert float(named.arrays["r0"]) == pytest.approx(3.0)
    assert float(named["r0"]) == pytest.approx(3.0)

    def r0(b: Any) -> Any:
        return outputs.evaluate(result, {"b": b, "g": 0.1}, names=["r0"]).arrays["r0"]

    assert float(jax.grad(r0)(0.3)) == pytest.approx(10.0)


def test_ref_names_are_validated() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        OutputSet().ref("")
    assert OutputSet().ref("a") == OutputRef("a")


def test_a_rate_expression_accepts_a_save_spec() -> None:
    node = Param("b") * FlowMass("inf")
    assert isinstance(node, BinOp) and node.right == Saved(FlowMass("inf"))
    assert as_rate(Compartments()) == Saved(Compartments())
    outputs = OutputSet()
    outputs["x"] = node
    assert list(outputs.plan().requests) == ["x"]


def test_field_refs_reads_a_post_stage_defer() -> None:
    from typing import NamedTuple

    class Pair(NamedTuple):
        scaled: Any
        raw: Any

    def split(params: Any, series: Any) -> Pair:
        return Pair(params["k"] * series, series)

    outputs, result = _pop_set()
    refs = field_refs(defer(split)(Params(), outputs.ref("pop").array()), Pair)
    outputs["scaled"] = refs.scaled
    outputs["raw"] = refs.raw
    named = outputs.evaluate(result, {"k": 2.0}, names=["scaled", "raw"])
    np.testing.assert_allclose(np.asarray(named["scaled"]), 2.0 * np.arange(1.0, 5.0))
    np.testing.assert_allclose(np.asarray(named["raw"]), np.arange(1.0, 5.0))
