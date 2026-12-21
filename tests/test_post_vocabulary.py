"""Step 53: post-ops on step-stage receivers, operators on save specs, three more post-ops,
and a ``defer`` that returns several outputs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, NamedTuple

import jax
import numpy as np
import pytest

from summer4 import (
    Compartments,
    CompiledModel,
    FlowMass,
    FlowModel,
    Output,
    OutputSet,
    Param,
    Property,
    PropertyMap,
    Reduce,
    Time,
    TransitionFlow,
    defer,
    exp,
    field_refs,
)
from summer4.flows.rates import BinOp, Item, RateOps, _rate_bytes
from summer4.flows.stages import rate_stage
from summer4.results.expr import POST_METHODS, PostOp
from summer4.results.plan import _PostOpChain

STATE = Property("state", ("S", "I", "R"))
AGE = Property("age", ("young", "old"))
PMAP = PropertyMap.from_property(STATE).stratify(AGE)
Y0 = np.array([90.0, 80.0, 10.0, 20.0, 0.0, 0.0])
PARAMS = {"b": 0.3, "g": 0.1}
EULER: dict[str, Any] = {"t0": 0.0, "t1": 5.0, "dt": 1.0, "solver": "euler"}
BETA = Param("b") * exp(-0.1 * Time())
TIMES = np.arange(6.0)


def _sir() -> CompiledModel:
    model = FlowModel(PMAP)
    model.add_flow(TransitionFlow("inf", STATE["S"], STATE["I"], BETA))
    model.add_flow(TransitionFlow("rec", STATE["I"], STATE["R"], Param("g")))
    return model.compile()


def _run(outputs: OutputSet) -> Any:
    return _sir().run(PARAMS, Y0, outputs=outputs, **EULER)


def _flat(values: Any) -> np.ndarray:
    """The values of an output with every non-time axis flattened: ``(time, rest)``."""
    array = np.asarray(values)
    return array.reshape(array.shape[0], -1)


def _trapezoid_running(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    steps = 0.5 * (values[1:] + values[:-1]) * np.diff(times)
    return np.concatenate([[0.0], np.cumsum(steps)])


# --- G2: post-ops on step-stage receivers ----------------------------------------------


def test_cumulative_integral_of_a_time_dependent_expression() -> None:
    outputs = OutputSet()
    outputs["ci"] = BETA.cumulative_integral()
    named = _run(outputs)
    beta = 0.3 * np.exp(-0.1 * TIMES)
    got = np.asarray(named["ci"].array())
    np.testing.assert_allclose(got, _trapezoid_running(beta, TIMES), rtol=1e-12, atol=1e-15)
    assert got[0] == 0.0
    # The trapezoid of a smooth rate tracks its integral 3 * (1 - exp(-0.1 t)).
    np.testing.assert_allclose(got, 3.0 * (1.0 - np.exp(-0.1 * TIMES)), rtol=2e-3, atol=1e-12)


def test_cumulative_integral_of_a_linear_rate_is_exact() -> None:
    outputs = OutputSet()
    outputs["ci"] = (Param("b") * Time()).cumulative_integral()
    named = _run(outputs)
    np.testing.assert_allclose(np.asarray(named["ci"].array()), 0.15 * TIMES**2, rtol=1e-12)


def test_post_op_on_a_step_stage_receiver_is_saved_by_the_solve() -> None:
    outputs = OutputSet()
    outputs["ci"] = (Param("b") * Time()).cumulative_integral()
    kinds = {key: type(req.what).__name__ for key, req in outputs.plan().requests.items()}
    assert kinds == {"ci": "SavedExpr"}
    assert rate_stage(outputs["ci"]) == "post"


def test_a_post_op_on_a_step_stage_node_builds_a_post_op() -> None:
    node = Time().rolling(7)
    assert isinstance(node, PostOp) and node.method == "rolling"
    assert rate_stage(node) == "post"


def test_cumulative_integral_of_a_step_expression_under_jit() -> None:
    outputs = OutputSet()
    outputs["ci"] = BETA.cumulative_integral()
    cm = _sir()

    @jax.jit
    def series(b: Any) -> Any:
        return cm.run({**PARAMS, "b": b}, Y0, outputs=outputs, **EULER)["ci"].array()

    expected = _trapezoid_running(0.3 * np.exp(-0.1 * TIMES), TIMES)
    np.testing.assert_allclose(np.asarray(series(0.3)), expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(series(0.6)), 2.0 * expected, rtol=1e-12, atol=1e-15)


def test_rolling_over_a_reduce_node() -> None:
    outputs = OutputSet()
    outputs["i"] = Reduce(where=STATE["I"])
    outputs["roll"] = Reduce(where=STATE["I"]).rolling(3)
    named = _run(outputs)
    series = np.asarray(named["i"].array())
    got = np.asarray(named["roll"].array())
    np.testing.assert_allclose(got[-1], series[-3:].mean(), rtol=1e-12)
    np.testing.assert_allclose(got[3], series[1:4].mean(), rtol=1e-12)
    # one save for the infectious series, shared by both outputs
    assert len(outputs.plan().requests) == 1


def test_a_post_op_on_a_constant_raises_naming_it() -> None:
    for method in (
        lambda: Param("b").rolling(3),
        lambda: Param("b").cumsum(),
        lambda: (Param("b") * 2.0).at(1.0),
        lambda: Param("b").between(0.0, 1.0),
        lambda: Param("b").resample(2),
    ):
        with pytest.raises(TypeError, match="constant"):
            method()


# --- G3: operators on save specs -------------------------------------------------------


def test_scalar_times_a_flow_mass_equals_the_same_on_a_ref() -> None:
    outputs = OutputSet()
    outputs["m"] = FlowMass("inf")
    outputs["two"] = 2 * FlowMass("inf")
    outputs["two_ref"] = 2 * outputs.ref("m")
    outputs["rtwo"] = FlowMass("inf") * 2.0
    named = _run(outputs)
    mass = _flat(named["m"].array())
    assert mass.shape[0] == 6 and mass.shape[1] >= 1 and mass.any()
    np.testing.assert_allclose(_flat(named["two"].array()), 2.0 * mass, rtol=1e-12)
    np.testing.assert_allclose(_flat(named["two_ref"].array()), 2.0 * mass, rtol=1e-12)
    np.testing.assert_allclose(_flat(named["rtwo"].array()), 2.0 * mass, rtol=1e-12)


def test_difference_of_flow_masses_summed() -> None:
    outputs = OutputSet()
    outputs["inc"] = FlowMass("inf").sum_by()
    outputs["rec"] = FlowMass("rec").sum_by()
    # Two save specs of one flow share their edge map, so they combine edge by edge.
    outputs["net"] = (FlowMass("inf") - 0.25 * FlowMass("inf")).sum_by()
    outputs["net_ref"] = outputs.ref("inc") - outputs.ref("rec")
    outputs["net_spec"] = FlowMass("inf").sum_by() - FlowMass("rec").sum_by()
    named = _run(outputs)
    inc = np.asarray(named["inc"].array())
    rec = np.asarray(named["rec"].array())
    assert inc.any() and rec.any()
    np.testing.assert_allclose(np.asarray(named["net"].array()), 0.75 * inc, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["net_ref"].array()), inc - rec, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["net_spec"].array()), inc - rec, rtol=1e-12)


def test_numpy_exp_of_a_flow_mass_then_sum_by() -> None:
    outputs = OutputSet()
    outputs["m"] = FlowMass("inf")
    outputs["e"] = np.exp(FlowMass("inf")).sum_by()
    outputs["e_ref"] = np.exp(outputs.ref("m")).sum_by()
    named = _run(outputs)
    mass = _flat(named["m"].array())
    expected = np.exp(mass).sum(axis=1)
    np.testing.assert_allclose(np.asarray(named["e"].array()), expected, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["e_ref"].array()), expected, rtol=1e-12)


def test_unary_and_reflected_operators_on_save_specs() -> None:
    outputs = OutputSet()
    outputs["m"] = Compartments()
    outputs["neg"] = -Compartments()
    outputs["abs"] = abs(-Compartments())
    outputs["one_minus"] = 1 - Compartments()
    outputs["sq"] = Compartments() ** 2
    outputs["inv"] = 1 / Compartments() ** 0
    named = _run(outputs)
    comp = _flat(named["m"].array())
    np.testing.assert_allclose(_flat(named["neg"].array()), -comp)
    np.testing.assert_allclose(_flat(named["abs"].array()), comp)
    np.testing.assert_allclose(_flat(named["one_minus"].array()), 1.0 - comp)
    np.testing.assert_allclose(_flat(named["sq"].array()), comp**2)
    np.testing.assert_allclose(_flat(named["inv"].array()), np.ones_like(comp))


def test_a_flow_mass_over_compartments_builds_a_post_node() -> None:
    node = FlowMass("inf") / Compartments()
    assert isinstance(node, BinOp) and node.op == "div"
    assert rate_stage(node) == "post"
    assert isinstance(np.exp(FlowMass("inf")), RateOps)
    assert isinstance(np.ones(3) * FlowMass("inf"), RateOps)


def test_operators_on_save_specs_under_jit() -> None:
    outputs = OutputSet()
    outputs["twice"] = 2 * Compartments()
    cm = _sir()

    @jax.jit
    def total(y0: Any) -> Any:
        return cm.run(PARAMS, y0, outputs=outputs, **EULER)["twice"].array()

    got = np.asarray(total(Y0))
    np.testing.assert_allclose(got[0], 2.0 * Y0)
    np.testing.assert_allclose(got.sum(axis=1), 2.0 * Y0.sum() * np.ones(6), rtol=1e-12)


def test_save_specs_keep_their_equality_and_hash() -> None:
    assert FlowMass("inf") == FlowMass("inf")
    assert FlowMass("inf") != FlowMass("rec")
    assert hash(FlowMass("inf")) == hash(FlowMass("inf"))
    assert {Compartments(): 1}[Compartments()] == 1
    assert Compartments() != 1


def test_array_functions_on_an_output_stay_unsupported_like_a_ref() -> None:
    outputs = OutputSet()
    ref = outputs.flow("inc", "inf")
    for call in (np.sum, np.cumsum):
        with pytest.raises(TypeError) as on_ref:
            call(ref)
        with pytest.raises(TypeError) as on_spec:
            call(FlowMass("inf"))
        assert type(on_ref.value) is type(on_spec.value) is TypeError
        assert str(on_ref.value).split("'")[1] == str(on_spec.value).split("'")[1]


# --- G5: between, reduce_by, resample --------------------------------------------------


def _with_inc() -> tuple[OutputSet, Output]:
    outputs = OutputSet()
    outputs.flow("inc", "inf")
    base = _run(outputs)
    return outputs, base["inc"]


def test_every_post_method_is_on_rate_ops_the_save_specs_and_output() -> None:
    assert {"between", "reduce_by", "resample"} <= POST_METHODS
    assert len(POST_METHODS) == 16
    for name in sorted(POST_METHODS):
        assert callable(getattr(RateOps, name)), name
        assert callable(getattr(_PostOpChain, name)), name
        assert callable(getattr(Output, name)), name


def test_between_equals_the_output_method() -> None:
    outputs, inc = _with_inc()
    outputs["win"] = outputs.ref("inc").between(1, 3)
    outputs["spec"] = Compartments().sum_by().between(1, 3)
    outputs["comp"] = Compartments().sum_by()
    named = _run(outputs)
    want = np.asarray(inc.array())[1:4]
    got = named["win"]
    np.testing.assert_allclose(np.asarray(got.array()), want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(got.times.values), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(np.asarray(got.array()), np.asarray(inc.between(1, 3).array()))
    np.testing.assert_allclose(
        np.asarray(named["spec"].array()), np.asarray(named["comp"].array())[1:4]
    )


def test_between_under_jit() -> None:
    outputs, inc = _with_inc()
    outputs["win"] = outputs.ref("inc").between(1, 3)
    cm = _sir()

    @jax.jit
    def window(g: Any) -> Any:
        return cm.run({**PARAMS, "g": g}, Y0, outputs=outputs, **EULER)["win"].array()

    expected = np.asarray(inc.array())[1:4]
    np.testing.assert_allclose(np.asarray(window(0.1)), expected, rtol=1e-12)


def test_reduce_by_and_resample_equal_the_output_methods() -> None:
    outputs, inc = _with_inc()
    grouping = inc.times.grouping(2)
    ref = outputs.ref("inc")
    outputs["rb"] = ref.reduce_by(grouping)
    outputs["rb_mean"] = ref.reduce_by(grouping, how="mean")
    outputs["rs"] = ref.resample(2)
    outputs["rs_mean"] = ref.resample(2, how="mean")
    named = _run(outputs)
    values = np.asarray(inc.array())
    pairs = np.stack([values[0] + values[1], values[2] + values[3], values[4] + values[5]])
    np.testing.assert_allclose(np.asarray(named["rb"].array()), pairs, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["rs"].array()), pairs, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["rb_mean"].array()), pairs / 2.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["rs_mean"].array()), pairs / 2.0, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(named["rb"].array()), np.asarray(inc.reduce_by(grouping).array())
    )
    np.testing.assert_allclose(np.asarray(named["rs"].array()), np.asarray(inc.resample(2).array()))
    np.testing.assert_allclose(np.asarray(named["rb"].times.values), [0.0, 2.0, 4.0])


def test_the_new_post_ops_have_a_stable_digest() -> None:
    _, inc = _with_inc()
    outputs = OutputSet()
    ref = outputs.ref("inc")
    first, second = inc.times.grouping(2), inc.times.grouping(3)
    assert _rate_bytes(ref.reduce_by(first)) == _rate_bytes(ref.reduce_by(inc.times.grouping(2)))
    assert _rate_bytes(ref.reduce_by(first)) != _rate_bytes(ref.reduce_by(second))
    assert _rate_bytes(ref.between(1, 3)) != _rate_bytes(ref.between(1, 4))
    assert _rate_bytes(ref.resample(2)) != _rate_bytes(ref.resample(2, how="mean"))


# --- G6: several outputs from one defer ------------------------------------------------


class Two(NamedTuple):
    a: Any
    b: Any


def test_a_deferred_function_returning_a_named_tuple_gives_two_outputs() -> None:
    calls: list[int] = []

    def split(inc: Output) -> Two:
        calls.append(1)
        values = inc.array()
        return Two(values * 2.0, values + 1.0)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    both = defer(split)(outputs.ref("inc"))
    fields = field_refs(both, Two)
    assert isinstance(fields.a, Item) and isinstance(fields.b, Item)
    outputs["a"] = fields.a
    outputs["b"] = fields.b
    named = _run(outputs)
    inc = np.asarray(named["inc"].array())
    np.testing.assert_allclose(np.asarray(named["a"].array()), 2.0 * inc, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["b"].array()), inc + 1.0, rtol=1e-12)
    assert named["a"].dims == named["inc"].dims == named["b"].dims
    assert calls == [1]


def test_a_deferred_mapping_and_the_item_spelling() -> None:
    calls: list[int] = []

    def split(inc: Output) -> dict[str, Any]:
        calls.append(1)
        values = inc.array()
        return {"a": values * 3.0, "b": values - 1.0}

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    both = defer(split)(outputs.ref("inc"))
    assert both["a"] == Item(both, "a")
    outputs["a"] = both["a"]
    outputs["b"] = both["b"]
    named = _run(outputs)
    inc = np.asarray(named["inc"].array())
    np.testing.assert_allclose(np.asarray(named["a"].array()), 3.0 * inc, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["b"].array()), inc - 1.0, rtol=1e-12)
    assert calls == [1]


def test_a_deferred_bundle_under_jit_gives_the_same_values() -> None:
    def split(inc: Output) -> Two:
        values = inc.array()
        return Two(values * 2.0, values + 1.0)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    fields = field_refs(defer(split)(outputs.ref("inc")), Two)
    outputs["a"] = fields.a
    cm = _sir()

    @jax.jit
    def doubled(g: Any) -> Any:
        return cm.run({**PARAMS, "g": g}, Y0, outputs=outputs, **EULER)["a"].array()

    reference = np.asarray(_run(outputs)["inc"].array())
    np.testing.assert_allclose(np.asarray(doubled(0.1)), 2.0 * reference, rtol=1e-12)


def test_naming_the_whole_tuple_raises() -> None:
    def split(inc: Output) -> Two:
        values = inc.array()
        return Two(values, values)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    outputs["both"] = defer(split)(outputs.ref("inc"))
    with pytest.raises(TypeError, match=r"name one field, for example `field_refs\(expr, Schema\)"):
        _run(outputs)


def test_a_field_of_the_wrong_shape_names_the_field() -> None:
    def bad(inc: Output) -> Two:
        values = inc.array()
        return Two(values, values[:3])

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    fields = field_refs(defer(bad)(outputs.ref("inc")), Two)
    outputs["a"] = fields.a
    with pytest.raises(TypeError, match="field 'b'"):
        _run(outputs)


def test_a_hidden_bundle_read_by_field_is_not_returned() -> None:
    calls: list[int] = []

    def split(inc: Output) -> Two:
        calls.append(1)
        values = inc.array()
        return Two(values * 2.0, values + 1.0)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    outputs.set("both", defer(split)(outputs.ref("inc")), keep=False)
    fields = field_refs(outputs.ref("both"), Two)
    outputs["a"] = fields.a
    outputs["b"] = fields.b
    cm = _sir()
    result = cm.run(PARAMS, Y0, save=outputs.plan(), **EULER)
    named = outputs.evaluate(result, PARAMS)
    inc = np.asarray(named["inc"].array())
    np.testing.assert_allclose(np.asarray(named["a"].array()), 2.0 * inc, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["b"].array()), inc + 1.0, rtol=1e-12)
    assert "both" not in named.outputs and "both" not in named.arrays
    assert calls == [1]
    with pytest.raises(TypeError, match="name one field"):
        outputs.evaluate(result, PARAMS, names=["both"])


class Outer(NamedTuple):
    inner: Any
    c: Any


def test_a_nested_named_tuple_bundle_is_read_by_field_after_the_solve() -> None:
    def nest(inc: Output) -> Outer:
        v = inc.array()
        return Outer(inner=Two(v * 2.0, v + 1.0), c=v * 5.0)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    top = field_refs(defer(nest)(outputs.ref("inc")), Outer)
    inner = field_refs(top.inner, Two)
    outputs["a"] = inner.a
    outputs["b"] = inner.b
    outputs["c"] = top.c
    named = _run(outputs)
    inc = np.asarray(named["inc"].array())
    np.testing.assert_allclose(np.asarray(named["a"].array()), 2.0 * inc, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["b"].array()), inc + 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(named["c"].array()), 5.0 * inc, rtol=1e-12)


def test_a_nested_bad_field_names_its_path() -> None:
    def bad(inc: Output) -> Outer:
        v = inc.array()
        return Outer(inner=Two(v, v[:3]), c=v)

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    top = field_refs(defer(bad)(outputs.ref("inc")), Outer)
    outputs["c"] = top.c
    with pytest.raises(TypeError, match=r"inner\.b"):
        _run(outputs)


def test_a_dict_and_a_defaultdict_return_come_back_as_dicts() -> None:
    from summer4.results.expr import apply_deferred

    out = apply_deferred(lambda: {"a": 1.0, "n": {"b": 2.0}}, [], {})
    assert type(out) is dict and type(out["n"]) is dict
    mapped = defaultdict(float)
    mapped["a"] = 3.0
    got = apply_deferred(lambda: mapped, [], {})
    assert type(got) is dict and got == {"a": 3.0}

    def split(inc: Output) -> Any:
        values = inc.array()
        bundle: defaultdict[str, Any] = defaultdict(float)
        bundle["a"] = values * 3.0
        return bundle

    outputs = OutputSet()
    outputs.flow("inc", "inf")
    outputs["a"] = defer(split)(outputs.ref("inc"))["a"]
    named = _run(outputs)
    np.testing.assert_allclose(
        np.asarray(named["a"].array()), 3.0 * np.asarray(named["inc"].array()), rtol=1e-12
    )


def test_taking_a_field_of_a_non_bundle_raises_a_clear_error_after_the_solve() -> None:
    outputs = OutputSet()
    outputs.flow("inc", "inf")
    outputs["x"] = outputs.ref("inc")["x"]
    with pytest.raises(TypeError, match="Cannot take field 'x' of a Output"):
        _run(outputs)


def test_taking_a_field_of_a_non_bundle_raises_a_clear_error_in_a_model() -> None:
    model = FlowModel(PMAP)
    model.add_flow(TransitionFlow("inf", STATE["S"], STATE["I"], (Param("b") * Time())["x"]))
    with pytest.raises(TypeError, match="Cannot take field 'x' of a "):
        model.compile().run(PARAMS, Y0, **EULER)


def test_a_post_op_on_a_step_stage_expression_cannot_be_a_flow_rate() -> None:
    for rate in ((Param("b") * Time()).rolling(7), Reduce(Compartments()).sum_by()):
        model = FlowModel(PMAP)
        model.add_flow(TransitionFlow("inf", STATE["S"], STATE["I"], rate))
        with pytest.raises(ValueError, match="cannot read a post-solve output"):
            model.compile()


def test_numpy_integer_arguments_digest_like_python_ints() -> None:
    ref = OutputSet().ref("inc")
    assert _rate_bytes(ref.between(np.int64(1), 3)) == _rate_bytes(ref.between(1, 3))
    assert _rate_bytes(ref.between(np.int32(1), np.int8(3))) == _rate_bytes(ref.between(1, 3))
    node = ref.at_times(np.array([1, 2]))
    assert isinstance(_rate_bytes(node), bytes)
