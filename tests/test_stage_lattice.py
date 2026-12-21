"""Stage lattice ``run < step < post``: join, classification and rejections."""

from __future__ import annotations

import pytest

from summer4 import (
    Compartments,
    EntryFlow,
    FlowModel,
    InitialPopulation,
    OutputSet,
    Property,
    PropertyMap,
    Split,
    TransitionFlow,
)
from summer4.epi import FOIKind, ForceOfInfection
from summer4.flows.compiled import eval_closed
from summer4.flows.rates import Item, Multiply, Param, RateOps, Time, as_rate, defer, exp
from summer4.flows.stages import build_hoist_table, contains_post, join_stages, rate_stage
from summer4.results.expr import node_stage


class _Post(RateOps):
    """Test-only node standing in for a post-solve output."""

    def __rate_stage__(self) -> str:
        return "post"

    def __rate_bytes__(self) -> bytes:
        return b"test-post-node"


class _Unknown(RateOps):
    """Test-only node whose stage hook returns a value the lattice does not know."""

    def __rate_stage__(self) -> str:
        return "never"

    def __rate_bytes__(self) -> bytes:
        return b"test-unknown-node"


def _identity(x: object, t: object) -> object:
    del t
    return x


def test_join_stages_takes_the_largest() -> None:
    assert join_stages() == "run"
    assert join_stages("run") == "run"
    assert join_stages("run", "run") == "run"
    assert join_stages("run", "step") == "step"
    assert join_stages("step", "run") == "step"
    assert join_stages("run", "step", "post") == "post"
    assert join_stages("post", "run") == "post"


def test_post_joins_win_over_step_and_run() -> None:
    assert rate_stage(_Post()) == "post"
    assert rate_stage(_Post() + Param("a")) == "post"
    assert rate_stage(Time() * _Post()) == "post"
    assert rate_stage(exp(_Post())) == "post"
    assert rate_stage(defer(_identity)(_Post(), Time())) == "post"
    assert rate_stage(Item(_Post(), "x")) == "post"


def test_existing_stages_are_unchanged() -> None:
    assert rate_stage(Param("a") * Param("b")) == "run"
    assert rate_stage(Param("a") * Time()) == "step"
    assert rate_stage(defer(_identity)(Param("a"), Param("b"))) == "run"
    assert rate_stage(defer(_identity)(Param("a"), Time())) == "step"


def test_unknown_stage_from_hook_raises() -> None:
    with pytest.raises(TypeError, match="must return 'run', 'step' or 'post'"):
        rate_stage(_Unknown())


def test_flow_rate_reading_post_output_is_rejected() -> None:
    state = Property("state", ("Y",))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(EntryFlow("in", state["Y"], Param("b") * _Post()))
    with pytest.raises(ValueError, match="post-solve output"):
        model.compile()


def test_flow_adjustment_reading_post_output_is_rejected() -> None:
    state = Property("state", ("Y",))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(EntryFlow("in", state["Y"], Param("b"), adjust=[Multiply(_Post())]))
    with pytest.raises(ValueError, match="Flow in: a rate cannot read a post-solve output"):
        model.compile()


def test_eval_closed_rejects_post_stage() -> None:
    with pytest.raises(ValueError, match="post-solve output"):
        eval_closed(_Post(), {})


def test_initial_population_base_value_rejects_post_stage() -> None:
    age = Property("age", ("0",))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="must be run-stage, got post-stage"):
        InitialPopulation({age["0"]: _Post()}).compile(pmap)


def test_hoist_slots_the_parameter_product_beside_a_post_node() -> None:
    product = Param("a") * Param("b")
    table = build_hoist_table([_Post() * product])
    assert len(table.entries) == 1
    entry = table.entries[0]
    assert entry.node is product
    assert entry.part == "value"
    assert table.slot == {(id(product), "value"): 0}


_STATE = Property("state", ("S", "I"))


def _foi(contact_rate: RateOps) -> ForceOfInfection:
    return ForceOfInfection(
        "infection", infectious=_STATE["I"], kind=FOIKind.FREQUENCY, contact_rate=contact_rate
    )


def _foi_model(contact_rate: RateOps) -> FlowModel:
    model = FlowModel(PropertyMap.from_property(_STATE))
    model.add_flow(TransitionFlow("inf", _STATE["S"], _STATE["I"], _foi(contact_rate)))
    return model


@pytest.mark.parametrize(
    "hidden",
    [_Post(), as_rate(Compartments()), OutputSet().ref("x"), Param("a") * _Post()],
    ids=["test-node", "save-spec", "output-ref", "product"],
)
def test_post_node_under_fixed_stage_foi_is_rejected_at_compile(hidden: RateOps) -> None:
    assert rate_stage(_foi(hidden)) == "step"  # the hole: the hook hides the post child
    with pytest.raises(ValueError, match="cannot read a post-solve output"):
        _foi_model(hidden).compile()


def test_contains_post_sees_through_fixed_stage_nodes() -> None:
    foi_rate = _foi(_Post())
    assert contains_post(foi_rate)
    assert not contains_post(_foi(Param("a")))
    assert not contains_post(Param("a") * Time())


def test_post_stage_split_proportion_is_rejected_at_compile() -> None:
    focus = Property("focus", ("lo", "hi"))
    pmap = PropertyMap.from_property(_STATE).stratify(focus, where=_STATE["I"])
    model = FlowModel(pmap)
    model.add_flow(
        TransitionFlow(
            "inf",
            _STATE["S"],
            _STATE["I"],
            0.1,
            split={focus: {"lo": 1 - _Post(), "hi": _Post()}},
        )
    )
    with pytest.raises(ValueError, match="cannot read a post-solve output"):
        model.compile()


def test_eval_closed_rejects_post_hidden_under_fixed_stage_node() -> None:
    foi_rate = _foi(_Post())
    with pytest.raises(ValueError, match="post-solve output"):
        eval_closed(foi_rate, {})


def test_initial_population_rejects_post_hidden_under_fixed_stage_node() -> None:
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    hidden = _foi(_Post())
    with pytest.raises(ValueError, match="must be run-stage, got post-stage"):
        InitialPopulation({age["0"]: hidden}).compile(pmap)
    with pytest.raises(ValueError, match="got post-stage"):
        InitialPopulation({age["0"]: 1.0}, splits=(Split(age, hidden),)).compile(pmap)


def test_building_a_shared_dag_is_not_exponential() -> None:
    # 40 doublings share nodes; unmemoised classification would take hours. A
    # generous wall-clock bound is a few seconds; the test passing is the assertion.
    y: RateOps = Param("a") * Time()
    for _ in range(40):
        y = y + y
    assert node_stage(y, {}) == "step"
    z: RateOps = as_rate(Compartments()) * 1.0
    for _ in range(40):
        z = z + z
    assert node_stage(z, {}) == "post"
