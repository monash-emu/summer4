"""Stage lattice ``run < step < post``: join, classification and rejections."""

from __future__ import annotations

import pytest

from summer4 import EntryFlow, FlowModel, InitialPopulation, Property, PropertyMap
from summer4.flows.compiled import eval_closed
from summer4.flows.rates import Item, Multiply, Param, RateOps, Time, defer, exp
from summer4.flows.stages import build_hoist_table, join_stages, rate_stage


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
