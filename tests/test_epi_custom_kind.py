"""``custom_kind``: a force-of-infection shape whose arguments are rate expressions."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from summer4 import FlowModel, GroupedRate, Param, Property, PropertyMap, Reduce, TransitionFlow
from summer4.epi import ForceOfInfection, custom_kind
from summer4.flows.compiled import CompiledModel

STATE = Property("state", ("S", "I", "R"))
PMAP = PropertyMap.from_property(STATE)
Y = np.array([990.0, 10.0, 0.0])
RUN = dict(t0=0.0, t1=30.0, dt=0.5, solver="euler")


def _saturating(infectious: GroupedRate, denominator: GroupedRate, k: Any) -> GroupedRate:
    """Saturating frequency-dependent shape: ``i / (n + k)``."""
    return infectious / (denominator + k)


def _foi(kind: Any) -> ForceOfInfection:
    return ForceOfInfection(
        "infection",
        infectious=STATE["I"],
        kind=kind,
        contact_rate=Param("beta"),
    )


def _sir(rate: object) -> CompiledModel:
    model = FlowModel(PMAP)
    model.add_flow(TransitionFlow("infection", STATE["S"], STATE["I"], rate))
    model.add_flow(TransitionFlow("recovery", STATE["I"], STATE["R"], 0.1))
    return model.compile()


def test_custom_kind_matches_hand_written_reduce_rate() -> None:
    custom = _sir(_foi(custom_kind(_saturating, Param("k"))))
    hand = _sir(Param("beta") * Reduce(where=STATE["I"]) / (Reduce() + Param("k")))
    params = {"beta": 0.2, "k": 5.0}
    got = np.asarray(custom.vector_field(0.0, jnp.asarray(Y), params))
    want = np.asarray(hand.vector_field(0.0, jnp.asarray(Y), params))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_grad_of_solved_total_with_respect_to_k_is_finite_and_nonzero() -> None:
    cm = _sir(_foi(custom_kind(_saturating, Param("k"))))

    recovered = PMAP.select(STATE["R"])

    def total(k: object) -> object:
        # Total population is conserved, so the solved total is the final recovered count.
        res = cm.run({"beta": 0.2, "k": k}, jnp.asarray(Y), **RUN)
        return jnp.sum(jnp.asarray(res.final_state.data)[recovered])

    g = jax.grad(total)(5.0)
    assert np.isfinite(float(g))
    assert float(g) != 0.0


def test_parameter_product_argument_is_slotted_in_the_hoist_table() -> None:
    product = Param("a") * Param("b")
    cm = _sir(_foi(custom_kind(_saturating, product)))
    slotted = [entry.node for entry in cm.hoist_table.entries]
    assert any(node is product for node in slotted)


def test_models_differing_only_in_a_custom_kind_argument_have_different_digests() -> None:
    left = _sir(_foi(custom_kind(_saturating, Param("k"))))
    right = _sir(_foi(custom_kind(_saturating, Param("j"))))
    same = _sir(_foi(custom_kind(_saturating, Param("k"))))
    assert left != right
    assert left == same


def test_bare_callable_kind_raises() -> None:
    with pytest.raises(TypeError, match=r"custom_kind\(fn\)"):
        _foi(lambda infectious, denominator: infectious / denominator)


def test_custom_kind_needs_a_function() -> None:
    with pytest.raises(TypeError, match="needs a function"):
        not_a_function: Any = 3
        custom_kind(not_a_function)
