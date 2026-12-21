"""Typing cases for step 43: the mistakes mypy now rejects.

``tests/test_typed_stages.py`` runs ``mypy --strict`` on this file and expects a clean run.
Every ``# type: ignore[code]`` marks a line that MUST be an error: ``--strict`` enables
``warn_unused_ignores``, so a line mypy stops rejecting fails the run. Nothing here is
executed.

The error code depends on context. An operator written inline in a slot is reported as
``[operator]`` (mypy pushes the expected stage into the operator); through a variable it is
``[arg-type]``. The cases below go through a variable so the code is stable.
"""

from __future__ import annotations

from typing import Any

from summer4 import (
    Compartments,
    EntryFlow,
    Everything,
    ExitFlow,
    InitialPopulation,
    Multiply,
    OutputSet,
    Param,
    Property,
    Split,
    Time,
    Transform,
    TransitionFlow,
    defer,
    eval_closed,
    exp,
)
from summer4.epi.calibration.likelihoods import NegativeBinomial, Normal
from summer4.epi.infection import custom_kind
from summer4.flows import Post, Run, Step
from summer4.flows.rates import BinOp, RateOps, UnaryOp
from summer4.timevarying import linear


def fn(*args: Any) -> Any:
    return args


age = Property("age", ("0", "5"))
b = Param("b")
t = Time()


def reject_cases(outputs: OutputSet) -> None:
    inc = outputs.ref("inc")
    step_expr = b + t
    post_expr = inc + b
    post_op = t.rolling(7)

    # The lattice runs one way.
    wrong_run: RateOps[Run] = step_expr  # type: ignore[assignment]
    wrong_step: RateOps[Step] = post_expr  # type: ignore[assignment]
    still_post: RateOps[Post] = post_expr
    del wrong_run, wrong_step, still_post

    # A post-solve expression in a rate slot.
    TransitionFlow("f", Everything(), Everything(), post_expr)  # type: ignore[arg-type]
    TransitionFlow("f", Everything(), Everything(), post_op)  # type: ignore[arg-type]
    TransitionFlow("f", Everything(), Everything(), inc)  # type: ignore[arg-type]
    ExitFlow("x", Everything(), post_expr)  # type: ignore[arg-type]
    EntryFlow("e", Everything(), post_expr)  # type: ignore[arg-type]
    Multiply(post_expr)  # type: ignore[arg-type]
    Transform(fn, b, post_expr)  # type: ignore[arg-type]
    custom_kind(fn, post_expr)  # type: ignore[arg-type]
    TransitionFlow("f", Everything(), Everything(), defer(fn)(inc, b))  # type: ignore[arg-type]
    TransitionFlow("f", Everything(), Everything(), exp(post_expr))  # type: ignore[arg-type]
    TransitionFlow(
        "f",
        Everything(),
        Everything(),
        b,
        split={"age": {"0": post_expr, "5": 0.5}},  # type: ignore[dict-item]
    )

    # Time (a step-stage node) in an initial population or a closed evaluation.
    InitialPopulation({Everything(): t})  # type: ignore[dict-item]
    InitialPopulation({Everything(): step_expr})  # type: ignore[dict-item]
    InitialPopulation({Everything(): 1.0}, splits=(Split(age, step_expr),))  # type: ignore[arg-type]
    InitialPopulation(
        {Everything(): 1.0},
        splits=(Split(age, {"0": t, "5": 0.5}),),  # type: ignore[dict-item]
    )
    InitialPopulation({Everything(): defer(fn)(b, t)})  # type: ignore[dict-item]
    eval_closed(step_expr, None)  # type: ignore[arg-type]
    eval_closed(t, None)  # type: ignore[arg-type]

    # A step-stage likelihood scale.
    Normal(sd=t)  # type: ignore[arg-type]
    Normal(sd=exp(t))  # type: ignore[arg-type]
    Normal(sd=step_expr)  # type: ignore[arg-type]
    NegativeBinomial(dispersion=exp(t))  # type: ignore[arg-type]
    NegativeBinomial(dispersion=post_expr)  # type: ignore[arg-type]

    # Nodes built directly keep the stage of their children.
    direct = BinOp("add", b, t)
    InitialPopulation({Everything(): direct})  # type: ignore[dict-item]
    TransitionFlow("f", Everything(), Everything(), direct)
    InitialPopulation({Everything(): BinOp("add", b, b)})
    TransitionFlow("f", Everything(), Everything(), UnaryOp("neg", inc))  # type: ignore[arg-type]

    # Save specs are post-stage.
    TransitionFlow("f", Everything(), Everything(), Compartments() + b)  # type: ignore[arg-type]
    # A time-varying helper over time is a step-stage rate.
    ramp = linear(t, [0.0, 10.0], [1.0, 2.0])
    InitialPopulation({Everything(): ramp})  # type: ignore[dict-item]
