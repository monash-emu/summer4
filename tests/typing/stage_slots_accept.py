"""Typing cases for step 43: every slot accepts the stages it should.

``tests/test_typed_stages.py`` runs ``mypy --strict`` on this file and expects a clean run.
Nothing here is executed.
"""

from __future__ import annotations

from typing import Any

from summer4 import (
    REMAINDER,
    Compartments,
    EntryFlow,
    Everything,
    ExitFlow,
    InitialPopulation,
    Multiply,
    OutputSet,
    Overwrite,
    Param,
    Property,
    Split,
    StateArray,
    Time,
    Transform,
    TransitionFlow,
    defer,
    eval_closed,
    exp,
)
from summer4.epi.calibration.likelihoods import NegativeBinomial, Normal
from summer4.epi.infection import ForceOfInfection, custom_kind
from summer4.flows import Post, Run, Step
from summer4.flows.rates import RateOps


def fn(*args: Any) -> Any:
    return args


age = Property("age", ("0", "5"))
b = Param("b")
t = Time()
state = StateArray()

# --- the markers form the lattice ------------------------------------------------------
run_expr: RateOps[Run] = b * 2.0
step_expr: RateOps[Step] = run_expr
post_expr: RateOps[Post] = step_expr
joined: RateOps[Step] = b + t
step_from_helper: RateOps[Step] = exp(-(b + t))
reversed_ops: RateOps[Step] = 1.0 - t / b


# --- flow rates, adjustments and split proportions: run or step -------------------------
TransitionFlow("f", Everything(), Everything(), b)
TransitionFlow("f", Everything(), Everything(), b + t)
TransitionFlow("f", Everything(), Everything(), 0.5)
TransitionFlow("f", Everything(), Everything(), exp(-(b + t)), absolute=True)
TransitionFlow("f", Everything(), Everything(), defer(fn)(b, t))
TransitionFlow("f", Everything(), Everything(), defer(fn)(1.0))
ExitFlow("x", Everything(), state)
ExitFlow("x", Everything(), b)
EntryFlow("e", Everything(), b * t)
TransitionFlow(
    "f",
    Everything(),
    Everything(),
    b,
    split={"age": {"0": b, "5": 1 - b}},
    adjust=[Multiply(b * t), Overwrite(0.1), Transform(fn, b, t), 2.0, t],
)
Multiply(t)
Overwrite(b + t)
Transform(fn, b, 1.0, t)
ForceOfInfection("foi", infectious=Everything(), contact_rate=b * t, exponent=b)
custom_kind(fn, b, t, 2.0)

# --- initial populations and closed evaluation: run only -------------------------------
InitialPopulation({Everything(): b})
InitialPopulation({Everything(): b + b})
InitialPopulation({Everything(): 100.0})
InitialPopulation({Everything(): exp(b) + 1.0})
InitialPopulation({Everything(): defer(fn)(b)})
InitialPopulation({Everything(): 1.0}, splits=(Split(age, {"0": b, "5": REMAINDER}),))
InitialPopulation({Everything(): 1.0}, splits=(Split(age, {"0": 0.5, "5": 0.5}),))
InitialPopulation({Everything(): 1.0}, splits=(Split(age, defer(fn)(b)),))
eval_closed(b * 2.0, {"b": 1.0})
eval_closed(exp(b), None)

# --- likelihood scales: run only -------------------------------------------------------
Normal(sd=b)
Normal(sd=0.5)
Normal(sd=exp(b) * 2.0)
NegativeBinomial(dispersion=exp(b))
NegativeBinomial(dispersion=10.0)


# --- output sets: any stage ------------------------------------------------------------
def output_cases(outputs: OutputSet) -> None:
    inc = outputs.ref("inc")
    outputs["a"] = inc + b
    outputs["b"] = b + t + inc
    outputs["c"] = t.rolling(7)
    outputs["d"] = (b + t).rolling(7) + inc
    outputs["e"] = Compartments()
    outputs["f"] = b
    outputs["g"] = t
    outputs["h"] = defer(fn)(inc, b)
    outputs["i"] = defer(fn)(Compartments(), b)
    outputs["j"] = Compartments().sum_by() + 1.0
    outputs["k"] = outputs["a"] * 2.0
    outputs.set("l", inc + b, keep=False)
    outputs.set("m", exp(t))
    outputs.set("n", inc.cumsum())
    # A post-op on a run-stage receiver is not rejected by the types (the runtime check is).
    outputs["o"] = b.rolling(7)
