"""Step 43 go/no-go spike: can mypy --strict carry a run/step/post stage on a rate node?

Stand-in classes only; nothing here imports summer4. Run:

    pixi run mypy --strict scripts/spikes/typed_stage_spike.py

The file must check clean. Each ``# type: ignore[...]`` marks a line that MUST be an error:
``--strict`` turns on ``warn_unused_ignores``, so if mypy stopped rejecting one of them the
unused ignore would itself fail the run. A clean run therefore proves both the acceptances
and the rejections.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload


class Post:
    """Stage marker: may read post-solve outputs. The top of the lattice."""


class Step(Post):
    """Stage marker: may read time, state and flows."""


class Run(Step):
    """Stage marker: reads parameters and constants only. The bottom."""


class RateOps[S: Post]:
    """``S`` is a phantom parameter; PEP 695 infers it covariant (checked below)."""

    @overload
    def __add__[S1: Post](self: RateOps[S1], other: float) -> RateOps[S1]: ...
    @overload
    def __add__[S1: Post, S2: Post](self: RateOps[S1], other: RateOps[S2]) -> RateOps[S1 | S2]: ...
    def __add__(self, other: object) -> RateOps[Any]:
        return BinOp("add", self, _as_rate(other))

    def __radd__[S1: Post](self: RateOps[S1], other: float) -> RateOps[S1]:
        return BinOp("add", _as_rate(other), self)

    def __neg__[S1: Post](self: RateOps[S1]) -> RateOps[S1]:
        return UnaryOp("neg", self)

    # A post-op: legal on a step or post receiver, always gives a post node.
    def rolling(self: RateOps[Post], window: int) -> RateOps[Post]:
        return PostOp("rolling", self, window)


@dataclass(frozen=True, slots=True)
class Const(RateOps[Run]):
    value: float


@dataclass(frozen=True, slots=True)
class FieldRef(RateOps[Run]):
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Time(RateOps[Step]):
    pass


@dataclass(frozen=True, slots=True)
class Saved(RateOps[Post]):
    key: str


@dataclass(frozen=True, slots=True)
class PostOp(RateOps[Post]):
    method: str
    arg: RateOps[Post]
    window: int


# Interior nodes: every child field is typed with the node's own ``S``, so a node a user
# builds directly gets the largest stage of its children (``BinOp("add", b, t)`` is
# ``BinOp[Step]``). With no field mentioning ``S``, mypy asks the user for an annotation.
@dataclass(frozen=True, slots=True)
class BinOp[S: Post](RateOps[S]):
    op: str
    left: RateOps[S]
    right: RateOps[S]


@dataclass(frozen=True, slots=True)
class UnaryOp[S: Post](RateOps[S]):
    op: str
    arg: RateOps[S]


# A node whose constructor takes untyped arguments (``Defer``, ``Lookup``) cannot solve
# ``S``. A default of ``Any`` keeps it usable in every slot, unchecked.
@dataclass(frozen=True, slots=True, init=False)
class Opaque[S: Post = Any](RateOps[S]):
    args: tuple[object, ...]

    def __init__(self, *args: object) -> None:
        object.__setattr__(self, "args", args)


def _as_rate(value: object) -> RateOps[Any]:
    if isinstance(value, RateOps):
        return value
    assert isinstance(value, (int, float))
    return Const(float(value))


@overload
def exp[S1: Post](arg: RateOps[S1]) -> RateOps[S1]: ...
@overload
def exp(arg: float) -> RateOps[Run]: ...
def exp(arg: object) -> RateOps[Any]:
    return UnaryOp("exp", _as_rate(arg))


def defer(fn: Callable[..., Any]) -> Callable[..., RateOps[Any]]:
    """The honest typing: the stage of a deferred call is not tracked (see findings)."""

    def wrapped(*args: object) -> RateOps[Any]:
        del args
        return UnaryOp("defer", Const(0.0))

    return wrapped


def joined[S1: Post](*args: RateOps[S1]) -> RateOps[S1]:
    """Variadic join: does mypy solve S1 as the largest stage among the arguments?"""
    return BinOp("join", args[0], args[-1])


# --- the three slots -------------------------------------------------------------------


def flow_rate(rate: RateOps[Step] | float) -> None: ...
def initial_value(value: RateOps[Run] | float) -> None: ...
def likelihood_sd(sd: RateOps[Run] | float) -> None: ...
def set_output(value: RateOps[Post]) -> None: ...


b = FieldRef(("b",))
t = Time()
inc = Saved("inc")

# Acceptances: one per slot, including the joins.
flow_rate(b)
flow_rate(b + t)
flow_rate(t + b)
flow_rate(1.0 + b + t)
flow_rate(exp(-(b + t)))
flow_rate(0.5)
initial_value(b + b)
initial_value(exp(b) + 1.0)
likelihood_sd(exp(b))
set_output(inc + b)
set_output(b + t + inc)
set_output(t.rolling(7))
set_output((b + t).rolling(7) + inc)
flow_rate(joined(b, t))
set_output(joined(b, t, inc))

# Rejections: each of these MUST be a mypy error.
flow_rate(inc + b)  # type: ignore[arg-type]
flow_rate(t.rolling(7))  # type: ignore[arg-type]
flow_rate(joined(b, inc))  # type: ignore[arg-type]
initial_value(t)  # type: ignore[arg-type]
# Inline, mypy pushes the expected stage into the operator and reports [operator]
# ("Unsupported operand types for +"); through a variable it reports [arg-type].
initial_value(b + t)  # type: ignore[operator]
_b_plus_t = b + t
initial_value(_b_plus_t)  # type: ignore[arg-type]
likelihood_sd(exp(t))  # type: ignore[arg-type]
likelihood_sd(inc)  # type: ignore[arg-type]

# Nodes built directly, not through an operator.
direct_step = BinOp("add", b, t)
flow_rate(direct_step)
initial_value(direct_step)  # type: ignore[arg-type]
initial_value(BinOp("add", b, b))
set_output(BinOp("mul", inc, t))
flow_rate(UnaryOp("neg", inc))  # type: ignore[arg-type]
opaque = Opaque(b, 1.0, "x")
flow_rate(opaque)
initial_value(opaque)

# Not checked statically (recorded as a limit): a post-op on a run-stage receiver.
# ``RateOps[Run]`` is a subtype of ``RateOps[Post]``, so ``b.rolling(7)`` type-checks;
# the runtime check keeps rejecting it.
set_output(b.rolling(7))
