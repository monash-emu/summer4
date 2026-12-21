"""Stage-typed rate expressions (step 43): mypy accepts and rejects the right programs.

The cases live in ``tests/typing/``: ordinary Python files that import the real ``summer4``
and are never executed. ``stage_slots_accept.py`` holds one acceptance per slot;
``stage_slots_reject.py`` holds one rejection per mistake, each on a line marked
``# type: ignore[code]``. ``--strict`` enables ``warn_unused_ignores``, so a clean mypy run
proves both halves: every accepted line type-checks, and every marked line is an error.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from summer4 import Compartments, Param, Time
from summer4.flows import Post, Run, Step
from summer4.flows.rates import BinOp, Const, RateOps, UnaryOp

mypy_api = pytest.importorskip("mypy.api")

ROOT = Path(__file__).resolve().parent.parent
CASES = sorted((ROOT / "tests" / "typing").glob("*.py"))


def test_typing_cases_exist() -> None:
    names = {path.name for path in CASES}
    assert {"stage_slots_accept.py", "stage_slots_reject.py"} <= names


@pytest.mark.parametrize("case", CASES, ids=lambda path: path.name)
def test_typing_case_checks_clean_under_strict(case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The project config's mypy_path ("src") is relative to the working directory.
    monkeypatch.chdir(ROOT)
    stdout, stderr, status = mypy_api.run(
        ["--strict", "--config-file", str(ROOT / "pyproject.toml"), str(case)]
    )
    assert status == 0, f"mypy --strict {case.name}:\n{stdout}\n{stderr}"


def test_reject_cases_are_marked_must_fail() -> None:
    """The rejection file really relies on ``# type: ignore[...]`` lines (not an empty file)."""
    text = (ROOT / "tests" / "typing" / "stage_slots_reject.py").read_text()
    assert text.count("# type: ignore[") >= 20


def test_markers_form_the_stage_lattice() -> None:
    assert issubclass(Run, Step) and issubclass(Step, Post)
    assert not issubclass(Post, Step) and not issubclass(Step, Run)


def test_nodes_are_rate_ops_at_runtime() -> None:
    """Typing only: ``isinstance`` against the bare generic class still works."""
    b, t = Param("b"), Time()
    for node in (Const(1.0), b, t, b + t, -t, BinOp("add", b, t), UnaryOp("neg", t)):
        assert isinstance(node, RateOps)
    assert isinstance(Compartments() + b, RateOps)


def test_nodes_keep_their_dataclass_shape() -> None:
    assert [f.name for f in dataclasses.fields(BinOp)] == ["op", "left", "right"]
    assert [f.name for f in dataclasses.fields(UnaryOp)] == ["op", "arg"]
    assert Time() == Time()
    assert BinOp("add", Const(1.0), Const(2.0)) == BinOp("add", Const(1.0), Const(2.0))
    assert hash(Const(1.0)) == hash(Const(1.0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        Const(1.0).value = 2.0  # type: ignore[misc]
