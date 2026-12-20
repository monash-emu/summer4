"""The feature-branch gate: an integrate/ base needs tests and a plan, not a notebook."""

from __future__ import annotations

from scripts.check_feature_branch import check_changed_files

_SRC_TEST_PLAN = [
    "src/summer4/flows/stages.py",
    "tests/test_stage_lattice.py",
    "plans/stage-lattice.plan.md",
]
_NOTEBOOK_MISSING = (
    "src/summer4 changed but examples/notebooks/ did not. "
    "Add or update a runnable example notebook."
)


def test_missing_notebook_fails_against_main() -> None:
    errors, notes = check_changed_files(_SRC_TEST_PLAN, "main")
    assert errors == [_NOTEBOOK_MISSING]
    assert notes == []


def test_missing_notebook_passes_against_integrate_branch() -> None:
    errors, notes = check_changed_files(_SRC_TEST_PLAN, "origin/integrate/phase-m")
    assert errors == []
    assert notes == [
        "notebook not required: origin/integrate/phase-m is an integration branch; "
        "its PR into main carries the notebook"
    ]


def test_integrate_base_without_origin_prefix_is_exempt() -> None:
    errors, notes = check_changed_files(_SRC_TEST_PLAN, "integrate/phase-m")
    assert errors == []
    assert len(notes) == 1
    assert notes[0].startswith("notebook not required: integrate/phase-m is an integration branch")


def test_integrate_base_still_needs_tests_and_plan() -> None:
    errors, _notes = check_changed_files(["src/summer4/flows/stages.py"], "origin/integrate/x")
    assert errors == [
        "src/summer4 changed but tests/ did not. Add tests for the new behaviour.",
        "src/summer4 changed but no plan was added under plans/ "
        "(or .cursor/plans/). Copy the accepted plan onto the branch.",
    ]


def test_main_base_with_everything_present_has_no_errors() -> None:
    files = [*_SRC_TEST_PLAN, "examples/notebooks/27-unified-lazy-idiom.ipynb"]
    errors, notes = check_changed_files(files, "main")
    assert errors == []
    assert notes == []


def test_similar_branch_name_is_not_an_integration_base() -> None:
    errors, _notes = check_changed_files(_SRC_TEST_PLAN, "feat/integrate-notes")
    assert errors == [_NOTEBOOK_MISSING]
