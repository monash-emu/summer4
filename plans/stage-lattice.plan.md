Implements Step 36 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44

Deviations:

- Mapping weights: the weight message in `_validate_weights` keeps the trait name, as
  `Split on 'x': weight for 'y' must be run-stage, got post-stage.`. The plan's template
  ("weights RateOps must be run-stage, got {stage}-stage.") would drop the trait, which the
  existing message names. The sequence-weights message uses the plan's template exactly.
- `check_feature_branch.py`: the decision is a new function `check_changed_files(files, base)`
  returning `(errors, notes)`, so the tests can pass a changed-file list. `main()` only prints
  and returns the exit code. The skipped-notebook note is printed to stdout.
- Tests for `check_feature_branch` are in a new `tests/test_check_feature_branch.py`, because
  no test of that name existed. `tests/test_branch_workflow.py` is unchanged; it still tests
  `_under` and the plan copy.
- `docs/dev/run-stages.md`: besides the post row the plan asks for, the rows for `BinOp`,
  `Interp`, `GaussianPulse` and `Defer` now say "largest stage" (the join), because they
  describe behaviour that changed.
- `AGENTS.md`: one sentence added to § *Feature acceptance bar*, as the plan asks.
- `compile` checks flow rates, adjustment values, `Transform` arguments and split roots once,
  straight after the topological sort and before fusion, so the error does not depend on
  `hoist`. The plan's `roots_of` text names only the set, not the place.
- `eval_closed` raises for `"post"` before the existing step-stage check, with a separate
  message; the existing step-stage message is unchanged.
