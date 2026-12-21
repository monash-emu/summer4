Implements Step 53 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44

## Deviations

1. **`tests/test_post_nodes.py`, one assertion.** `test_post_op_rejects_a_non_output_receiver_and_unknown_methods`
   asserted `OUTPUT_CALLS | {"array", "scalar", "with_values"} == POST_METHODS`. The plan adds three
   names to `POST_METHODS`, so equality cannot hold. The three names went into `POST_METHODS` only
   (not `OUTPUT_CALLS`, which another test of that file requires a parity case for, and whose size
   it pins at 10). The assertion now reads `... < POST_METHODS` and `POST_METHODS - OUTPUT_CALLS`
   equals the six names.
2. **`tests/test_output_set.py`, one test.** The step-38 test that a post-op on a step-stage
   receiver raises is now `test_a_post_op_on_a_run_stage_expression_names_the_constant`: only a
   run-stage receiver raises, naming "constant"; a step-stage receiver builds a `PostOp`.
3. **`CHANGELOG.md`.** Besides the new entry, one sentence in step 38's unreleased entry ("A post-op
   on an expression that is not post-stage raises `TypeError` naming its stage") is now false and
   was changed to "A post-op on a constant raises `TypeError`."
4. **`_arg_bytes` (`results/expr.py`).** `reduce_by(grouping)` and `between(date, ...)` need a stable
   digest of a `TimeGrouping` and of a `date` / `datetime64` argument, which `_arg_bytes` refused.
   It now encodes both (a grouping by its arrays, labels and rule, not by `hash()`, which varies by
   process).
5. **Test for `FlowMass("inf") - FlowMass("rec")`.** `Output` refuses to combine two per-edge outputs
   of different flows (their edge maps differ), so the test subtracts `.sum_by()` of each (the same
   as the `outputs.ref` form) and tests the save-spec `-` on two specs of one flow
   (`FlowMass("inf") - 0.25 * FlowMass("inf")`).
6. **`futureplans/output-expr-comparisons.md`** points at `futureplans/smooth-interpolators/`, which
   is not in this branch's tree yet (the plan names it).
7. **Guide notebook verification.** Nothing in `tests/` runs `docs/guide/*.ipynb`; they run only in the
   docs build. The new cells were executed as a script on the laptop and the numbers checked.
