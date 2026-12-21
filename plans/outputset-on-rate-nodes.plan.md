Implements Step 38 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44

## Collision grep (Do 2)

`grep -rnE '(Param\([^)]*\)|\.params?)\.[a-z_.]*\.(select|sum_by|rolling|cumsum|cumulative_integral|midpoint|integrate_intervals|integrate|at|at_times|array|scalar|with_values)\b' src tests examples docs --exclude-dir=_build`
matched nothing. The narrower `Param\([^)]*\)\.<name>` form matched nothing either, so no
spelling had to be switched to `["..."]`.

## What changed

- `results/expr.py`: `as_post` passes every plain value through as `PostValue` (no `as_rate`);
  `PostOp` is `eq=False`; `node_stage(node, cache)` classifies each node once and
  `eval_post(..., stages=)` keeps that cache beside the memo.
- `flows/rates.py`: the thirteen post-op methods on `RateOps` (`-> RateOps`, `TypeError` unless
  the receiver is post stage), `RateOps.__iter__` raising, `__array_priority__` moved from
  `OutputExpr`, `FieldRef.__getitem__`, `FlowRef.sum_by(..., side=None)`, `as_rate` taking a
  save spec, the single coercion helper `_post_operands` used by the dunders (through
  `_arith`), `_unary`, `_binary`, `clip` and `algebra._apply_mode`; `defer` always returns a
  `Defer` (`Callable[..., Defer]`).
- `flows/algebra.py`: the `"output_expr"` dispatch mode is gone.
- `results/plan.py`: `_OutputExprChain` is `_PostOpChain`; each method is `Saved(self).<method>`.
- `results/outputset.py`: `OutputSet` stores `RateOps`, lifts step-stage subtrees with an
  identity-preserving memo (`_lift`), walks with `rate_children`, evaluates with `eval_post`
  under one memo; `OutputExpr`, `_coerce`, `_binary`, `_Kind`, `_LEAF_TYPES` are deleted.
- Docs: `docs/dev/rate-expressions.md` (a paragraph), `CHANGELOG.md`, `CX30` set to `done` in
  `docs/evaluation/composability.md` (totals line recomputed with `composability-write`),
  `"OutputExpr"` added to `FORBIDDEN` in `tests/test_docs_idiom.py`.

## Existing-test assertions changed

| File | Test | Change and why |
|---|---|---|
| `tests/test_output_defer.py` | `test_array_return_without_an_output_argument_is_an_array_output` | The argument `OutputExpr(kind="param", param=Param("scale"))` is `Param("scale")` (named in the plan); value assertions kept. The `OutputExpr` import is dropped. |
| `tests/test_output_defer.py` | `test_direct_defer_node_still_rejects_an_output` renamed `test_direct_defer_node_takes_an_output_as_a_post_stage_argument` | It asserted `Defer(f, outputs.ref(...))` raises "as a flow rate". `outputs.ref(...)` is now a `RateOps`, and the plan says `Defer.__init__` accepts post-stage arguments, so it cannot raise. It now asserts the node's stage is `"post"`. Not named in the plan: **the orchestrator should confirm this change.** |
| `tests/test_save_expressions.py` | `test_a_parameter_only_output_raises` renamed `test_a_parameter_only_output_comes_back_in_arrays` | Named in the plan: the "is a constant" `ValueError` is gone; the value comes back in `Result.arrays` and `evaluate(result, None)` raises "was given params=None". |
| `tests/test_output_set.py` | `test_chain_on_a_spec_is_an_expression` | Node representation: `isinstance(expr, OutputExpr)`, `.kind`, `.method` become `isinstance(expr, PostOp)`, `.method`, `.arg == Saved(Compartments())`. |
| `tests/test_output_requests.py` | `test_compartments_request_is_select_then_sum` | `expr == <chain>` compared two `PostOp`s; `PostOp` is `eq=False` (roadmap item 5), so it compares `_rate_bytes` digests instead. Same claim, node-representation comparison. |
| `tests/test_post_nodes.py` | parity table and its tests | The `OutputExpr` side is gone: each row is now `(label, node, value computed with Output methods directly)`; the comparison also asserts Output-vs-array, and for an `Output` its `times`, `dims` and dtype (roadmap item 3). `test_run_stage_subtree_needs_params_only_when_it_reads_them` computes its expectation with `Output._combine`. `test_as_post_dispatch` pins the new `as_post` (`2.5` is a `PostValue`, `np.float32`, integer and boolean arrays pass through unchanged). `test_outputset_still_uses_the_moved_helpers` is `test_outputset_uses_the_expr_helpers`. |

No value assertion elsewhere was touched. No `Defer` keyword-order key (`name__2`) assertion
changed.

## New tests

`tests/test_output_set.py`: path escape and `__iter__`; post-op on a non-post expression names the
stage; a flow rate reading `outputs.ref` fails at compile; a reference combined with a JAX array,
`maximum`, `np.maximum`, `** 2`, an integer array, and `maximum(ref, 2.5)` with `params=None`; a
deferred function receives `int` and `bool`; one node under two names (and `shared + shared`) is
evaluated once; the lift keeps a shared step subtree one object; an unsupported node over a step
subtree raises naming it; `outputs["r0"] = Param("b") / Param("g")` is `3.0` and `jax.grad` is
`10.0`; `ref("")` raises; `Param * FlowMass` and `as_rate(save spec)`; `field_refs` on a
post-stage `defer`. `tests/test_post_nodes.py`: `PostOp` identity equality and hashing with an
array argument, the stage cache, operator coercion types, deferred plain values.

## Deviations

1. `test_direct_defer_node_still_rejects_an_output` had to change (above): the plan's
   "`Defer.__init__` accepts post-stage arguments" contradicts it.
2. `OutputSet._lift` and `OutputSet._leaves`/`_ref_list` keep a visited-by-identity set so a node
   shared many times is walked once. `_leaves` therefore lists a save spec at its first visit
   only; `_bindings` already de-duplicated, so the plan keys are unchanged.
3. `expr.node_stage(node, cache)` is a module-level function (the plan only says "a per-call stage
   cache in `eval_post`"), because `OutputSet.set` needs the same cache for lifting. `eval_post`
   gained an optional `stages=` argument.
4. `RateOps` carries `__array_priority__ = 1000` (it was on `OutputExpr`, to keep `ndarray * ref`
   off the object-array loop); numpy dispatch still goes through `__array_ufunc__`.
5. `Defer`'s docstring sentence "`Defer(f, outputs.ref(...))` still raises" is replaced by what is
   now true.
6. `src/summer4/results/__init__.py` and `src/summer4/__init__.py` named nothing that was deleted,
   so they are unchanged. `stages.py` and `compiled.py` are unchanged.
7. No `docs/` page other than `docs/evaluation/composability.md` and `docs/dev/roadmap.md` named
   `OutputExpr`; `docs/dev/rate-expressions.md` got a paragraph describing the one node set
   instead. No notebook needed an edit.

## Fix round 1

- `contains_post(expr)` added to `src/summer4/flows/stages.py`: an iterative, identity-seen walk over `rate_children` that is true when any node's `__rate_stage__` hook says `"post"`. `rate_stage` trusts the hook of `ForceOfInfection` (`"step"`) and `ReduceWeights` (`"run"`), so a post node under one slipped past the old `rate_stage(root) == "post"` check and failed at trace time. Used in `_reject_post_roots`, `eval_closed` (post branch), and the base-value and split-weight validators in `initial.py` (same messages, reported as post-stage). `rate_children` already descends through the `__rate_children__` hooks of `ForceOfInfection` and `ReduceWeights`, so it was not widened.
- `_post_operands` (`flows/rates.py`) now classifies operands with `node_stage` and one fresh cache per call, so a shared-node DAG (`y = y + y`) builds in linear time per step instead of exponential.
- Tests: `tests/test_stage_lattice.py` (post under FOI, post split proportion, `eval_closed`, initial population, 40-doubling DAG); `tests/test_post_nodes.py` (hook-call counting for `node_stage` and `eval_post`).
- Not fixed, still exponential on a shared DAG: the unmemoised `rate_stage` itself and its callers (`build_hoist_table`, compile paths), `_rate_bytes`.
