<!--
Accepted 2026-12-21. Historical record once merged: do not edit. Corrections go in the
roadmap's "Corrections to committed plans" table; position lives in docs/dev/roadmap.md.
-->

# Phase M, revised: one node set, against the code as it is on 2026-12-21

This plan replaces `plans/unified-lazy-idiom.plan.md` §§ *Step 36* to *Step 44* for the steps
that have not landed: 36, 37, 38, 42, 43 and 44. It adds two steps, 53 and 54, and it absorbs
what was left of step 39. Steps 40, 41 and 45 are done and are not touched.

## Why a revision

The original plan was written on 2026-10-14. Since then:

- **Steps 40 and 41 landed first** (`plans/save-expressions.plan.md`, PR #83), on today's
  `OutputExpr`, and brought most of step 39 with them: the per-call memo, `Item`, `field_refs`,
  `Params()` and `StateArray()`.
- **Every old door was deleted outright**, with no deprecation cycle: `derived_fn`,
  `derived_refs`, `SaveFn`, `ComputedValue`, the `params_are_static` keyword and the
  InitialPopulation callables (step 48). Nothing in this plan emits a `DeprecationWarning`.
- **`OutputExpr` grew.** The original text names post-ops `sum_over`, `total` and `cumulative`.
  The code has ten: `select`, `sum_by`, `rolling`, `cumsum`, `cumulative_integral`, `midpoint`,
  `integrate_intervals`, `integrate`, `at`, `at_times` (`_CALLS` in
  `src/summer4/results/outputset.py`). It also has kinds the original never saw: `array`,
  `scalar`, `with_values`, and a `SavedExpr` leaf made by lifting a step-stage rate expression.
  `OutputSet` gained `set(keep=)`, `subset`, the request methods (`compartments`, `flow`,
  `aggregate`, `cumulative_integral`, `cumsum`, `function`, `fan_out`) and `evaluate(names=)`.
- **Every line number in the original is stale.** This plan names symbols, never lines.

A review on 2026-12-21 probed the idiom on `main` and found these holes on the output side.
The step that closes each one is named.

| # | Hole on `main` today | Closed by |
|---|---|---|
| G1 | Two expression languages (`RateOps`, `OutputExpr`); `defer` returns `Any` | 38 |
| G2 | `(Param("b") * Time()).cumulative_integral()` raises `AttributeError` | 53 |
| G3 | `2 * FlowMass("inf")` and `np.exp(FlowMass("inf"))` raise | 53 |
| G4 | `outputs["r0"] = Param("b") / Param("g")` is refused as "a constant" | 38, 54 |
| G5 | `between`, `reduce_by` and `resample` exist on `Output` but not lazily | 53 |
| G6 | No multi-output post-solve `defer`: `field_refs` rejects an output expression | 53 |
| G7 | A node shared by two outputs is evaluated twice after the solve | 37 |
| G8 | Stage is a runtime property only | 43 |
| G9 | A custom FOI `kind` cannot take parameters | 42 |

**Left out on purpose**, each with a `futureplans/` note written by step 53:

- comparisons and `np.where` on expressions (waits for the smooth-interpolators design,
  `futureplans/smooth-interpolators/`);
- `np.sum` / `np.cumsum` and other array functions on output expressions;
- a lazy maximum or peak (`futureplans/output-peak-reduction.md` already covers it);
- a saved expression grouped by more than one property, or per compartment or per edge.

## User decisions (2026-12-21)

- Frugal implementers (haiku and sonnet workers), with the effort spent on this spec and on
  review.
- Everything runs on the laptop. Nothing runs on the Mac mini: no tests, no probes, no docs
  builds.
- **One notebook gate for the phase.** Steps do not each wait for a notebook sign-off. Each
  step's PR merges into `integrate/phase-m` once its checker passes and its tests are green.
  The user signs off `examples/notebooks/27-unified-lazy-idiom.ipynb` once, on the PR from
  `integrate/phase-m` into `main` that step 44 opens.
- Parameter-only outputs are allowed (G4). Save-spec operators, the three missing post-ops and
  the multi-output `defer` are in scope. The four items under *Left out on purpose* are not.

## How the steps run

`docs/dev/roadmap.md` § *Running a step with tiered workers* applies, with these changes:

- **Branches.** `integrate/phase-m` is cut from `main` when step 36 starts. Every step in this
  plan is cut from `integrate/phase-m` and merges back into it.
- **Where things run.** The laptop checkout is `~/dev/EMU/summer4-main` (`ssh laptop`). The
  orchestrator pushes the step branch, then runs every pixi command there:
  `ssh laptop 'cd ~/dev/EMU/summer4-main && git fetch -q && git checkout -q <branch> && git pull -q --ff-only && PATH=$HOME/.pixi/bin:$HOME/.devq/bin:$PATH devq build -- pixi run <task>'`.
  If the laptop does not answer, the work waits. A worker that needs to run a test asks the
  orchestrator's brief for the same command; workers never run Python on the mini.
- **Checks per step.** The worker runs only the test files its step names, plus `ruff check`
  and `ruff format --check` on the files it changed. The orchestrator runs `pixi run lint`
  and `pixi run test` once per step, and the light checks (`check-branch`, `roadmap`,
  `composability`, `coverage`). `pixi run test-all` and `pixi run -e docs docs-strict` run
  only after steps 38, 43 and 44.
- **Review.** One read-only checker per step, one tier above the worker. Steps 38 and 43 get
  a second read-only review by the top-tier model before they merge.
- **Budgets.** A worker stops at about 150 tool calls and reports what is left; the
  orchestrator then splits the rest. Workers pipe test output through `tail` and read files
  with offsets.
- **No notebook sections per step.** Notebook 27 is written whole in step 44. Steps 36 to 54
  ship tests only. `check-branch` (run by CI on every PR) wants a notebook on a feature branch
  that changes `src/`; step 36 teaches it that a PR whose base is an `integrate/` branch needs
  tests and a plan but no notebook, because the integration branch's own PR into `main`
  carries it.

Landing order: `36 → 37 → 38 → 53 → 54 → 42 → 43 → 44`. Step 28 is independent of all of them
(it uses only `OutputSet`'s public surface) and may land before, between or after.

## Target design

One expression type, `RateOps`, with three stages ordered `run < step < post`:

| Stage | Reads | Leaves |
|---|---|---|
| run | parameters, constants | `Const`, `ArrayConst`, `FieldRef`, `Params` |
| step | time, state, flows | `Time`, `FlowRef`, `Reduce`, `Capture`, `StateArray` |
| post | solved outputs | `Saved`, `OutputRef`, `PostOp`, `PostValue` |

An interior node (`BinOp`, `UnaryOp`, `Defer`, `Item`, `Interp`, …) has the largest stage of
its children. A slot accepts everything at or below its stage: a flow rate takes run and step;
an initial population and a likelihood scale take run; an `OutputSet` entry takes all three.

`OutputSet` stores `RateOps`. When a value is assigned, each largest step-stage subtree is
replaced by `Saved(SavedExpr(subtree))`, which the solve saves; what remains is evaluated after
the solve by `eval_post`.

---

## Step 36 — `feat/stage-lattice` · Worker haiku · Checker sonnet

**Summary.** Stages become an ordered lattice with one `join_stages` helper, and a `"post"`
stage is accepted by the stage machinery and rejected wherever a rate, an initial population or
`eval_closed` takes an expression. No post node exists yet, so nothing a user can write changes.

**Files.** `src/summer4/flows/stages.py`, `rates.py`, `compiled.py`, `initial.py`,
`src/summer4/flows/__init__.py`; `scripts/check_feature_branch.py`; `docs/dev/run-stages.md`,
`AGENTS.md` (the one sentence on the feature acceptance bar); new `tests/test_stage_lattice.py`;
`tests/test_check_feature_branch.py` if it exists, else a new one; new
`plans/stage-lattice.plan.md`.

**Do.**
1. In `stages.py`: `Stage = Literal["run", "step", "post"]`; `_STAGE_ORDER = {"run": 0,
   "step": 1, "post": 2}`; `def join_stages(*stages: Stage) -> Stage`, the largest, `"run"`
   for no arguments. Export `join_stages` from `summer4.flows`.
2. `rate_stage`: the interior-node branch (`BinOp`, `UnaryOp`, `Interp`, `GaussianPulse`,
   `TableInterp`, `Lookup`, `Item`) returns `join_stages(*(rate_stage(c) for c in
   rate_children(expr)))`. The `__rate_stage__` hook's validation accepts `"post"` and its
   error message lists all three. The default for a node with no hook stays `"step"`.
3. `Defer.__rate_stage__` (`rates.py`) returns the join of its arguments' stages.
4. Leave every `== "run"` hoist condition in `build_hoist_table` as it is: a post node is
   never slotted because it is never run stage.
5. Rejections, each with the stage named in the message:
   - `FlowModel.compile`: straight after the flows are topologically sorted, and whether or
     not `hoist` is on, loop over the flows by name and check each one's rate, each
     `Multiply` / `Overwrite` value, each `Transform` argument and each split root (the same
     set `roots_of` gathers, but per flow so the name is known; `roots_of` itself runs only
     under `hoist=True` and carries no names). A root of stage `"post"` raises
     `ValueError("Flow <name>: a rate cannot read a post-solve output. Outputs exist only
     after the solve; assign this expression to an OutputSet instead.")`.
   - `eval_closed`: keep its check `!= "run"`; when the stage is `"post"` the message says
     "depends on a post-solve output" instead of "time, compartment state, or another flow".
   - `initial.py`: `_validate_base_value`'s message becomes
     `f"Base value rate expression must be run-stage, got {stage}-stage {value!r}."`, and both
     `_validate_weights` messages become
     `f"Split on {prop.name!r}: weights RateOps must be run-stage, got {stage}-stage."`,
     with `stage = rate_stage(...)`.
6. `docs/dev/run-stages.md`: the stage table gains the post row, marked "no node has this
   stage until step 37".
7. `scripts/check_feature_branch.py`: when `--base`, with any leading `origin/` removed,
   starts with `integrate/`, the notebook requirement is skipped and the script prints
   "notebook not required: <base> is an integration branch; its PR into main carries the
   notebook". The tests and plan requirements are unchanged. Add one sentence saying so to
   `AGENTS.md` § *Feature acceptance bar*.

**Tests** (`tests/test_stage_lattice.py`), using a test-only node `class _Post(RateOps)` with
`__rate_stage__` returning `"post"` and a `__rate_bytes__`:
- `join_stages()` is `"run"`; `join_stages("run", "step")` is `"step"`; any join with `"post"`
  is `"post"`;
- `rate_stage` of `_Post() + Param("a")`, `exp(_Post())`, `defer(f)(_Post(), Time())` and
  `Item(_Post(), "x")` is `"post"`;
- `compile` of a model whose flow rate is `Param("b") * _Post()` raises with "post-solve
  output" in the message; so does an adjustment `Multiply(_Post())`;
- `eval_closed(_Post(), {})` raises with "post-solve output";
- an initial population base value `_Post()` raises naming "post";
- `build_hoist_table([_Post() * (Param("a") * Param("b"))])` slots exactly the parameter
  product;
- a `__rate_stage__` returning `"never"` raises `TypeError`;
- `check_feature_branch`: with a changed `src/summer4` file, a test and a plan but no
  notebook, the check fails for `--base main` and passes for `--base origin/integrate/x`
  (test the decision function directly, with the changed-file list passed in; refactor
  `main()` just enough to allow that).

**Sanity check.**
- `grep -n '"step" if\|else "run"' src/summer4/flows/stages.py src/summer4/flows/rates.py`
  finds no binary stage join.
- `tests/test_stages.py` and every `hoist=False` equivalence test are unchanged and green.
- No file outside *Files* changed.

## Step 37 — `feat/post-stage-nodes` · Worker sonnet · Checker opus

**Summary.** Post-solve quantities become `RateOps` nodes, with an evaluator `eval_post` that
gives the same values as `OutputSet.evaluate` does today. `OutputSet` is not switched yet.

**Files.** New `src/summer4/results/expr.py`; `src/summer4/results/outputset.py` (only to
move `_apply_deferred` and `_is_numeric` into `expr.py` and import them back, and to import
`OUTPUT_CALLS`); new `tests/test_post_nodes.py`; new `plans/post-stage-nodes.plan.md`.

**Do.**
1. `results/expr.py` defines, each a frozen slotted dataclass subclassing `RateOps` with
   `__rate_stage__` returning `"post"`, `__rate_children__` and a total `__rate_bytes__`:
   - `Saved(quantity: Quantity)`: a save spec as a leaf. Bytes: `b"saved"` + the spec's
     digest (`_quantity_bytes` in `plan.py`; move or expose it if it is private to another
     module, and say so in the step plan).
   - `OutputRef(name: str)`: another named output. Bytes: `b"oref" + name`.
   - `PostOp(method: str, arg: RateOps, args: tuple[Any, ...] = (), kwargs: tuple[tuple[str,
     Any], ...] = ())`. `method` must be in `POST_METHODS`. Children: `arg`, then every
     `RateOps` in `args` and in the `kwargs` values, in order. Bytes: `b"post"` + method +
     `_rate_bytes(arg)` + each argument encoded by type: a `RateOps` by `_rate_bytes`; `int`,
     `float`, `str`, `bool`, `None` by `repr`; a `StrEnum` by its value; a `Property` by name
     and traits; a `Selector` by `_selector_bytes`; an `ndarray` by dtype, shape and bytes.
     Any other type raises `TypeError` naming it.
   - `PostValue(value: Any)`: a value passed through verbatim: a JAX array (including a
     tracer under `jit`), or an `int` or `bool` (which `as_rate` would turn into a float).
     `eq=False`. Bytes: dtype, shape and bytes for
     a concrete array; `TypeError("a traced array has no digest")` for a tracer.
2. Two frozensets in `expr.py`: `OUTPUT_CALLS`, today's ten `_CALLS` names, and
   `POST_METHODS = OUTPUT_CALLS | {"array", "scalar", "with_values"}`. In `outputset.py`,
   `_CALLS = OUTPUT_CALLS` (keep the name; `OutputExpr` uses it until step 38). Move
   `_is_numeric` and `_apply_deferred` (renamed `apply_deferred`) into `expr.py` and import
   them back into `outputset.py`, so `expr.py` never imports `outputset`.
3. `as_post(value) -> RateOps`, in this order: a `RateOps` is returned as is; a save spec
   (`Compartments`, `FlowMass`, `SavedExpr`, `GroupedOutput`) becomes `Saved`; a `bool`,
   `int`, `np.bool_` or `np.integer` becomes `PostValue` (so a deferred function receives it
   unchanged, as it does today); a value `as_rate` accepts goes through `as_rate`; anything
   else `_is_numeric` accepts becomes `PostValue`; otherwise `TypeError` with today's
   `_coerce` message.
4. `eval_post(expr, *, result, params, key_for, computed, memo)`:
   - `memo: dict[int, tuple[RateOps, Any]]`, keyed by `id(node)`, a hit requiring
     `memo[id][0] is node`, exactly as `_eval_rate`'s memo does. One memo per
     `OutputSet.evaluate` call (closes G7).
   - `Saved` → `result[key_for(quantity)]`, with today's "Solved result has no leaf" error;
   - `OutputRef` → `computed[name]`, with today's "is not evaluated yet" error;
   - `PostValue` → its value;
   - a subtree whose `rate_stage` is `"run"` → `eval_closed(subtree, params)`. Check this
     before dispatching on the node type. When `params` is `None`: if the subtree reads a
     parameter (`_field_paths(subtree)` is non-empty, or it contains a `Params` node) raise
     today's "was given params=None" error; otherwise evaluate it with `None` (a constant such
     as the `2.5` in `maximum(ref, 2.5)` needs no parameters, and must keep working with
     `evaluate(result)`);
   - a subtree whose `rate_stage` is `"step"` → `TypeError`: it should have been lifted
     (step 38 does the lifting; here it is an internal error naming the node);
   - `UnaryOp` / `BinOp` with a post child → `Output._map_unary` / `Output._combine` when an
     operand is an `Output`, else `apply_unary` / `apply_binary` (as `eval_node` does today);
   - `PostOp`: evaluate `arg` and every `RateOps` argument; `array`, `scalar` and
     `with_values` need an `Output` receiver (today's messages); the rest call
     `getattr(child, method)(*args, **kwargs)`, and raise today's "applies to an Output"
     error for a non-`Output` receiver;
   - `Defer` with a post child → evaluate every argument, then `apply_deferred` (move
     `_apply_deferred` here from `outputset.py` and re-import it there);
   - `Item` with a post child → `getattr` for a str key on a non-mapping, else `[key]`;
   - any other node → `TypeError` naming its class.
5. Do **not** register these nodes with `register_rate_eval`: step 36 already rejects them in
   rates.

**Tests** (`tests/test_post_nodes.py`): a parity table. For each `OutputExpr` kind (`leaf`,
`ref`, `const`, `param`, `unary`, `binary`, `call` for each of the ten methods, `defer` with
positional and keyword arguments, `array`, `scalar`, `with_values`), build the expression both
ways on one solved `Result` and assert `eval_post` equals `OutputSet.evaluate`, plain and under
`jax.jit`. Also: a node object used twice is evaluated once (count calls of a deferred
function); a tracer `PostValue` evaluates but its `__rate_bytes__` raises; `PostOp("nope", …)`
raises; `import summer4.results.expr` works first in a fresh interpreter (a subprocess test).

**Sanity check.**
- `outputset.py`'s behaviour is unchanged: `tests/test_output_set.py`, `test_output_defer.py`,
  `test_output_expr_dispatch.py`, `test_output_requests.py`, `test_save_expressions.py` and
  `test_time_free_outputs.py` are untouched and green.
- The parity table has a row for every kind in `outputset._Kind`.

## Step 38 — `feat/outputset-on-rate-nodes` · Worker sonnet · Checker opus · Top-tier review · Closes CX30

**Summary.** `OutputSet` stores `RateOps` and evaluates with `eval_post`; `OutputExpr` and
`_coerce` are deleted. This is a refactor: every spelling that works on `main` keeps working
with the same values. The new spellings are step 53, except three that fall out of the one
node set and are accepted here: a parameter-only output (G4; today reachable only through an
explicit `OutputExpr(kind="param")`), `Param("b") * FlowMass("inf")` (because `as_rate` takes a
save spec), and `field_refs` on a post-stage `defer`.

**Files.** `src/summer4/flows/rates.py`, `algebra.py`; `src/summer4/results/outputset.py`,
`plan.py`, `expr.py`, `__init__.py`; `src/summer4/__init__.py`; `docs/dev/rate-expressions.md`
and any docs page naming `OutputExpr`; `tests/test_output_set.py` and
`tests/test_output_defer.py` (named assertions only); `tests/test_save_expressions.py` (one
named test); `tests/test_post_nodes.py`; `tests/test_docs_idiom.py`; `CHANGELOG.md`;
`docs/evaluation/composability.md`; new `plans/outputset-on-rate-nodes.plan.md`.

**Do.**
1. **Post-op methods on `RateOps`**: the thirteen `POST_METHODS`, with the parameters
   `OutputExpr` has today, each annotated `-> RateOps` (not `-> PostOp`: `FlowRef.sum_by`
   overrides one of them and mypy must accept the override). Each returns a `PostOp` (lazy
   import of `results.expr`). Each
   raises `TypeError` when `rate_stage(self)` is not `"post"`: "`rolling()` applies to an
   output. This expression is <stage> stage; assign it to an OutputSet and call
   `outputs.ref(name).rolling(...)`." (Step 53 relaxes this for step-stage receivers.)
   `FlowRef.sum_by` keeps its rate-level meaning. Its signature becomes
   `(self, *props, side: Any = None) -> FlowRef`, raising `TypeError` if `side` is given, so
   it is a compatible override.
2. **Parameter paths.** The thirteen names are now methods, so `Param("x").at` is a bound
   method, not a path. Add `FieldRef.__getitem__(self, name: str | int) -> FieldRef` (a str
   extends the path; an `int` raises `TypeError` at run time; the wider annotation keeps it a
   compatible override of step 53's `RateOps.__getitem__`) as the escape: `Param("x")["at"]`. Add `RateOps.__iter__` raising
   `TypeError`, so nothing can loop on `__getitem__`. Run this grep and record the result in
   the step plan; fix any hit by switching it to `[...]`:
   `grep -rnE '(Param\([^)]*\)|\.params?)\.[a-z_.]*\.(select|sum_by|rolling|cumsum|cumulative_integral|midpoint|integrate_intervals|integrate|at|at_times|array|scalar|with_values)\b' src tests examples docs --exclude-dir=_build`.
3. **Save specs.** Rename `_OutputExprChain` to `_PostOpChain`; each method returns
   `Saved(self).<method>(...)`. `as_rate` accepts a save spec and returns `Saved(spec)`.
4. **`OutputSet`.**
   - `ref(name)` returns `OutputRef(name)`; `__getitem__` returns the stored `RateOps`.
   - `set(name, value, keep=)`: `value` is a save spec (→ `Saved`) or a `RateOps`.
     - stage run: stored as it is (G4). `evaluate` returns its value in `Result.arrays`, as it
       already does for any non-`Output` value. The "is a constant" `ValueError` is deleted;
     - stage step: stored as `Saved(SavedExpr(value))`;
     - stage post: stored after **lifting**: rebuild the tree, replacing each largest
       step-stage subtree by `Saved(SavedExpr(subtree))`. The rebuild passes through `BinOp`,
       `UnaryOp`, `PostOp`, `Defer` and `Item` only. A step-stage subtree under any other
       node type that also has a post descendant raises `TypeError` naming that node type.
       A `PostOp`'s `args` and `kwargs` are rebuilt too (`with_values(<step expression>)`).
       **Identity is preserved:** a node with nothing lifted beneath it is returned as the
       same object, and the `OutputSet` keeps one lift memo (`id(original)` → `(original,
       rebuilt)`) across all `set` calls, so a node shared by two outputs is still one object
       after lifting and `eval_post`'s memo evaluates it once.
     - any other value: today's `TypeError`.
   - `_leaves` and `_ref_list` walk with `rate_children` (collecting `Saved.quantity` and
     `OutputRef.name`).
   - `evaluate` calls `eval_post` with one memo; the wrapping of non-`Output` values into
     `Result.arrays` is unchanged.
   - The request methods build the same expressions with the new nodes; their docstrings'
     "Stands for" blocks stay true.
5. **Remove the bridges.**
   - `defer`'s wrapper always returns `Defer(fn, *args, name=name, **kwargs)`, coercing each
     argument with `as_post` when any argument is post-stage or a save spec, and is annotated
     `Callable[..., Defer]`. `Defer.__init__` therefore accepts post-stage arguments.
   - `algebra.py` drops the `"output_expr"` dispatch mode; `RateOps`'s dunders and
     `__array_ufunc__` drop `_is_output_expr`.
   - **One coercion rule replaces the `OutputExpr` branches**, in all five places that had
     one: the `RateOps` dunders, `_unary`, `_binary` and `clip` in `rates.py`, and the
     `"symbolic"` branch of `_apply_mode` in `algebra.py`. The rule: *if any operand is a
     post-stage `RateOps` or a save spec, build the node with `as_post` on every operand, and
     do this before the `_is_value` / `operands_are_mixed` test.* Otherwise behave as today.
     Write it once as a helper (`_post_operands(*operands) -> tuple[RateOps, ...] | None` in
     `rates.py`, lazy-importing `results.expr`) and call it from all five. This is what keeps
     `outputs.ref("x") * jax_array`, `maximum(ref, ndarray)`, `np.maximum(ref, jax_array)` and
     `clip(ref, 1.0, 3.0)` working.
   - `Defer` sorts its keyword arguments, where `OutputExpr` kept call order. The order in
     which `_leaves` meets save specs can therefore change for a `defer` with keyword
     arguments, and with it which duplicate gets a `name__2` save key. Accept this; if a test
     asserts such a key, list it among the changed assertions.
   - Delete `OutputExpr`, `_coerce`, `_binary`, `_Kind` and `_is_output_expr`.
6. **Docs.** Replace every `OutputExpr` mention under `docs/` (not `docs/releases.md` or
   `CHANGELOG.md`) with the new description; add `"OutputExpr"` to `FORBIDDEN` in
   `tests/test_docs_idiom.py`. `CHANGELOG.md` gets an entry: `OutputExpr` is gone,
   `outputs.ref(...)` returns a rate-expression node, `Param("x").at` style nested paths that
   collide with a post-op name are written `Param("x")["at"]`.
7. `CHANGELOG.md` also says: a parameter-only expression can be assigned as an output and
   comes back as an array.
8. Set `CX30` to `done` in `docs/evaluation/composability.md` and run
   `pixi run composability-write`.

**Tests.**
- Unchanged and green, **value assertions untouched**: `tests/test_output_set.py`,
  `test_output_defer.py`, `test_output_expr_dispatch.py`, `test_output_requests.py`,
  `test_save_expressions.py`, `test_time_free_outputs.py`, `test_bayesian_output_targets.py`,
  `test_flow_outputs.py`, and every calibration test.
- The only assertions that may be rewritten are those that inspect the node representation
  (`isinstance(..., OutputExpr)`, `.kind`, `.method`, `.kids`), plus these two named tests.
  List each change in the step plan.
  - `tests/test_output_defer.py`: drop the `OutputExpr` import; the test that builds
    `defer(constant_array)(OutputExpr(kind="param", param=Param("scale")))` builds
    `defer(constant_array)(Param("scale"))` instead and keeps its value assertions.
  - `tests/test_save_expressions.py`: the test asserting the "is a constant" `ValueError`
    for `outputs[name] = Param("x")` becomes a test that the value comes back in
    `Result.arrays`, and that `evaluate` without parameters raises "was given params=None".
- `tests/test_post_nodes.py`: the parity table loses its `OutputExpr` side (there is nothing
  left to compare with); keep each row as a value test against numbers computed with `Output`
  methods directly.
- New, in `tests/test_output_set.py`: `Param("x")["at"]` is `FieldRef(("x", "at"))`;
  `list(Param("a"))` raises `TypeError`; `Time().rolling(7)` raises `TypeError` naming the
  stage; a flow whose rate is `Param("b") * outputs.ref("inc")` fails at `compile` with step
  36's message; `outputs.ref("x") * jnp.ones(3)`, `maximum(outputs.ref("x"), np.ones(3))` and
  `np.maximum(outputs.ref("x"), jnp.ones(3))` evaluate; `maximum(outputs.ref("x"), 2.5)`
  evaluates with `params=None`; a deferred function given `3` and `True` receives an `int`
  and a `bool`; one node object assigned under two names is evaluated once;
  `outputs["r0"] = Param("b") / Param("g")` gives `3.0` and differentiates under `jax.grad`.

**Sanity check.**
- `grep -rnw OutputExpr src tests examples docs --exclude-dir=_build` matches only
  `CHANGELOG.md`, `docs/releases.md`, `docs/dev/roadmap.md`, `docs/evaluation/composability.md`
  and the `FORBIDDEN` list.
- `git diff <base>...HEAD -- tests/` changes only the assertions the step plan lists, plus
  additions.
- `mypy src/summer4` is green with no new `# type: ignore`.
- No notebook under `examples/notebooks/` or `docs/` needed an edit. If one did, the step plan
  says which spelling broke and why that was unavoidable.

## Step 53 — `feat/post-solve-vocabulary` · Worker sonnet · Checker opus

**Summary.** The spellings a modeller would expect from one idiom start working: post-ops on
any time-dependent expression, operators on save specs, three more post-ops, and a `defer` that
returns several outputs. Closes holes G2, G3, G5 and G6 and what was left of step 39.

**Files.** `src/summer4/flows/rates.py`; `src/summer4/results/expr.py`, `outputset.py`,
`plan.py`; `docs/guide/04-derived-outputs.ipynb`; new `tests/test_post_vocabulary.py`; new `futureplans/` notes (below);
new `plans/post-solve-vocabulary.plan.md`.

**Do.**
1. **Post-ops on step-stage receivers (G2).** A post-op method raises only when the receiver
   is run stage ("a constant has no time axis"). On a step-stage receiver it builds the
   `PostOp` as usual; step 38's lifting saves the receiver when the expression is assigned.
   `(Param("b") * Time()).cumulative_integral()` and `Reduce(where=I).rolling(7)` work.
2. **Operators on save specs (G3).** `_PostOpChain` gains the arithmetic dunders, `__neg__`,
   `__abs__`, `__array_ufunc__` and `__array_function__`, each delegating to `Saved(self)`,
   and `__array_priority__ = 1000`. `2 * FlowMass("inf")`, `FlowMass("inf") / Compartments()`
   and `np.exp(FlowMass("inf"))` build post nodes.
3. **Three post-ops (G5).** Add `between(t0, t1)`, `reduce_by(grouping, how=ReduceHow.SUM)`
   and `resample(rule, how=ReduceHow.SUM)` to `POST_METHODS`, to `RateOps` and to
   `_PostOpChain`, with `Output`'s signatures. A test asserts that every `POST_METHODS` name is
   a method of `RateOps`, of `_PostOpChain` and of `Output`.
4. **Several outputs from one `defer` (G6, and step 39's remainder).**
   - `RateOps.__getitem__(self, key: str | int) -> RateOps`, returning an `Item` (`FieldRef`
     keeps its own path `__getitem__` from step 38, which is a compatible override).
   - `apply_deferred`: when the function returns a `tuple` (including a `NamedTuple`) or a
     `Mapping`, the return contract is applied to each field separately and a value of the
     same container type is returned.
   - `field_refs(defer(f)(outputs.ref("inc")), Schema)` then gives one node per field, and
     the memo from step 37 runs `f` once.
   - `OutputSet.evaluate`: a named output that evaluates to a tuple or mapping raises
     `TypeError`: "name one field, for example `field_refs(expr, Schema).x`".
5. **Notes for what is left out.** Write `futureplans/output-expr-comparisons.md` (comparisons
   and `np.where`; points at the smooth-interpolators design),
   `futureplans/output-expr-array-functions.md` (`np.sum`, `np.cumsum`) and
   `futureplans/saved-expr-multi-property.md`, each in the `futureplans/README.md` format.
6. **Guide.** `docs/guide/04-derived-outputs.ipynb` gains one short section showing G2, G4
   and G6 in the unified idiom.

**Tests** (`tests/test_post_vocabulary.py`), each against hand-computed numbers on the
six-compartment SIR in `tests/test_save_expressions.py`, with Euler and under `jit` for one
case each:
- `(Param("b") * exp(-0.1 * Time())).cumulative_integral()` equals the trapezoid of the saved
  series; `Param("b").rolling(3)` raises naming "constant";
- `2 * FlowMass("inf")`, `FlowMass("inf") - FlowMass("rec")` (summed) and
  `np.exp(FlowMass("inf")).sum_by()` equal the same built from `outputs.ref`;
- `outputs.ref("inc").between(1, 3)`, `.reduce_by(...)` and `.resample(...)` equal the
  `Output` methods on the evaluated output;
- a deferred function returning `Two(a, b)` gives two outputs through `field_refs`, and is
  called once;
- naming the whole tuple raises the `TypeError` above.

**Sanity check.**
- Every test file step 38 left green is still unchanged and green.
- The three `futureplans/` notes exist and `futureplans/README.md` lists them.
- `tests/test_docs_idiom.py` passes.

## Step 54 — `feat/posterior-runs-non-series` · Worker sonnet · Checker opus

**Summary.** `posterior_runs` keeps outputs that are not one time series: a time-free output
(`ref.integrate()`, `ref.at(t)`), and an array-valued one (`ref.array()`, `ref.scalar()`, and
from step 53 a parameter-only output such as R0). Closes
`futureplans/posterior-runs-non-series-outputs.md`, so G4 reaches the posterior.

**Files.** `src/summer4/epi/calibration/posterior_runs.py`; `src/summer4/epi/calibration/model.py`
only if its scoring path needs it; `tests/test_posterior_runs_non_series.py` (new);
`futureplans/posterior-runs-non-series-outputs.md` and `futureplans/README.md`;
`docs/evaluation/composability.md` if a row moves; new
`plans/posterior-runs-non-series.plan.md`.

**Do.**
1. Read the futureplans note first; its *Done looks like* is the contract.
2. In `_run_scenario_draws`, classify each kept output name once, from one un-vmapped
   evaluation at the first draw: **series** (an `Output` with `time` in `dims`) or **other**
   (an `Output` without `time`, or an array in `Result.arrays`). A series that `_series_1d`
   rejects (a `(time, k)` output with `k > 1`) still raises its existing error: it is not
   silently moved to the other store. Series keep the existing
   `(draw, output, time)` block, byte for byte. Others are returned from the vmapped function
   as a second pytree, a dict `name -> array`, and stacked to `(draw, ...)`.
3. `PosteriorRuns` (frozen, slotted; `draws` has no default, so new fields go after it with
   defaults) gains `arrays: dict[str, dict[str, np.ndarray]]` (scenario → name → `(n, ...)`,
   `field(default_factory=dict)`) and `array_names: tuple[str, ...] = ()`. `output_names`
   keeps listing series only. `samples(scenario, name)`
   returns from either store. `quantiles` and the other summaries keep operating on series
   only; a new `array_quantiles(q=...)` returns a frame indexed by `q` with one column per
   scalar array output (and raises for a non-scalar one, naming it).

**Tests.** On the calibration fixture the existing `posterior_runs` tests use:
- a `BayesianModel(outputs=)` holding a series, `ref.integrate()` and
  `outputs["r0"] = Param(...) / Param(...)` runs; `runs.samples(s, "r0")` has shape `(n,)` and
  equals the ratio of the draws; the integral's samples equal the trapezoid of each draw's
  series;
- the series block is identical to the block from the same model without the two extra
  outputs;
- `array_quantiles` gives the NumPy quantiles of `r0`.

**Sanity check.**
- Every existing `posterior_runs` test is unchanged and green.
- The futureplans note is marked done as `futureplans/README.md` prescribes.

## Step 42 — `feat/callable-doors` · Worker haiku · Checker sonnet · Closes CX11 CX33

**Summary.** A custom force-of-infection shape can learn parameters:
`ForceOfInfection(kind=custom_kind(fn, Param("k")))`. The bare-callable `kind` is deleted. The
InitialPopulation half of the original step is already done (step 48 removed those callables),
so `CX33` only needs its row moved.

**Files.** `src/summer4/epi/infection.py`, `src/summer4/epi/__init__.py`;
`tests/test_epi_custom_kind.py` (new) and the existing tests that pass a bare callable `kind`;
`tests/test_docs_idiom.py` (one regex);
`docs/roadmap.md`; `docs/evaluation/composability.md`; new `plans/callable-doors.plan.md`.

**Do.**
1. `@dataclass(frozen=True, init=False) class custom_kind` in `infection.py`, with fields
   `fn: Callable[..., Any]` and `args: tuple[RateOps, ...]`, and a hand-written
   `__init__(self, fn, *args)` that sets both with `object.__setattr__`, coercing each
   argument with `as_rate`. Export it from `summer4.epi`.
2. `ForceOfInfection.kind` accepts `FOIKind`, its string spellings, or a `custom_kind`. Any
   other callable, including a bare `named(fn, "k")`, raises `TypeError`: "wrap the function:
   `kind=custom_kind(fn)`". `custom_kind(named(fn, "k"), ...)` is how a callable is keyed by
   name; update the `Named` docstring's sentence on FOI kinds to say so.
3. The evaluator calls `fn(infectious, denominator, *[eval_child(a) for a in args])` and keeps
   today's check that the result is a `GroupedRate`.
4. `custom_kind.args` join `ForceOfInfection.__rate_children__` (so `rate_stage`, the hoist
   walk, `_flow_refs` and `_field_paths` see them), and `__rate_bytes__` folds
   `_callable_key(fn)` and each argument's `_rate_bytes`.
5. In `tests/test_docs_idiom.py`, `KIND_CALLABLE` gains a negative lookahead so the new
   spelling is allowed in the docs: `r"\bkind\s*=\s*(?!custom_kind\()(lambda\b|[a-z_][A-Za-z0-9_]*\b)"`.
6. Migrate every existing bare-callable `kind=` in `src`, `tests` and `examples` to
   `custom_kind(fn)`. Delete the "Legacy" paragraph in the `ForceOfInfection` docstring.
7. Delete the `ForceOfInfection(kind=...)` row from `docs/roadmap.md` § *Still here, on the way
   out*; if the table is then empty, replace it with one sentence saying nothing is on the way
   out.
8. Set `CX11` and `CX33` to `done`; run `pixi run composability-write`.

**Tests.**
- `custom_kind(saturating, Param("k"))`, with `saturating(i, n, k) = i / (n + k)`, matches a
  model whose rate is written by hand with `Reduce` nodes, to `rtol=1e-12`;
- `jax.grad` of a solved total with respect to `k` is finite and non-zero;
- `Param("a") * Param("b")` passed as an argument is slotted in the hoist table;
- two models differing only in a `custom_kind` argument have different digests;
- a bare `kind=lambda i, n: ...` raises the `TypeError` above.

**Sanity check.**
- `grep -rnE 'ForceOfInfection\(' -A8 src tests examples docs --exclude-dir=_build | grep -E 'kind\s*=\s*(lambda|[a-z_]+\b)' | grep -v custom_kind`
  finds no bare callable passed to a `ForceOfInfection` (other `kind=` keywords, such as
  `Interp(kind=kind)`, are not this).
- `tests/test_docs_idiom.py` passes; `CX11` and `CX33` are `done`.

## Step 43 — `feat/typed-stages` · Worker sonnet · Checker opus · Top-tier review · Closes CX34

**Summary.** The stage becomes a type parameter, so mypy rejects a post-solve expression in a
rate slot, `Time()` in an initial population, and a step-stage likelihood scale.

**Spike: go (2026-12-21).** `scripts/spikes/typed_stage_spike.py` checks clean under
`mypy --strict` (mypy 2.3.1, on the laptop) and is ruff-clean. It is the reference
implementation of the typing; follow it. What it established:

- PEP 695 syntax works: `class RateOps[S: Post]`, with `class Post`, `class Step(Post)`,
  `class Run(Step)` as markers. mypy infers the phantom parameter **covariant**, which is what
  the lattice needs: `RateOps[Run]` is accepted where `RateOps[Step]` is expected.
- Operators typed `(RateOps[S1], RateOps[S2]) -> RateOps[S1 | S2]`, with a `float` overload
  giving `RateOps[S1]`, compute the join: `b + t` is accepted as a flow rate and rejected as an
  initial value; `inc + b` is rejected as a flow rate.
- Frozen slotted dataclass subclasses work, both leaves (`class Time(RateOps[Step])`) and
  generic interior nodes. **Every child field of an interior node is typed with the node's own
  `S`** (`left: RateOps[S]`, `right: RateOps[S]`): mypy then solves `S` as the largest stage of
  the children, so a node a user builds directly is typed (`BinOp("add", b, t)` is
  `BinOp[Step]`). With no field mentioning `S`, a bare `x = BinOp(...)` is a "Need type
  annotation" error for the user, so do not leave a phantom parameter on any node.
- A node whose constructor takes untyped arguments (`Defer`, `Lookup`: `*args: object`) cannot
  solve `S`. Give it a default, `class Defer[S: Post = Any]`: it is then accepted by every
  slot, unchecked, and needs no annotation.
- A variadic `def joined[S: Post](*args: RateOps[S]) -> RateOps[S]` solves `S` as the largest
  stage of its arguments.

Limits it found, to document as warts rather than fight:

- **The error code depends on context.** `initial_value(b + t)` written inline is reported as
  `[operator]` ("Unsupported operand types for +"), because mypy pushes the expected stage into
  the operator. Through a variable it is `[arg-type]`. The typing tests must accept either.
- **A post-op on a run-stage receiver is not caught statically** (`RateOps[Run]` is a subtype
  of `RateOps[Post]`). The runtime check from step 53 stays.
- `np.sin(expr)` is `Any`: a NumPy-stub limit.

**Files.** Every module under `src/summer4` that names `RateOps` (the project runs mypy with
`strict = true`, so a bare `RateOps` annotation becomes an error once the class is generic):
`data.py`, `timevarying.py`; `flows/rates.py`, `stages.py`, `_stage_markers.py` (new),
`__init__.py`, `compiled.py`, `initial.py`, `actualize.py`, `algebra.py`, `fuse_reduce.py`,
`join.py`, `types.py`; `epi/infection.py`, `mixing.py`, `calibration/likelihoods.py`;
`results/expr.py`, `outputset.py`, `plan.py`, `output.py`. Also new
`tests/test_typed_stages.py`, `tests/typing/` and `tests/conftest.py`;
`docs/evaluation/composability.md`; new `plans/typed-stages.plan.md`.

**Do.**
1. Markers `Post`, `Step(Post)`, `Run(Step)` in `stages.py`, exported from `summer4.flows`.
   `RateOps` becomes `class RateOps[S: Post]`. To avoid an import cycle (`stages` imports
   `rates`), put the three marker classes in a new leaf module `summer4/flows/_stage_markers.py`
   and re-export them from `stages.py`.
2. Leaves: `Const`, `ArrayConst`, `FieldRef`, `Params` and `ReduceWeights` are
   `RateOps[Run]`; `Time`, `FlowRef`, `Reduce`, `Capture`, `StateArray`, `WeightedReduce` and
   `ForceOfInfection` are `RateOps[Step]`; `Saved`, `OutputRef`, `PostOp`, `PostValue` are
   `RateOps[Post]`. Interior nodes with typed child fields (`BinOp`, `UnaryOp`, `Item`,
   `Interp`, `GaussianPulse`, `TableInterp`) are generic with every child field `RateOps[S]`.
   `Defer` and `Lookup` are generic with the default `= Any`. Inside summer4, a local that
   holds a freshly built node whose stage does not matter is annotated `RateOps[Any]`.
3. Operators and the named helpers (`exp`, `log`, `tanh`, `sqrt`, `floor`, `maximum`,
   `minimum`, `clip`) get the spike's overloads; each helper also keeps an overload for an
   evaluated value (`Output -> Output`, and arrays).
4. Post-op methods are typed `(self: RateOps[Post], ...) -> RateOps[Post]`.
5. `defer(fn)` returns a callable typed `[S: Post](*args: RateOps[S] | float | <array types>,
   **kwargs: the same) -> Defer[S]`. If mypy cannot solve `S` when no argument is a rate
   expression, or the union defeats the join, fall back to `Callable[..., Defer[Any]]` and
   record the reason in the step plan. Do not spend more than a small part of the budget here.
6. Slots: flow `rate=`, `Multiply.value`, `Overwrite.value` and `Transform` arguments take
   `RateOps[Step] | float`; InitialPopulation values and weights, likelihood `sd=` /
   `dispersion=` and `eval_closed` take `RateOps[Run] | float`; `OutputSet.set` and
   `__setitem__` take `RateOps[Post] | Quantity`.
7. Internal signatures that only walk trees (`rate_children`, `_rate_bytes`, `rate_stage`,
   evaluators) take `RateOps[Any]`. This is the bulk of the edit and is mechanical.
8. **Keep every runtime check.** Typing is additive; no behaviour changes and no test of
   behaviour changes.
9. `tests/typing/` holds small files in the spike's style (`# type: ignore[code]` on lines
   that must fail; `warn_unused_ignores` makes a no-longer-rejected line an error), importing
   the real `summer4`. `tests/test_typed_stages.py` runs `mypy.api.run(["--strict", ...])` on
   them and asserts a clean exit. `tests/typing/` is excluded from pytest collection with
   `collect_ignore` in `tests/conftest.py`. Cover: one rejection per mistake in the *Summary*,
   and one acceptance per slot in item 6.
10. Set `CX34` to `done`; run `pixi run composability-write`.

**Sanity check.**
- `pixi run lint` is green (it runs `mypy src/summer4`); no new `# type: ignore` and no `cast`
  outside `field_refs`.
- `git diff <base>...HEAD -- tests/` adds files and touches nothing else except
  `tests/conftest.py`.
- `pixi run test` is green without any test being edited.

## Step 44 — `docs/unified-lazy-idiom` · Worker sonnet · Checker opus

**Summary.** The design docs describe the one idiom, and notebook 27 is the single user gate
for the phase. The step opens the PR from `integrate/phase-m` into `main`.

**Files.** `docs/dev/rate-expressions.md`, `docs/dev/run-stages.md`, `docs/roadmap.md`;
`docs/guide/03-rates.ipynb` and `04-derived-outputs.ipynb` where a Phase M spelling replaces an
older one; new `examples/notebooks/27-unified-lazy-idiom.ipynb`; `CHANGELOG.md`; new
`plans/unified-lazy-idiom-docs.plan.md`.

**Do.**
1. `rate-expressions.md`: rewrite § *Could we have a better compute graph?* as *The unified
   idiom*: the three stages, sources as leaves, lifting, `defer` everywhere, typed stages and
   their three warts. Keep the decision history above it.
2. `run-stages.md`: the post stage, `eval_post`, and what a slot accepts.
3. `docs/roadmap.md` (the public page): Phase M moves from *Coming next* to *What summer4 does
   today*.
4. Notebook 27, in the acceptance style (a *What to check* box per section, a titled Plotly
   plot or a displayed object, no asserts), one section per claim:
   - A. the three stages, with a table of expressions and `rate_stage` of each;
   - B. one expression saved, post-processed and combined: `(beta).cumulative_integral()`,
     `2 * FlowMass(...)`, `outputs.ref` arithmetic, plotted against the hand-built equivalent;
   - C. a parameter-only output (R0) and its posterior from `posterior_runs`;
   - D. one `defer` returning two outputs through `field_refs`;
   - E. `custom_kind` with a learned saturation parameter, for three values of it;
   - F. the three typing mistakes as code strings, with `mypy.api.run` output displayed.
5. `CHANGELOG.md`: one entry for the phase, listing each new spelling and each removal with
   its replacement.
6. Run `pixi run -e docs docs-strict` and `pixi run test-all` (orchestrator, on the laptop).

**Sanity check.**
- No present-tense description of behaviour that has not landed.
- `tests/test_docs_idiom.py` passes.
- Notebook 27 executes in both pixi environments.

**Handoff.** Open the PR `integrate/phase-m` → `main` with the notebook-27 checklist, and stop
for the user gate.

---

## Verification at the end of the phase

- `grep -rnw OutputExpr src tests examples` is empty.
- `pixi run test-all`, `pixi run lint` and `pixi run -e docs docs-strict` are green on the
  laptop.
- `CX11`, `CX30`, `CX33` and `CX34` are `done`.
- Holes G1 to G9 each have a passing test named in the step that closes them.
- The user has signed off notebook 27.
