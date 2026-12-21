# Run stages (compile / run start / per step)

Normative contract for parameter transforms and rate evaluation in summer4.
Implemented in `summer4.flows.stages` and wired through `CompiledModel`.

## Stage contract

| Stage | When | Runs on | Inputs | Produces |
|---|---|---|---|---|
| **0 — compile** | `FlowModel.compile()`, once per model structure | host (NumPy) | `PropertyMap`, flows, `InitialPopulation` | index arrays, `HoistTable`, `InitPlan`, digest |
| **1 — run start** | once per `CompiledModel.run` / `initial_state` / loss evaluation, **before** the solve | traced JAX | raw `params` | `Prepared(params=box_float_leaves(prepare_fn(params) or params), hoisted=(...))`; the initial state `y0`. Python `float` leaves are promoted to float64 arrays so equinox's `filter_jit` treats them as dynamic across draws |
| **2 — per step** | every vector-field call | traced JAX, inside `scan`/`while` | `t`, `y`, `Prepared` | rates, reading hoisted values and the prepared parameters |
| **3 — post** | after the solve, in `OutputSet.evaluate` (called by `CompiledModel.run(..., outputs=)`) | NumPy or JAX on the solved `Result`, outside the solve | the `Result`, the raw `params` | the named outputs; see [The post stage](#the-post-stage) |

Stages 1 to 3 are the three expression stages `run < step < post` (stage 0 has no expression
stage: it is the host-side build). A rate expression is classified by the latest stage it reads
([Stage classification](#stage-classification-of-rate-nodes-rate_stage)); a place that takes an
expression accepts that stage and every earlier one ([What a slot accepts](#what-a-slot-accepts)).

Rules:

- **R1.** `prepare_fn(params) -> params'` is a user hook: `FlowModel.compile(prepare_fn=...)`. It must not depend on `t` or `y`. It hashes by `id` in the digest. After the hook (or on raw params), `prepare` promotes plain Python `float` leaves to float64 arrays so Diffrax's equinox cache does not key on the numeric values.
- **R2.** Initial-population expressions read `Prepared.params`, never the output of a deferred function. A `Time()`, `FlowRef`, `Reduce` or `Capture` in one, or a post-solve node, is a compile-time `ValueError`. A callable in place of a value raises `TypeError` (the callables were removed in step 48).
- **R3.** Removed in step 41. A `FieldRef` (and a `Param`) is always run stage, so parameter-only subtrees always hoist. Code that reads `t` or `y` as well goes through `field_refs(defer(f)(Params(), y=StateArray(), t=Time()), Schema)`; that subtree is step stage, and parameter-only subtrees beside it still hoist.
- **R4.** Hoisting is an optimisation only. `compile(hoist=False)` must give identical results. The digest includes the `hoist` flag.
- **R5.** `observe` / `vector_field` still accept raw params. If `params` is not a `Prepared`, they call `self.prepare(params)` themselves, which is correct but not hoisted. Solvers always call `prepare` once and pass the `Prepared` down.
- **R6.** In `run`, an explicit `y0` overrides a model-attached initial population (warm starts). With no `y0` and no initial population, `run` raises `ValueError`.

## Stage classification of rate nodes (`rate_stage`)

| Node | Stage |
|---|---|
| `Const`, `ArrayConst` | run (leaf) |
| `FieldRef`, `Param`, `Params()` | run (leaf) |
| `StateArray()` | step (leaf) |
| `Time`, `FlowRef`, `Reduce`, `Capture` | step |
| `BinOp` | the largest stage of its children (`run < step < post`) |
| `UnaryOp` | same stage as its argument |
| `Interp` | the largest stage of breakpoints/values/arg |
| `GaussianPulse` | the largest stage of arg/centre/width/height |
| any other `RateOps` | `expr.__rate_stage__()` when the node defines it, else **step** (conservative; `ForceOfInfection` stays step). `Defer` is the largest stage of its arguments (`join_stages`) |
| `Saved`, `OutputRef`, `PostOp`, `PostValue` (`summer4.results.expr`) | post (leaves and post-ops; `__rate_stage__` returns `"post"`) |
| `Item` (`expr[key]`) | the stage of the expression it indexes |

A post node anywhere in a flow rate, adjustment, split proportion, initial-population base value
or weights expression, or in `eval_closed`, is rejected: `compile` raises `ValueError` (for example
"a rate cannot read a post-solve output"). The check uses `contains_post`, which looks at every node
below the root, including nodes that a hook such as `ForceOfInfection`'s reports as step or run.

`join_stages(*stages)` in `summer4.flows.stages` returns the largest stage (`"run"` for none).
`contains_post(expr)` is true when any node below `expr` has stage `"post"`.

## What a slot accepts

A slot accepts its own stage and every stage before it. The runtime checks above are also the
static types: since step 43 `RateOps` is generic in its stage (`RateOps[Run]`, `RateOps[Step]`,
`RateOps[Post]`, markers exported from `summer4.flows`), and `Run` is a subtype of `Step`, which is a
subtype of `Post`, so mypy refuses a later stage in an earlier slot.

| Slot | Takes | Refused with |
|---|---|---|
| flow `rate`, `Multiply.value`, `Overwrite.value`, `Transform` arguments, split proportions, `ForceOfInfection` `contact_rate` / `exponent`, `custom_kind` arguments | run, step | `ValueError` at `compile` (post) |
| `InitialPopulation` base values and weights, `eval_closed`, likelihood `sd=` / `dispersion=` | run | `ValueError` at `compile` or at first use (step, post) |
| `OutputSet` entry (`outputs[name] = expr`) | run, step, post | nothing |

The error code differs with how an expression is written (`[operator]` inline, `[arg-type]`
through a variable, `[dict-item]` inside a dict). A `defer` call has three overloads: only numbers
and arrays give `Defer[Run]`, rate arguments of one stage `S` give `Defer[S]`, and a save-spec
argument gives `Defer[Post]`, so it is checked as post-stage. Some gaps remain, listed in the
CHANGELOG entry for step 43: a post-op on a run-stage receiver (`Param("b").rolling(7)`) is caught
only at run time; `TableInterp` is fixed at step stage whatever its `arg`; the time-varying helpers
(`linear`, `sigmoidal`, `step`, `piecewise`, `gaussian_pulse`) are stage-checked only when their
other arguments are numbers; an expression that is `Any` and an array beside a rate in `maximum` /
`minimum` / `clip` are unchecked. The runtime checks are unchanged and still run.

## The post stage

A post-stage expression reads solved outputs, so it can only be evaluated after the solve.
The nodes live in `summer4.results.expr`:

| Node | Stands for |
|---|---|
| `Saved(quantity)` | a save spec (`Compartments(...)`, `FlowMass(...)`) the solve saved |
| `OutputRef(name)` | another output of the same `OutputSet`, made by `outputs.ref(name)` |
| `PostOp(method, arg, ...)` | a post-op (`select`, `sum_by`, `rolling`, `cumsum`, `cumulative_integral`, `midpoint`, `integrate_intervals`, `integrate`, `at`, `at_times`, `array`, `scalar`, `with_values`, `between`, `reduce_by`, `resample`) |
| `PostValue(value)` | a plain number, array or other value that appears beside post nodes |

Everything else (`BinOp`, `UnaryOp`, `Defer`, `Item`, `Interp`, ...) is an ordinary rate node that
takes the largest stage of its children.

When a value is assigned to an `OutputSet`, `OutputSet` lifts it: each largest step-stage subtree
(one that reads time, state or flows but nothing from after the solve) is replaced by
`Saved(SavedExpr(subtree))`, so the solve saves that value at the save times, and what is left
above it is the post-stage expression. A subtree that is a post-op on a step expression
(`(Param("b") * Time()).cumulative_integral()`) is a `PostOp` over a saved leaf. A shared node
object is lifted once.

`eval_post(expr, result=, params=, key_for=, computed=, memo=, stages=)` evaluates a post-stage tree
against the solved `Result`. `key_for` maps a save spec to its key in the result, `computed`
holds the outputs an `OutputRef` may read, `stages` is an optional map from node id to stage (it is computed when left out), and `memo` is one fresh dict per evaluation that keeps
the value of every interior node by identity, so a node object used by two outputs runs once.
`OutputSet.evaluate` is the caller; users go through `cm.run(..., outputs=)` or
`outputs.evaluate(result, params)`.

A run-stage expression assigned as an output (`outputs["r0"] = Param("b") / Param("g")`) has no
saved leaf. It is evaluated after the solve from `params`, has no time axis, and comes back in
`Result.arrays`. `evaluate(result, None)` raises if such an output reads a parameter.

A `defer`red function may return a tuple, `NamedTuple` or mapping (nested too); `field_refs(expr,
Schema)` gives one expression per field, and each field can be an output of its own. The function
runs once per evaluation. A bundle assigned with `keep=False` is read by its fields and is not
returned; naming a whole bundle as a returned output raises `TypeError`.

## Hoisting rule (`build_hoist_table`)

Walk the roots depth-first. The roots are every flow's `rate`, every
`Multiply.value`/`Overwrite.value`, and every `Transform.args` item, in
`order`. At each node:

1. If the node is **run-stage and not a leaf** (a leaf is `Const`,
   `ArrayConst` or `FieldRef`), give it a slot keyed `(id(node), "value")`.
   Do not descend.
2. Otherwise, if the node is an `Interp`:
   - if every breakpoint is run-stage, add slot `(id(node), "breakpoints")`;
   - if every value is run-stage, add slot `(id(node), "values")`.

   Then descend into `arg`, and into any breakpoints/values not covered by a
   slot.
3. Otherwise descend into the children of `BinOp`, `UnaryOp` and `GaussianPulse`, into a
   `Lookup` table and index (so a stack computed from parameters is built once per run), and into `__rate_children__()` when a node defines it (so a step-stage
   `Defer` still hoists a run-stage argument). Do not descend into `Capture` or unknown
   custom nodes.
4. Skip a key that already has a slot, because shared node objects are
   evaluated once.

The `HoistTable` keeps a reference to every slotted node, so `id()` stays valid
for the lifetime of the `CompiledModel`.
