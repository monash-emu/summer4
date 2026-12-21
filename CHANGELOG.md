# Changelog

All notable changes to summer4 are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers
follow [PEP 440](https://peps.python.org/pep-0440/). summer4 is an alpha: the
API is not stable.

Install from the matching git tag (see [docs/index.md](docs/index.md#install)).
Narrative release notes for the documentation site live in
[docs/releases.md](docs/releases.md).

## [Unreleased]

### Added

- **Phase M: one lazy idiom for rates and outputs** (roadmap steps 36 to 44, 53 and 54; the
  per-step entries follow; acceptance notebook
  `examples/notebooks/27-unified-lazy-idiom.ipynb`). Rates and outputs are one expression type,
  `RateOps`, with three stages ordered `run < step < post`.
  - *New spellings.*
    `join_stages` and `contains_post` (`summer4.flows.stages`), and the post-stage nodes `Saved`,
    `OutputRef`, `PostOp`, `PostValue` with `as_post` and `eval_post` (`summer4.results.expr`);
    a post-solve node in a flow rate, adjustment, split proportion, initial population or
    `eval_closed` is a `ValueError` at `compile` (for `eval_closed`, when it is called). The
    post-ops are methods of every rate expression and work on any time-dependent expression
    (`(Param("b") * Time()).cumulative_integral()`), plus `between`, `reduce_by` and `resample`.
    Save specs take operators and NumPy ufuncs (`2 * FlowMass("inf")`); `expr[key]` builds an
    `Item`; `Param("b") * FlowMass("inf")` builds an expression. A parameter-only output
    (`outputs["r0"] = Param("b") / Param("g")`) comes back in `Result.arrays`. `field_refs` reads
    each field of a `defer`red function that returns a tuple, `NamedTuple` or mapping, so one
    function can give several outputs. `PosteriorRuns.arrays`, `array_names`,
    `samples()` from either store and `array_quantiles()` keep outputs that are not one time
    series. `custom_kind(fn, *args)` (from `summer4.epi`) is a force-of-infection shape that takes
    rate-expression arguments. `RateOps[Run | Step | Post]` and the markers `Run`, `Step`, `Post`
    (from `summer4.flows`) let mypy check the stage of every slot.
  - *Removed, with the replacement.* `OutputExpr` is replaced by the rate-expression nodes:
    `outputs.ref(name)` and the chains on a save spec return `RateOps`. A bare callable
    `ForceOfInfection(kind=...)` is replaced by `kind=custom_kind(fn)`. A post-op on an
    expression that reads time or state no longer raises; a post-op on a parameter-only (run-stage)
    expression raises `TypeError` at run time, for example `Param("b").rolling(7)`; mypy does not
    catch it.
    `posterior_runs` no longer returns a time-free output as a one-point series: read it with
    `samples()` or `array_quantiles()`. Earlier in this phase (steps 40 and 41) and in step 48, without a deprecation cycle:
    `derived_fn` and `derived_refs` are replaced by `field_refs(defer(f)(Params(), y=StateArray(),
    t=Time()), Schema)`, `SaveFn` and `ComputedValue` by `outputs[name] = expr`, the
    `params_are_static` keyword by the stage of the expression, and InitialPopulation callables by
    rate expressions.
  - *Not supported*, each with a note under `futureplans/`: comparisons and `np.where` on
    expressions, `np.sum` / `np.cumsum` of an output, a lazy maximum or peak, and a saved
    expression grouped by more than one property.
- Stage-typed rate expressions (roadmap step 43, closes `CX34`): `RateOps` is generic in its stage,
  `RateOps[Run | Step | Post]`, with markers `Run`, `Step`, `Post` exported from `summer4.flows`. mypy
  now rejects a post-solve expression in a flow rate, adjustment or split proportion, `Time()` in an
  `InitialPopulation` or `eval_closed`, and a step-stage likelihood `sd=` or `dispersion=`; an
  `OutputSet` slot takes any stage. Typing only: every runtime check stays and no behaviour changes.
  Documented limits: the error code depends on context (`[operator]` for an inline operator,
  `[arg-type]` through a variable); a post-op on a run-stage receiver (`Param("b").rolling(7)`) is
  still caught only at run time; `np.sin(expr)` is `Any` (a NumPy-stub limit); a `defer` call with
  save-spec arguments is typed post-stage; `TableInterp` is typed `RateOps[Step]` whatever its `arg`;
  an array beside a rate in `maximum` / `minimum` / `clip` type-checks at any stage (the runtime still
  rejects it for a run or step rate); the operators on save specs (`Compartments() + x`) take an
  unchecked operand. The time-varying helpers (`linear`, `sigmoidal`, `step`, `piecewise`,
  `gaussian_pulse`) carry the stage of their `arg` when the other arguments are numbers; with a rate
  among the breakpoints or values the result is `Interp[Any]`, so its stage is unchecked.
  Scalar slots accept every number a rate slot takes at run time (`np.float32`, `np.int64`, arrays).
- `posterior_runs` keeps outputs that are not one time series (roadmap step 54): a time-free output
  (`ref.integrate()`, `ref.at(t)`) or an array-valued one (`ref.array()`, `ref.scalar()`, a
  parameter-only output such as R0) is returned in `PosteriorRuns.arrays` (`(draw, ...)` per
  scenario and name, listed in `array_names`) and read by `samples`. The series block is
  unchanged, and `array_quantiles(q=)` summarises scalar array outputs.
- `custom_kind(fn, *args)` (exported from `summer4.epi`) is a custom force-of-infection shape
  whose arguments are rate expressions: `ForceOfInfection(kind=custom_kind(fn, Param("k")))`
  calls `fn(infectious, denominator, k)`, so parameters reach the function and are learned
  (roadmap step 42, closes `CX11`).

- **Post-calibration figures** (roadmap step 28, closes `CW10` and `CW11`, so the calibration
  workflow ledger reads 11 of 11; acceptance notebook
  `examples/notebooks/25-calibration-workflow.ipynb`). `wf.plot_spaghetti` (one line per sampled
  draw), `wf.plot_ribbons` (a filled band per quantile pair and the median, per scenario) and
  `wf.plot_scenarios` (ribbons of each scenario's paired per-draw difference from a reference,
  absolute or `relative=`) draw a `PosteriorRuns` from any stage (`Candidates`, `OptimizeRun`,
  `MCMCRun` or `InferenceData`); `wf.plot_design`, `wf.plot_optimisation` and `wf.plot_chains`
  (per-chain traces with split R-hat and bulk ESS, and an `MCMCRun`'s chunk boundaries) draw the
  stages; `wf.add_targets` overlays calibration targets, matched to an output by `Target.key`.
  Every function returns a Plotly figure, and all but `wf.plot_chains` (which builds its own
  subplots) take `fig=` to draw onto an existing one (`wf.add_targets` takes it as its first
  argument), so layers compose; `wf.DEFAULT_QUANTILES` is the default `q`. The figures draw time
  series only: an output in `PosteriorRuns.arrays` raises `ValueError`.
  `PosteriorRuns.difference(scenario, ref, output, relative=)` returns the paired per-draw
  difference (`(draw, time)` for a series, `(draw, ...)` for an array output), and
  `differences()` now uses it, with the same results. Plotly (`>=5.24`) is added to the
  `calibration` extra and imported only when a figure is drawn.

### Changed

- A bare callable `ForceOfInfection(kind=...)` now raises `TypeError`: wrap the function as
  `kind=custom_kind(fn)`. The callable kind is removed, with no deprecation cycle.
- `OutputSet` stores and evaluates one expression type, `RateOps`, with the post-solve
  stage on the same nodes as rates (roadmap step 38, closes `CX30`). `OutputExpr` is gone:
  `outputs.ref(name)` and the chains on a save spec (`Compartments().sum_by()`) now return
  rate-expression nodes, with the same post-ops, arithmetic, NumPy ufuncs and `defer`, and
  the same values.
- The post-op names (`select`, `sum_by`, `rolling`, `cumsum`, `cumulative_integral`,
  `midpoint`, `integrate_intervals`, `integrate`, `at`, `at_times`, `array`, `scalar`,
  `with_values`) are now methods of every rate expression, so `Param("x").at` is a method.
  A nested parameter path that collides with one is written `Param("x")["at"]`. A post-op
  on a constant raises `TypeError`. A rate
  expression cannot be iterated.
  `between`, `reduce_by`, `resample` (like the other post-op names) and indexing are now
  methods on every rate expression, so a parameter field with one of those names is reached
  with `Param("x")["between"]`.
- `Defer` accepts post-stage arguments (such as `outputs.ref(...)`); `defer(f)(...)` passes
  numbers, `int`, `bool` and arrays to `f` as written.
- `posterior_runs` no longer records an `OutputSet` output that is time-free (for example
  `ref.integrate()`) as a one-point series. Such outputs are in `PosteriorRuns.arrays`, so
  `output_names` is empty and `quantiles()` has no columns for them; read them with `samples()`
  or `array_quantiles()`.

### Added

- Post-solve vocabulary (roadmap step 53): a post-op works on any time-dependent expression
  (`(Param("b") * Time()).cumulative_integral()`, `Reduce(where=I).rolling(7)`) and raises
  only on a constant; save specs take operators and NumPy ufuncs (`2 * FlowMass("inf")`,
  `np.exp(FlowMass("inf"))`); `between`, `reduce_by` and `resample` are post-ops; `defer`
  may return a `NamedTuple`, tuple or mapping, and `field_refs(defer(f)(outputs.ref("x")),
  Schema)` names each field (`expr["key"]` is an `Item`). Naming the whole bundle as an
  output raises `TypeError`.
- A parameter-only expression can be assigned as an output (`outputs["r0"] = Param("b") /
  Param("g")`); it comes back as an array in `Result.arrays`.
- `Param("b") * FlowMass("infection")` builds an expression: a rate expression accepts a
  save spec.

## [0.3.0a6] — 2026-11-27

Tag: [`v0.3.0a6`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a6)

Save any expression, `field_refs` and summer2-style output requests (PR #83, roadmap steps 40,
41 and 51), Kiribati port gaps (PR #84, step 52), numpyro 0.18, and faster solves and calibration
with fixes (PRs #85-#88, merged in PR #89), and a finite-difference Hessian fallback for
`laplace_metric` (PR #90), a steadier NUTS tuning gate (PR #93), and notebooks moved from
per-PR CI to the nightly run (PR #92). Removes `derived_fn`, `SaveFn` and `ComputedValue`;
see *Removed*.

### Added

- **Finite-difference Hessian for `wf.laplace_metric`** (`feat/laplace-fd-hessian`).
  `laplace_metric(..., hessian="auto")` now works on posteriors solved with summer4's
  `default_solver()`, whose diffrax adjoint does not support the forward mode `jax.hessian`
  needs. `"auto"` (the default) tries the exact Hessian and falls back to central differences of
  the reverse-mode gradient (`"fd"`, 2n gradients in one `vmap`, step
  `fd_step * max(1, |x_i|)`, `fd_step=1e-4`); on an SIR posterior its covariance agrees with
  the `DirectAdjoint` exact one to about 2e-7 relative. `hessian="exact"` raises a `ValueError`
  that names both fixes (`"fd"`, or `adjoint=diffrax.DirectAdjoint()`) instead of JAX's
  `TypeError`. `LaplaceMetric.hessian` records the method used. `NutsTuning` and `tune_nuts`
  use `"auto"`; pass `metric=wf.laplace_metric(post, init, hessian=...)` to choose. Notebook 43.
- **Fused weighted reductions** (`perf/fuse-weighted-reduce`). `FlowModel.compile` rewrites a
  rate (or `Multiply`/`Overwrite` value) that is a weighted sum of two or more scalar `Reduce`
  terms, `sum_k c_k * Reduce(where=sel_k)` with constant or parameter-only `c_k`, into one
  gather and dot product with a per-compartment weight vector built once per run
  (`summer4.flows.fuse_reduce`). Nested sums, subtraction, `c * Reduce`, `Reduce * c` and
  `/ c` are covered; grouped `Reduce(group_by=...)` and state-dependent factors are left as
  written. On a 36-cell grid the vector field drops from 407 to 84 jaxpr equations and the
  reverse-mode gradient through 2000 Euler steps is 2.3x faster on the thunk runtime. Results
  agree to rounding (vector field 3e-16, gradients 1e-14 relative). `compile(fuse_reductions=False)`
  keeps the term-by-term form.
- **XLA's older CPU runtime on jaxlib 0.4.32-0.6.x.** On import summer4 sets
  `--xla_cpu_use_thunk_runtime=false` where that runtime exists, unless `XLA_FLAGS` already names
  the flag or `SUMMER4_CPU_RUNTIME=thunk`. On the weighted-`Reduce` benchmark, solves and gradients on the CPU are 2-6x faster.
  `runtime_info()` reports `cpu_runtime` and `cpu_runtime_source`; guide page *What summer4 sets
  up for you*, section 5.
- **XLA:CPU's concurrency-optimised scheduler off on jaxlib 0.7.0-0.12.x.** Where only the thunk
  runtime exists, summer4 sets `--xla_cpu_enable_concurrency_optimized_scheduler=false` on
  import (same opt-outs). On the weighted-`Reduce` benchmark (jaxlib 0.11.1) solves are 1.8x
  and Euler gradients 2x faster. The flag is set only on versions checked to accept it, since
  XLA aborts on unknown flags. `runtime_info().cpu_concurrency_scheduler` reports it.

- **Kiribati port gaps** (`feat/kiribati-gaps`, roadmap step 52, `CX51`-`CX56`, `CX58`).
  - `Lookup(table, index)` takes any array-valued rate expression as its table, such as a stack
    computed from the parameters: `Lookup(field_refs(defer(f)(Params()), S).stack, floor(Time() -
    1850))`. A parameter-only table is built once per run (hoisted), so a yearly mixing stack needs
    neither a second `defer` nor `prepare_fn`.
  - `TraitChain` rates may be rate expressions (`rates=(1 - p, p)` for a split), and its docstring
    covers any explicit list of pairs within one property, such as paired state moves.
  - `naming=` on `OutputSet.compartments`, `flow` and `fan_out`, and a whole-name template form:
    `naming="{name}_from_{state}_age_{age}"`.
  - `PosteriorRuns.differences(..., sign=-1)` gives averted burden (`ref - scenario`), quantiled
    per draw.
  - `wf.Optax` passes `value=`, `grad=` and `value_fn=` to the optax transform, so
    `wf.Optax(optax.lbfgs())` runs.

- **summer2-style output requests on `OutputSet`** (`feat/output-requests`, roadmap step 51,
  `CX49`, `CX50`). `compartments(name, where)`, `flow(name, flow, source=, dest=, values=)`,
  `aggregate(name, sources)`, `cumulative_integral(name, source, start=)`, `cumsum(...)` and
  `function(name, fn, *args)` are each one assignment; the docstring gives the expression, and
  each returns it so it chains like any other. `by=[age, reach, (age, reach)]` adds one output per
  stratum (`prevXage_15Xreach_far`; `naming=` changes the names), and `fan_out` does the same for
  any expression. `OutputSet(flow_values="midpoint")` gives summer2's flow-output convention.
  Raw assignments, `ref`, ufuncs and `defer` mix freely with requests.
- **Intermediates:** `OutputSet.set(name, expr, keep=False)` and `keep=` on every request
  (summer2's `save_results=False`). `kept()` lists the rest, `subset(names)` keeps only `names`,
  and `evaluate(result, params, names=)` returns `names` (default `kept()`), computing only what
  they read. `posterior_runs` records `kept()`; `BayesianModel` evaluates every name, so a target
  may score an intermediate.
- **`CompiledModel.run(..., outputs=out)`** solves for what `out` needs and returns its evaluated
  outputs: `out.evaluate(model.run(..., save=out.plan(save)), params)`.

- **Save any expression** (`feat/save-expressions`, roadmap step 40, `CX32`).
  `outputs[name] = expr` saves the value of any rate expression that reads time, state or flows,
  during the solve: a seasonal contact rate, `ForceOfInfection(...)` by age (one series per trait;
  `over` is read from the expression), `Reduce(...)`, `FlowRef(...).sum_by()`. In a mixed
  expression such as `Param("k") * Time() * outputs.ref("inc")`, the step-stage part is saved and
  the rest is applied afterwards. The quantity is `SavedExpr(expr, over=None)`; it shares the
  vector field's per-call values, so an expression a flow also uses is not recomputed.
- **`field_refs(expr, Schema)`, `Params()`, `StateArray()` and `Item`** (step 41, with the part of
  step 39 it needs, `CX31`). `field_refs(defer(f)(Params(), y=StateArray(), t=Time()), Schema)`
  computes several values from parameters, time and state in one function; `f` runs once per
  step however many rates read it (a per-call memo of shared nodes), and parameter-only parts of
  the model still hoist to run start. `field_refs(Params(), Schema)` is typed parameter access.
- A test that parallel MCMC chains work with gradients through the default Tsit5 solve on the
  pinned JAX (`CX45`; an expected failure on JAX >= 0.7).

### Removed

- **`FlowModel.compile(derived_fn=)`, `derived_refs`, `DerivedFn`, `CompiledModel.derived_fn`,
  `computed_paths`, rule R3 and the `params_are_static` keyword** of `rate_stage` and
  `build_hoist_table` (step 41). Use `field_refs(defer(f)(Params(), y=StateArray(), t=Time()),
  Schema)`, and `field_refs(Params(), Schema)` in place of `derived_refs(Schema)`. A custom
  node's `__rate_stage__` takes no arguments.
- **`SaveFn` and `ComputedValue`** (step 40). Assign the expression (`outputs[name] = expr`) or
  save `SavedExpr(expr)`. The `EVERYTHING` save plan no longer saves every parameter path.
- Downstream code using any of these (for example the Kiribati port's `SaveFn` outputs) must move
  to the replacements when it upgrades.

### Changed

- `defer(f)(outputs.ref(...), Time())` no longer raises: the `Time()` argument is saved and
  reaches `f` as an `Output`.
- `OutputSet.evaluate` no longer returns names assigned with `keep=False`; pass
  `names=outputs.keys()` for every name. Sets without `keep=False` are unaffected.
- The `default`, `nb` and `docs` environments use numpyro 0.18 (was 0.16.1). numpyro 0.18
  no longer imports the deprecated `jax.core.call_p` / `closed_call_p`, so the two JAX
  deprecation warnings on import are gone. JAX stays on 0.6.
- Notebooks 17 and 22 mute only the warning each one triggers on purpose (an out-of-support
  `log_prob` grid; an MCMC run stopped at its budget), with a comment saying why.

- The example notebooks no longer run on every pull request. `pixi run test` skips them
  (marker `notebook`), the new `pixi run test-notebooks` task runs them nightly with a time
  budget per notebook, and `tests/test_notebook_gaps.py` covers the code that only notebooks
  reached (PR #92).

### Fixed

- `Candidates.save` and `Candidates.load` agree on file names for any path. A path without
  `.npz` (`save("cands")`) wrote `cands.npz` and `cands.json`, which `load` could not find under
  either name. `save` now writes `cands.npz` plus `cands.npz.json`, `load` takes the name given
  to `save` or the `.npz` name, and batches saved the old way still load.
- **`sample_until` no longer recompiles on every chunk.** numpyro's `MCMC.run` recompiled its
  sampling loop on each call, for `chain_method="parallel"` (a fresh `jax.pmap` per call) and
  `"vectorized"` alike, so every chunk paid a full XLA compile. `MCMCRun` now maps the chains
  through a cached `jax.pmap` / `jax.jit(jax.vmap(...))`: only the first two chunks compile (the
  first only, after `warmup_until`), and draws are identical. On the SIR test posterior later
  chunks went from 0.50 s to 0.003 s (vectorized) and 0.38 s to 0.002 s (parallel); NUTS tuning
  pilots now time a chunk without a compile in it. `mcmc.chain_method` is restored after each
  chunk. Single-chain, `"sequential"`, ensemble-kernel and `progress_bar=True` runs are
  unchanged (`futureplans/mcmc-chunk-recompile.md`, now resolved).
- **`warmup_until` no longer fails short warmups on numpyro's step-size restarts.** At the end
  of each adaptation window numpyro installs the new mass matrix and restarts its step-size search
  from ten times a fresh guess, so the next draw diverges in every chain, even on a standard
  normal. The window boundaries always put at least one such draw in the half of the round that
  `WarmupRule` checks: on its own one in 75 draws for `num_warmup=150`, over the 1% divergence
  limit, so warmups of 300 or less failed whatever the posterior. The draw after each restart is
  now left out of the round's acceptance, divergence and tree-depth statistics
  (`warmup_until(skip_after_reset=1)`; `0` checks every draw), and the new progress column
  `reset_divergences` counts what was left out.
- A `GroupedOutput` of an explicit `Capture(name, inner)` keeps the inner expression's property
  map, so `.select()` works on it (it returned a raw array; `CX55`).
- A `jax.numpy` function called on a grouped (`GroupedRate`) argument inside `defer` raises a
  `TypeError` naming the argument and the fix, instead of JAX's "not a valid JAX type"; `defer`
  documents that NumPy functions keep the grouping (`CX52`).
- Notebook 29's final run, and the gate test behind it, raise `target_accept_prob` to 0.9 and
  allow 2% divergent draws (`fix/nuts-gate-divergences`). The recommended setting diverges on
  about 0.5-0.9% of draws, so against a 1% limit the seeded gate failed on some CI runners and
  not others; across 10 seeded runs on Intel and AMD runners it now converges every time.

## [0.3.0a5] — 2026-11-17

Tag: [`v0.3.0a5`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a5)

Native Windows support (`fix/windows-support`, PR #81).

### Added

- **Windows (x86_64, CPU) is a supported pixi platform.** `pixi.toml` lists `win-64`, and every
  environment in `pixi.lock` solves for it (jaxlib publishes a `cp313` `win_amd64` wheel). Before,
  `pixi install` refused to run on Windows. JAX labels its Windows wheels experimental, and native
  Windows GPU is unsupported (WSL2 is the route).
- **CI:** a `Test (Windows)` job runs the quick suite on `windows-latest` on every push.

### Fixed

- Tests read docs and notebooks as UTF-8 rather than the locale default (cp1252 on Windows, which
  fails on non-ASCII text). Ruff now requires an explicit encoding on text IO (`PLW1514`).
- `.gitattributes` keeps LF line endings on git hooks and shell scripts, which `sh` cannot run
  with CRLF from a Windows checkout.

## [0.3.0a4] — 2026-11-17

Tag: [`v0.3.0a4`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a4)

Multi-model calibration helpers (`feat/multi-model`, PR #79, roadmap step 50) and a `Property`
fix (PR #78).

### Added

- **Multi-model calibration helpers** on `BayesianModel` (`feat/multi-model`, plan
  `plans/multi-model-helpers.plan.md`, package `CP9`, closes `CX46`, `CX47`, `CX48`):
  `check_params` and `log_likelihood(strict=True)` (no silent fallback to `fixed_params`),
  `sample_params(prefix, given=, record=)` and `factor(name, params)` (prefixed sites, given
  hierarchical or shared values), and `local_params(draws, prefix)` with
  `posterior_runs(params_fn=)` to replay any member model from a joint posterior. Acceptance
  notebook `examples/notebooks/38-calibration-multi-model.ipynb`.
- **Guide page `docs/guide/11-several-models.ipynb`**, "Calibrating several models together":
  shared parameter names, strict name checks, a joint model with `sample_params` / `given=` /
  `factor`, choosing centred or non-centred per member, and replaying each model.

### Changed

- **CI:** the `latest` (current JAX) test environment no longer runs on pull requests. It runs
  nightly on `main` (`.github/workflows/nightly.yml`) and on demand.

### Fixed

- **`Property` is hashable when built from a list** (`fix/property-hashable`, plan
  `plans/property-hashable.plan.md`): `traits` is stored as a tuple whatever sequence is
  passed, so `Property("focus", ["low", "high"])` works as a `split=` key (it raised
  `unhashable type: 'list'`). A bare string for `traits` now raises instead of becoming one
  trait per character, and a `split=` that names one property twice (a `Property` and its
  name) now raises instead of keeping the last entry.

## [0.3.0a3] — 2026-11-16

Tag: [`v0.3.0a3`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a3)

Parameterised split proportions (`feat/param-split`, plan `plans/param-split.plan.md`).

### Added

- **`split=` proportions can be rate expressions** on `TransitionFlow` and `EntryFlow`: a `Param`,
  arithmetic such as `1 - Param("p")`, or a function of `Time()`. One flow now replaces the
  one-flow-per-destination workaround with complementary rates. Numeric proportions behave as
  before (they must be `>= 0` and sum to 1). Expression proportions are evaluated at run time and
  renormalised within each source compartment's destinations, so they act as relative weights;
  changing the parameter needs no recompile, and gradients flow through it.
- Guide page *Stratification* gains "Splitting a flow by a parameter" and "What an adjustment can
  be" (the `Multiply` / `Overwrite` / `Transform` list, `where=` with `Dest(...)` / `Source(...)`,
  and ordering). Acceptance notebook `examples/notebooks/37-param-split.ipynb`.

## [0.3.0a2] — 2026-11-11

Tag: [`v0.3.0a2`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a2)

Runtime defaults (roadmap step 49, `feat/runtime-defaults`, composability findings `CX43` and
`CX44`): an accurate solver and every CPU core, with nothing to configure. Guide page 10,
"What summer4 sets up for you", explains each default and how to change it.

### Changed

- **The default solver is now adaptive Tsit5 with a `PIDController`** (rtol `1e-6`, atol `1e-9`),
  not fixed-step Euler. Results move towards the exact solution, so numbers change for any model
  run without `solver=`. Migration: pass `solver="euler"` for the old numbers, or set
  `SUMMER4_SOLVER=euler` (or call `set_default_solver("euler")`) for a whole process. `dt` is still
  required: with the default it is the first step and sets the save grid.
- Importing summer4 now exposes **one CPU device per core** to JAX (it sets
  `--xla_force_host_platform_device_count`). `SUMMER4_HOST_DEVICES=0` turns it off; an `XLA_FLAGS`
  setting of your own is kept. Import summer4 before using JAX, or the setting comes too late
  (summer4 warns).
- MCMC `chain_method` accepts `"auto"` (the default) in `BayesianModel.sample` and `wf.run_mcmc`;
  `"auto"` is currently `"vectorized"` and `resolve_chain_method` is public. Parallel chains are
  opt-in and not yet compatible with gradients through the adaptive solver on recent JAX (they
  work with `solver="euler"`); see `futureplans/parallel-chains-diffrax-grad.md`.

### Added

- `summer4.runtime_info()`: whether 64-bit numbers are on, the host devices requested and why, and
  the default solver.
- `summer4.solvers.default_solver(rtol=, atol=)` and `summer4.solvers.set_default_solver(...)`.
- `summer4.epi.calibration.resolve_chain_method`.
- Environment variables `SUMMER4_HOST_DEVICES` and `SUMMER4_SOLVER`.
- Guide page 10 and acceptance notebook `examples/notebooks/36-runtime-defaults.ipynb`.

### Note

- A legacy `derived_fn` that turns parameters into Python floats (for example
  `float(params["beta"])`) fails under the adaptive default, because the values are traced by JAX.
  Keep them as JAX arrays, or pass `solver="euler"`.

## [0.3.0a1] — 2026-10-30

Tag: [`v0.3.0a1`](https://github.com/monash-emu/summer4/releases/tag/v0.3.0a1)

The clean surface (roadmap step 48): renamed spellings removed with no deprecation period,
documentation rebuilt in the unified idiom and published at
<https://monash-emu.github.io/summer4/>.

### Added

- Scalar `Reduce`: `Reduce(where=sel)` is the number of individuals in the matching
  compartments (one scalar, so `Param("a") * Reduce(where=sel)` is mass action), and
  `Reduce()` is the whole population. `Reduce(group_by, where=...)` is unchanged. Guide
  page 09 uses it instead of `ForceOfInfection` (`feat/clean-surface`, step 48).
- A GitHub Pages workflow builds the documentation on every push to `main` and
  publishes it to <https://monash-emu.github.io/summer4/>. A `docs` job on pull
  requests builds the same site as a downloadable artifact, so reviewers can read
  it before merge (`feat/clean-surface`, step 48).
- `tests/test_docs_idiom.py` fails if a page under `docs/` uses a removed or legacy
  spelling (`derived_fn`, `derived_refs`, `SaveFn`, `ComputedValue`, `sum_over`,
  `.total(`, `.cumulative(`, or a callable passed as `kind=`), so the documentation
  stays on the unified idiom as Phase M lands.
- Time-free outputs broadcast over time. An output reduced over time
  (`integrate()`, `at(t)`) has no `time` dim, and now combines with a series:
  `rate / rate.integrate()` is the share of the whole-period total at each time,
  `prev - prev.at(t)` the change since `t`, and
  `by_age / by_age.integrate().sum_by()` each age's share of the all-age total.
  It used to raise *Output time axes differ*, eagerly and in an `OutputSet`
  (`feat/time-free-outputs`; `CX39`).
- `at(when)` is a lazy post-op: `outputs.ref("prev").at(10.0)` and
  `Compartments(...).sum_by().at(10.0)` work in an `OutputSet`.
- `array()` and `scalar()` give an output's values as a plain array, eagerly
  (`Output.array()`) and lazily (`outputs.ref(name).array()`). Array nodes combine
  with numbers, `Param` expressions, NumPy ufuncs and `defer`; an `OutputSet` name
  that evaluates to an array is in `Result.arrays`, and `result[name]` finds it.
  `with_values(arr)` goes back: the output's times, dims and map with new values of
  the same shape, so the result can be plotted or scored by a `Target` (`CX40`).
- `Output.cumulative_integral(start=, end=)`: the running trapezoid integral of a
  rate over time, on the same save times and 0 at `start`. On a `FlowMass` it
  counts people whatever the save spacing. It equals
  `integrate_intervals().cumsum()` with a leading 0
  (`feat/cumulative-integral`).
- `Output.cumsum(start=, end=)`: the running sum `cumulative()` always was, for
  amounts per interval (`integrate_intervals()` output, `midpoint()` series,
  counts). Both are also on output expressions (`outputs.ref(...)`) and save
  specs (`FlowMass(...).sum_by().cumulative_integral()`).

### Changed

- Importing summer4 turns on JAX's 64-bit mode (`jax_enable_x64`), so models, outputs
  and likelihoods run in float64, as in summer2. Before, they ran in JAX's default
  float32, which in a compartment of 100 million moves in steps of 8 people. The flag is
  process-wide. For float32, set `JAX_ENABLE_X64=0` before starting Python, or call
  `jax.config.update("jax_enable_x64", False)` after importing summer4 and before
  compiling (`feat/float64-default`; `CX41`, deferred).
- The NUTS tuning gate (notebook 29) claims the Laplace start cuts dense warm-up
  trajectories by at least a third, not by half. In float64 the dense warm-up from the
  identity sometimes adapts quickly, leaving the Laplace start about 2x ahead; the
  diagonal claim (more than half) is unchanged.
- `at_times()` on a time-free output, and a `Target` on one, raise a message that
  says the output was reduced over time and how to score a whole-period total.
  A `Target` on an array output points at `with_values`.
- `defer(f)(...)` with no output argument (only `array()` values, parameters and
  numbers) returns `f`'s value as an array output instead of raising.
- The documentation is rebuilt from scratch on the unified idiom: a short guide
  (`docs/guide/`), the textbook chapters migrated to the same idiom, a roadmap page
  and release notes. The old tree (`docs/getting-started/`, `docs/user/`,
  `docs/cookbook/`, `docs/case-studies/`, `docs/summer2/`) is gone
  (`feat/clean-surface`, step 48).
- `InitialPopulation` and `Split` accept numbers, `Param` expressions or run-stage
  expressions only. Callable base values and weights are removed; use
  `defer(f)(Param(...))` instead.

### Removed

Each removal has a replacement that already works. No deprecation period: the
old spelling is gone from this release. See the
[migration table](docs/releases.md) for a before-and-after example of each.

- `Output.sum_over(prop)` and `Output.total()`: use `Output.sum_by(...)`.
- `sum_over` and `total` on `OutputSet` expressions, and on save specs
  (`total()`, `owner(sum_over=...)`): use `sum_by` and `owner(group_by=...)`.
- `PropertyData.sum_over(prop)`: use `PropertyData.sum_by(prop)`.
- `FlowRef.sum()` and `FlowRef.sum_over(prop)`: use `FlowRef.sum_by(...)`.
- `Reduce(sum_over=...)`: use `Reduce(group_by=...)`.
- `Output.cumulative()` on all three surfaces (`Output`, output expressions and save
  specs): use `cumulative_integral()` for a rate (people per unit time), or
  `cumsum()` for amounts per interval (for example after `integrate_intervals()`).
  On a rate, `cumulative()` gave about half the true count with saves two days apart.
- Callable base values and weights in `InitialPopulation` and `Split`: use a number,
  a `Param`, or `defer(f)(Param(...))`.
- `src/summer4/_deprecation.py` and the `warn_renamed` helper.

## [0.2.0a7] — 2026-10-29

Tag: [`v0.2.0a7`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a7)

### Added

- `ForceOfInfection(group_by=None)`, now the default, is homogeneous mixing over
  the whole population (`contact_rate * I_total / N_total` for the frequency
  kind), as in summer2. The dummy one-trait `pop` property and `[[1.0]]` matrix
  are no longer needed. The flow rate is a scalar and the saved force of
  infection is a `("time",)` series (`feat/foi-whole-population`, PR #65; `CX15`,
  in part).

### Fixed

- A calibration target can name an output of `BayesianModel(..., outputs=)`,
  such as a 7-day rolling sum of infections. It used to raise `KeyError`, and
  giving it the output's quantity instead pinned the output's input to the
  observation times, so time-window outputs (`rolling`, `cumulative`) were
  computed over the observations rather than the run. Outputs now save on the
  run's grid and such a target is read from the evaluated output;
  `BayesianModel.save_plan` shows the plan. `posterior_runs` takes the same plan
  (`fix/bayesian-output-targets`, PR #67).

### Changed

- `sum_by` is the one name for summing across strata, named for what it keeps
  (`feat/sum-by`, PR #68). `sum_by()` keeps only time (was `total()`, which kept time
  despite its name); `sum_by(age)` keeps one value per age (was `sum_over(age)`,
  which kept age despite its name); `sum_by(age, strain)` keeps each (age, strain)
  pair and is new. On `Output`, output expressions, save specs, `PropertyData` and
  `FlowRef` (`FlowRef.sum()` is now `sum_by()`). Time is never summed by
  `sum_by`; use `integrate`, `cumulative`, `rolling` or `at`.
- The save-time and rate-node keyword is `group_by=`: `Compartments(group_by=age)`,
  `FlowMass(..., group_by=(age, "source"))`, `Reduce(age)` / `Reduce(group_by=age)`.

### Deprecated

- `total()`, `sum_over()`, `FlowRef.sum()` and the `sum_over=` keyword still work
  and return the same results, with a `DeprecationWarning` naming the
  replacement. They will be removed in a later release.

## [0.2.0a6] — 2026-10-29

Tag: [`v0.2.0a6`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a6)

### Highlights

- **Lazy-idiom bridges (Phase L, steps 31–35).** The spellings that work on
  rates now work on likelihood scales and derived outputs: parameter
  expressions as scales, NumPy ufuncs on output expressions, `defer()` over
  outputs, `named()` for stable cache keys, and one walk over the rate tree.
- **Composable solving and calibration.** Solver backends hold your own diffrax
  objects; workflow stages take any `Posterior`; a NUTS tuning stage picks
  sampler settings from short pilots.

### Added

- Likelihood scales accept parameter-only rate expressions such as
  `np.exp(Param("log_k"))` (`fix/likelihood-scale-expr`, PR #55; `CX26`).
- NumPy ufuncs and the named helpers on `outputs.ref(...)`, and
  `Param * outputs.ref(...)` (`feat/output-ufuncs`, PR #56; `CX27`).
- `defer(f)(outputs.ref(...), Param(...))` builds a post-solve derived output
  (`feat/output-defer`, PR #57; `CX28`).
- `named(fn, name)` / `Named`: digest keys on the name, not `id(fn)`, for every
  callable hook (`feat/named-callables`, PR #58; `CX7`).
- `rate_children`, `rate_stage` and `build_hoist_table` exported from
  `summer4.flows`; custom nodes need only `__rate_children__` and
  `__rate_bytes__` (`fix/rate-children-fold`, PR #59; `CX29`).
- `summer4.solvers`: `Diffrax`, `Euler`, the `SolverBackend` protocol, public
  `SolveSpec`, `CompiledModel.assemble_result`, `Result.final_state` /
  `final_time` (`feat/solve-composable`, PR #44; `CX1`–`CX5`).
- `wf.OptimizeRun` (resumable), public `wf.OptimizeBackend` /
  `wf.OptimizeMethod`, `init_point`, `Candidates.from_z`
  (`feat/calib-composable`, PR #45).
- `Posterior` protocol and `NumpyroPosterior`; every workflow stage takes a
  `Posterior`; `BayesianModel.log_likelihood` (`feat/calib-posterior-protocol`,
  PR #60; `CX21`, `CX22`, `CX35`).
- NUTS tuning: `wf.tune_nuts`, `wf.NutsTuning`, `wf.NutsSetting`, `wf.pilot`,
  `wf.laplace_metric`, `wf.time_gradient`, `wf.metric_screen`,
  `wf.trajectory_screen`, `wf.warmup_until(abort=)` (`feat/nuts-tuning`,
  PR #61; `CX36`–`CX38`).
- The composability survey, `docs/evaluation/composability.md`, checked by
  `pixi run composability` (PR #43).

### Changed

- **Breaking:** `BayesianModel.sample` takes a numpyro `kernel` instead of
  `kind=` and returns a `wf.MCMCRun`; `BayesianModel.find_map` returns a
  `wf.OptimizeRun`; `OptimizeResult` is renamed `OptimizeRun` (PR #45).
- `ForceOfInfection` declares its children and step stage, so its
  parameter-only children hoist (PR #59).

### Fixed

- `SavePlan(ts=...)` is the save grid again (PR #49).
- A `FlowRef` inside a `ForceOfInfection` is ordered before the FOI flow, and
  capture metadata under `TableInterp`, `Lookup` and `Capture` is collected
  (PR #59).

### Known issues

- Every `MCMC.run` call, and so every `wf.sample_until` chunk, still pays a
  full XLA compile (`futureplans/mcmc-chunk-recompile.md`).

## [0.2.0a5] — 2026-09-28

Tag: [`v0.2.0a5`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a5)

### Highlights

- **Bayesian calibration (WP10).** Priors, target likelihoods, a
  `BayesianModel` with MAP and numpyro MCMC, and posterior scenario runs close
  the Kiribati and tb_macro calibration rows (`KI18`–`KI21`, `TM8`).
- **Composable calibration workflow (WP19, steps 24–27).** `Candidates`, Latin
  hypercube designs, batched scoring, multi-start Optax and CMA-ES
  optimisation, and seeded MCMC with automated warmup and run length — each a
  separate piece built on the underlying library's own objects
  (`from summer4.epi.calibration import workflow as wf`).
- **Solver safety.** Adaptive solves report failure through a traced
  `SolverInfo.ok` instead of silently returning partial results.

### Added

- Priors (`Uniform`, `Normal`, `LogNormal`, `TruncatedNormal`, `Beta`,
  `Gamma`) with `to_numpyro()`, `bounds` and `priors_from_frame`; target
  likelihoods (`Normal`, `Poisson`, `NegativeBinomial`) with hierarchical
  scales; traceable `TargetSet.log_likelihood` (`feat/epi-priors-likelihoods`,
  PR #32).
- `BayesianModel`: `log_density`, `find_map` (optax), `sample` (NUTS / AIES /
  ESS / SA → arviz) (`feat/epi-sampling`, PR #33).
- `BayesianModel.posterior_runs` with `Scenario`, per-draw samples, quantiles
  and differences (`feat/epi-posterior-runs`, PR #34).
- `wf.Candidates`, `wf.lhs`, `wf.prior_draws`, batched `wf.evaluate`,
  `Prior.icdf`, `BayesianModel.constrain` / `unconstrain`
  (`feat/calib-candidates`, PR #35).
- `wf.optimize` with `wf.Optax` and `wf.AutoTune` (chunked, vmapped
  multi-start with learning-rate probe, convergence freeze and restarts);
  public `BayesianModel.potential_fn` (`feat/calib-multistart`, PR #37).
- `wf.CMAES` gradient-free backend via evosax, behind a new `gradient-free`
  extra (`feat/calib-gradient-free`, PR #38).
- Seeded chunked MCMC (`feat/calib-seeded-mcmc`, PR #39): the caller builds
  numpyro's `MCMC`, and summer4 adds `Candidates.init_params`,
  `wf.warmup_until` + `wf.WarmupRule` (grow NUTS warmup until R-hat, step
  size agreement, acceptance, divergences and tree depth pass),
  `wf.sample_until` → resumable `wf.MCMCRun` with a per-chunk `progress`
  record, `wf.StopRule`, `wf.replay`, and `wf.run_mcmc` as a one-call
  convenience.
- `SolverInfo.ok` for adaptive solves; `run(..., throw=)` passes through to
  diffrax (`feat/solver-safety`, PR #28).
- TB-scale Kiribati-shaped benchmark baseline in `benchmarks/`
  (`feat/tb-scale-bench`, PR #27).

### Changed

- `compile(fuse_compartment_updates=True)` (the default) fuses per-flow `dy`
  scatters into one sparse scatter-add (`feat/fuse-incidence-scatter`, PR #31).
- Default `max_steps` is derived from `(t1 - t0) / dt` with headroom instead of
  a fixed 4096 (`feat/solver-safety`).
- `MixingMatrix` defaults to `check_reciprocal=False`; the reciprocity check
  is vmap-safe, and `MixingMatrix.validate` runs it on the host
  (`feat/solver-safety`).
- `AGENTS.md` records composability as a project-wide design goal.

### Known issues

- Every `MCMC.run` call, and so every `wf.sample_until` chunk, pays a full XLA
  compile inside numpyro. Prefer large chunks
  (`futureplans/mcmc-chunk-recompile.md`).

## [0.2.0a4] — 2026-09-22

Tag: [`v0.2.0a4`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a4)

### Highlights

- **TB-port surface.** Ageing sugar, generalised FOI (with per-compartment
  infectiousness), and output algebra / `OutputSet` are on a pinnable tag so
  Kiribati and tb_macro can leave commit SHA pins (`feat/ageing-sugar`,
  `feat/epi-generalised-foi`, `feat/epi-compartment-infectiousness`,
  `feat/trace-algebra`, `feat/output-sets`).

### Added

- `TraitChain.from_breakpoints` for uneven age-band ageing (`feat/ageing-sugar`,
  PR #15).
- `FOIKind.GENERALISED` force of infection with a population exponent
  (`feat/epi-generalised-foi`, PR #19).
- Selector-keyed infectiousness weights applied per compartment before the
  group sum (`feat/epi-compartment-infectiousness`, PR #24).
- Name-aligned `Output` arithmetic, `cumulative`, `rolling`, and
  `integrate_intervals` (`feat/trace-algebra`, PR #25).
- `OutputSet` so named derived outputs are a DAG over saved leaves
  (`feat/output-sets`, PR #26).
- NumPy ufunc / `__array_function__` dispatch on rate wrappers; `defer(fn)` for
  ordinary callables in a rate slot (`feat/rate-array-dispatch`,
  `feat/rate-defer`, PRs #21–#22).

### Changed

- **`Trace` renamed to `Output`.** Import `Output` (and `OutputSet`); there is
  no `Trace` alias on this tag (`feat/trace-algebra`).
- `np.ndarray * rate` builds one `BinOp` with an `ArrayConst`, not an
  object-dtype array of per-element nodes (`feat/rate-array-dispatch`).
- Custom rate nodes must define `__rate_bytes__` for the value-keyed jit digest
  (`fix/custom-rate-node-digest`, PR #20).

### Fixed

- Bare `adjust` traits on a split property bind to the destination
  (`fix/split-adjust-selector-side`, PR #23).

## [0.2.0a3] — 2026-09-21

Tag: [`v0.2.0a3`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a3)

### Highlights

- **`prepare()` boxes float params.** Plain Python `float` leaves in the params
  pytree are promoted to floating JAX arrays so Diffrax's equinox `filter_jit`
  cache hits across draws with `{str: float}` dicts. a2 fixed Module identity;
  a3 fixes the remaining static-float miss (`fix/prepare-box-float-params`).

### Fixed

- `CompiledModel.prepare` promotes Python `float` parameter leaves to floating
  JAX arrays so Diffrax's equinox `filter_jit` cache hits across draws with
  plain `{str: float}` dicts (`fix/prepare-box-float-params`, PR #16).

## [0.2.0a2] — 2026-09-20

Tag: [`v0.2.0a2`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a2)

### Highlights

- **Diffrax `run()` JIT cache.** Repeated `CompiledModel.run()` calls with the
  same save plan and solver settings now hit equinox's `filter_jit` cache. The
  Diffrax backend keeps process-stable equinox Modules for the vector field and
  `SubSaveAt` callbacks, and reads prepared parameters from Diffrax `args`, so
  a parameter draw no longer forces a recompile. On the SIR Euler 200-step
  probe this is one cold compile, then warm solves on the order of **1000×**
  faster.

### Added

- Rate-tree math (`tanh`, `clip`, `pow` and friends) that evaluates a
  parameter-only expression and can also scale a saved `Output`
  (`feat/rate-math`).
- A batched table interpolator so a per-age or yearly series is one node, not a
  rebuilt gather on every vector-field call (`feat/table-interp`).
- Example notebooks rewritten as readable user gates: summer2-style prose, a
  titled plot of each claim, and an assertion of the same claim
  (`docs/example-notebook-style`).
- Downstream smoke CI that installs summer4 from the git tag into a scratch
  pixi project (`chore/downstream-smoke-ci`).

### Fixed

- Diffrax `run()` rebuilt `ODETerm` / `SubSaveAt` callables on every call,
  keyed by Python identity, so equinox never reused a compiled solve
  (`fix/diffrax-run-jit-cache`, PR #13).

## [0.2.0a1] — 2026-09-18

Tag: [`v0.2.0a1`](https://github.com/monash-emu/summer4/releases/tag/v0.2.0a1)

First pinnable release of the flows stack on `main`: compartment taxonomy,
`FlowModel` / `CompiledModel`, results (`SavePlan`, `Result`, `Output`),
Diffrax solvers, epidemiology (`ForceOfInfection`, `MixingMatrix`),
time-varying rates, stratification, and honest packaging (JAX as a core
dependency; `frames` extra for polars / pyarrow).
