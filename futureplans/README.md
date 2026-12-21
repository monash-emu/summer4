# Future plans (deferred gotchas)

Short, agent-written notes about problems or risks spotted while building a
feature plan or reviewing code, when fixing them is **out of scope for the
current branch**.

This is not the design-plan archive (`plans/`). Notes here are reminders:
jaxpr/XLA compile-time traps, sharp edges, and follow-up refactors. Promote a
note into `plans/<slug>.plan.md` when it becomes scheduled work.

## Conventions

- One concern per file; prefer a stable slug (`state-ledgers-flow-integral.md`).
- Link to concrete symbols or paths (`Output.integrate_intervals`,
  `src/summer4/results/output.py`).
- Say what is wrong today, why it hurts (e.g. jaxpr size ∝ T), and what a fix
  should look like.
- Agents: read this folder when planning; append or update notes when you flag
  something for later. See `AGENTS.md` (§ Future plans, § JAX).

## Notes

- [`multi-model-stacked-and-declarative.md`](multi-model-stacked-and-declarative.md) —
  vmapped members of one structure, and declarative hierarchical priors (after step 50).
- [`hierarchical-centring-diagnostics.md`](hierarchical-centring-diagnostics.md) —
  centred vs non-centred hierarchies (the funnel) and automated checks for it.
- [`mcmc-chunk-recompile.md`](mcmc-chunk-recompile.md) — **resolved**: `sample_until`
  maps chains through a cached `pmap` / `jit(vmap)`, so later chunks do not recompile.
- [`posterior-predictive-observation-noise.md`](posterior-predictive-observation-noise.md)
  — `posterior_runs` / `wf.plot_ribbons` show trajectory bands, not
  posterior-predictive intervals; likelihoods cannot be sampled.
- [`posterior-runs-calendar-axis.md`](posterior-runs-calendar-axis.md) —
  `PosteriorRuns.times` drops the `Epoch`, so calibration figures use model time.

- [`state-ledgers-flow-integral.md`](state-ledgers-flow-integral.md) — opt-in
  exact flow accumulation via `State.ledgers` (post-hoc trapezoid is not the
  solver's own integral); Kiribati screening evidence (`CX57`).
- [`bayesian-model-forward-mode.md`](bayesian-model-forward-mode.md) — a forward-mode
  `BayesianModel` for `Diffrax(adjoint=ForwardMode())` solves (Kiribati W6, `CX59`).
- [`optimize-start-mapping.md`](optimize-start-mapping.md) — map `wf.optimize` starts other
  than by `vmap` (Kiribati W7, `CX60`).
- [`mcmc-run-save-load-tail-ess.md`](mcmc-run-save-load-tail-ess.md) — `MCMCRun.save` / `load`
  and tail ESS in `StopRule` (Kiribati W8, `CX61`).
- [`bayesian-model-coordinate-map.md`](bayesian-model-coordinate-map.md) — a joint coordinate
  map on `BayesianModel` (Kiribati W9 and W11, `CX62`).
- [`sa-multichain-init.md`](sa-multichain-init.md) — `bm.sample("sa", num_chains>1)`
  fails in numpyro's vectorised SA init.
- [`per-model-dtype.md`](per-model-dtype.md) — the number width is process-wide
  (`jax_enable_x64`); a per-model `compile(dtype=)` and a separate likelihood width.
- [`trace-plot-backend-coupling.md`](trace-plot-backend-coupling.md) —
  `Output.plot` hardcodes matplotlib and forwards backend-specific kwargs.
- [`foi-unstratified-dummy-pop.md`](foi-unstratified-dummy-pop.md) —
  **resolved**: `ForceOfInfection(group_by=None)` is the whole population.
- [`foi-dummy-pop-docs-migration.md`](foi-dummy-pop-docs-migration.md) —
  published pages still teach the dummy `pop` property.
- [`foi-multi-property-mixing.md`](foi-multi-property-mixing.md) —
  `ForceOfInfection.group_by` is one property; multi-axis mixing is homogeneous
  after further `stratify`.
- [`foi-susceptibility-surface.md`](foi-susceptibility-surface.md) —
  infectiousness has `ForceOfInfection(infectiousness=...)`; susceptibility does not.
- [`next-generation-matrix-r0.md`](next-generation-matrix-r0.md) —
  unstratified $R_t$ is ported; no next-generation-matrix / spectral $R_0$ helper.
- [`propertydata-dense-unstack.md`](propertydata-dense-unstack.md) — opt-in
  reshape of a dense Cartesian `PropertyMap` from a flat last axis to
  `(age × state × …)` (not first-class multi-axis `PropertyData`).
- [`derived-fn-blocks-hoisting.md`](derived-fn-blocks-hoisting.md) — R3: a
  `derived_fn` makes every `FieldRef` step-stage and disables param hoisting.
  Scheduled: roadmap steps 39 and 41 (`plans/unified-lazy-idiom.plan.md`).
- [`rates-maximum-ndarray-inconsistency.md`](rates-maximum-ndarray-inconsistency.md)
  — `rates.maximum(rate, ndarray)` raises while `np.maximum(rate, ndarray)`
  builds a node.
- [`mixing-matrix-per-call-normalisation.md`](mixing-matrix-per-call-normalisation.md)
  — `MixingMatrix.resolved_matrix` re-normalises FieldRef matrices every step.
- [`adjustment-expanding-arrays.md`](adjustment-expanding-arrays.md) — evaluate
  adjustment chains over unique value combinations (summer3proto `polarized`)
  instead of folding over every edge; benchmark-gated.
- [`tb-scale-euler-xla-simplifier.md`](tb-scale-euler-xla-simplifier.md) —
  TB-scale euler `run` hits an XLA algebraic-simplifier stuck loop (~1 s/run
  even when warm); dopri5 does not.
- [`vf-gather-and-mul-followups.md`](vf-gather-and-mul-followups.md) — after
  fused compartment scatters: src-gather fusion tried and reverted (AD
  slice→pad); remaining rate-alignment / FOI gathers; mul bucket is not a
  missing matmul.
- [`nuts-gate-test-flaky.md`](nuts-gate-test-flaky.md) — the step-47 gate test
  `test_gate_recommended_run_converges_on_every_element` flakes across CI runners.
- [`guide-on-ramp-sharp-edges.md`](guide-on-ramp-sharp-edges.md) — fifteen
  places (the Euler default is done) a modeller trips writing the new guide (no rate-as-output, two-call outputs, `side=`,
  hidden `Data`/`timevarying`, `Poisson` mean default, …).
- [`euler-backend-slow.md`](euler-backend-slow.md) — on the mini, Euler at the documented `dt` is
  20–30x slower per run than adaptive Tsit5; profile `euler_backend.py`. Also: should the tuning
  pilots keep `chain_method="vectorized"`?
- [`parallel-chains-diffrax-grad.md`](parallel-chains-diffrax-grad.md) — `chain_method="parallel"`
  fails with gradients through adaptive diffrax on JAX >= 0.11, so `"auto"` stays vectorized (`CX45`).
- [`output-expr-comparisons.md`](output-expr-comparisons.md) — no `<`, `==` or `np.where` on
  output expressions; wait for the smooth-interpolators design (step 53).
- [`output-expr-array-functions.md`](output-expr-array-functions.md) — `np.sum` and `np.cumsum`
  of an output expression raise `TypeError`; use the post-ops (step 53).
- [`saved-expr-multi-property.md`](saved-expr-multi-property.md) — a saved expression grouped by
  two properties, or per compartment or per edge, is refused (step 53).
- [`posterior-runs-non-series-outputs.md`](posterior-runs-non-series-outputs.md) —
  **resolved**: `posterior_runs` keeps time-free and array outputs in `PosteriorRuns.arrays` (step 54).
