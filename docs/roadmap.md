# Roadmap

This page says what summer4 does today, which older ways of writing a model are still
available but on their way out, and what is coming next. The detailed, step-by-step plan
is kept in the [project roadmap on GitHub](https://github.com/monash-emu/summer4/blob/main/docs/dev/roadmap.md).

## What summer4 does today

The guide builds up one model at a time:

- {doc}`guide/01-basic-model` builds a small SIR model with compartments and flows, runs it and plots the result.
- {doc}`guide/02-flow-types` covers transition, entry and exit flows, and how parameters set their rates.
- {doc}`guide/03-rates` shows the kinds of rate you can write: parameters, time, arithmetic, mathematical functions, your own functions, and tables of values.
- {doc}`guide/04-derived-outputs` derives new quantities from a run, such as totals, counts over time, integrals and cumulative sums.
- {doc}`guide/05-stratification` splits compartments into groups such as age or risk bands, with flows between the groups.
- {doc}`guide/06-mixing` adds ageing and mixing matrices, so that infection depends on who mixes with whom.
- {doc}`guide/07-initial-population` sets how many people start in each compartment, including shares that depend on parameters.
- {doc}`guide/08-calibration` fits parameters to observed data with a Bayesian model and a best-fitting (MAP) estimate.
- {doc}`guide/09-predator-prey` builds a Lotka–Volterra model with a separate flow for each birth, death and predation process, to show that summer4 is not only for epidemics.

The textbook chapters show the same ideas applied to fuller models.

Rates and outputs are written in one way (Phase M, finished):

- **One expression type for rates and outputs.** `Param`, `Time()`, `Reduce(...)`, the save specs (`Compartments(...)`, `FlowMass(...)`) and `outputs.ref(...)` combine with the same arithmetic, NumPy functions and `defer`. Any expression can be saved as an output.
- **Three stages.** An expression is read at run start (parameters), at every step of the solve (time, state, flows) or after the solve (outputs). A place that takes an expression refuses a stage that comes too late with a clear message, and mypy reports the same mistake before the code runs.
- **More after the solve.** `cumulative_integral()` and the other output verbs work on any expression that changes over the run, a save spec takes operators (`2 * FlowMass("infection")`), and one `defer`red function can return several outputs, read with `field_refs`.
- **Outputs from parameters alone.** `outputs["r0"] = Param("beta") / Param("gamma")` is an output, and `posterior_runs` returns it, and any time-free output, for every posterior draw (`PosteriorRuns.arrays`).
- **Custom force of infection with parameters.** `ForceOfInfection(kind=custom_kind(fn, Param("k")))` passes parameters to your shape, so they can be learned.

After calibrating, `summer4.epi.calibration.workflow` draws the results:

- **Figures of the results.** Many fitted or sampled runs as overlaid lines (`wf.plot_spaghetti`), quantile ribbons with the observed targets on top (`wf.plot_ribbons`, `wf.add_targets`), each scenario's effect against a baseline (`wf.plot_scenarios`), and the design, optimisation and MCMC chains (`wf.plot_design`, `wf.plot_optimisation`, `wf.plot_chains`).

Not covered yet: comparisons and `np.where` on expressions, `np.sum` or `np.cumsum` of an output, a lazy peak, and a saved expression grouped by more than one property. Each is recorded as a future plan in the repository.

## Still here, on the way out

Nothing is on the way out: every older way of writing a model has been removed or replaced.

## Coming next

- **Track G (steps 16 to 19)** will add susceptibility to the force of infection, contact-survey matrices, and textbook chapters 15 to 19.

For the full plan, see the [project roadmap on GitHub](https://github.com/monash-emu/summer4/blob/main/docs/dev/roadmap.md).
