Implements Step 54 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44

Deviations:

- `_split_names` classifies the kept names in `run_posterior` from the first-draw probe it already
  evaluates un-vmapped (once per scenario), and passes `names` (series) and `array_names` to
  `_run_scenario_draws`, instead of classifying inside it. Same evaluation, no second one.
- `_run_scenario_draws` returns `(series_block, arrays)`; its private signature gains `array_names`.
- Every scenario must have the same series and array split, else `ValueError` (as for output names).
- With no series at all, the time grid comes from `probe.times` and the series block is empty.
- `array_quantiles` returns a dict scenario -> frame (like `quantiles`), indexed by the float `q`
  values (index name `q`), one column per array output.
- `PosteriorRuns` has no save/load or conversion methods, so `arrays` has nothing to round-trip;
  the class docstring says so.
