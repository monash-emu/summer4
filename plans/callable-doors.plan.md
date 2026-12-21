Implements Step 42 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44.

## Migrated call sites

Bare callable `ForceOfInfection(kind=...)` passed in tests, now `kind=custom_kind(...)`. Assertions unchanged.

- `tests/test_epi_foi.py::test_custom_kind_reimplements_frequency`: `build(as_freq)` to `build(custom_kind(as_freq))`; `custom_kind` imported.
- `tests/test_foi_whole_population.py::test_custom_kind_receives_ungrouped_rates`: `kind=freq` to `kind=custom_kind(freq)`; the statement wrapped over three lines for the 100-column limit; `custom_kind` imported in the parenthesised `summer4.epi` import.
- `tests/test_epi_generalised.py::test_exponent_rejected_for_other_kinds`: `kind=as_freq` to `kind=custom_kind(as_freq)`; still raises "only valid with" because the exponent check applies to every non-`GENERALISED` kind.
- `tests/test_named_callables.py::_build_foi`: `kind=_maybe_named(as_freq, name)` to `kind=custom_kind(_maybe_named(as_freq, name))`; the digest-by-name behaviour is unchanged.

Checked and not migrated: `examples/notebooks/09-epi-models.ipynb` (`kind=kind` passes only `FOIKind` members), and every `kind="frequency"` / `kind="density"` string in `docs/` and `examples/`. `docs/releases.md` and `docs/evaluation/coverage-ledger.md` mention `ForceOfInfection(kind=...)` only in historical prose and were left alone.

## Deviations

1. `src/summer4/flows/rates.py`: the `Named` docstring sentence that lists "the `kind` of a `ForceOfInfection`" was not updated. Do item 2 asks for it, but `rates.py` is not in the step's **Files** line, so the worker did not edit it. The sentence is now slightly inaccurate; the orchestrator decides whether to fix it in this step or a follow-up.
2. `ForceOfInfection` has no `__post_init__`. The kind handling the step names lives in `__init__`, which is where the change was made.
3. `CX11`'s evidence anchor was `src/summer4/epi/infection.py::is the custom path`, which does not name a symbol. It now reads `src/summer4/epi/infection.py::class custom_kind`, and the fix text is in the "Done in step 42" form the other done rows use.
4. `CX33` was set to `done` with fix text "Done in step 48 (callables removed; step 42 confirmed the row)": the callables now raise `TypeError` in `src/summer4/flows/initial.py`. The row's evidence anchor was left as it was.
5. `docs/roadmap.md`: the table lost its only row, so the table and the two-paragraph lead-in that described its rows were replaced by one sentence ("Nothing is on the way out: every older way of writing a model has been removed or replaced."). The step asked for only the table to be replaced; the lead-in would otherwise have said that these ways still work.
6. `tests/test_epi_custom_kind.py` was written as a new file. It has no `# type: ignore`; the `kind` parameter of its helper is typed `Any`.

- `src/summer4/flows/rates.py`: the `Named` docstring sentence on FOI kinds was updated by the orchestrator (Do 2), outside the Files line.
