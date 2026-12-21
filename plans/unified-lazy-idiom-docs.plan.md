# Unified lazy idiom: documentation and acceptance notebook

Implements Step 44 of `plans/phase-m-revised.plan.md`; notebook: 27 (`examples/notebooks/27-unified-lazy-idiom.ipynb`)

Documentation only: nothing under `src/` or `tests/` changes.

## Deviations

- **Section C builds its posterior with a short MAP fit and a short NUTS run** (one chain, 150
  warmup and 100 draws on a five-point SIR calibration), then `posterior_runs(sampled, n=None)`.
  `tests/test_posterior_runs_non_series.py` hands `posterior_runs` a dict of fixed draws; a real
  posterior shows the same path users take. The notebook runs in about 6 s.
- **Section A demonstrates the slot rules at run time for three slots** (flow rate, initial
  population, `OutputSet` entry). The likelihood scale is not demonstrated at run time: `Normal(sd=Time())`
  is accepted when built and fails only when the scale is first read, so it appears in section F only.
- **Section F writes each program to a temporary file** instead of `mypy.api.run(["-c", code])`:
  the project's `[tool.mypy] packages = ["summer4"]` conflicts with `-c`. The repo root is found by
  walking up from the current directory to the folder with `pyproject.toml` and `src/summer4`; the
  notebook changes into it for the call (the config's `mypy_path = "src"` is relative) and back.
  If `mypy` cannot be found it prints one line and goes on.
- **Mistake 3 goes through a variable** (`scale = exp(Time())`; `Normal(sd=scale)`), so the error names
  the slot's argument and its stage; written inline, mypy reports the error on `exp(...)` instead.
- **`docs/dev/rate-expressions.md`**: the section *Could we have a better compute graph?* is replaced
  by *The unified idiom*. Its three options (a), (b), (c) are condensed to one paragraph *What was
  ruled out*, because (b) is now built. One sentence in the `OutputSet` paragraph above it said a
  post-op on a run- or step-stage expression raises; since step 53 only a constant does, so it was
  corrected. The three warts are the plan's; the further gaps from the CHANGELOG are listed after them.
- **`docs/dev/run-stages.md`**: besides the post stage and `eval_post`, R2 no longer mentions
  initial-population callables (removed in step 48), and the post row of the classification table,
  which said no node has that stage yet, lists the four post nodes.
- **Guide notebooks.** `03-rates.ipynb` has no spelling that Phase M replaced, so it is unchanged.
  `04-derived-outputs.ipynb` keeps step 53's section as it was and gains one markdown cell, *What
  the idiom does not cover*, before *Things to try*.
- **No notebook index or toctree** lists example notebooks (a search of `docs/` and `examples/` for
  `26-lazy-idiom-bridges` finds only `docs/dev/roadmap.md`), so nothing else lists notebook 27.
- **Notebook 27 is committed without outputs**, like the other example notebooks
  (`pixi run check-notebooks`). Its cells have ids; code cells have `execution_count: null`.
- **CHANGELOG**: the phase entry is the first bullet under Unreleased / Added; the per-step entries
  are unchanged.
- The notebook source was generated from a plain-text file with a standard-library script run by the
  system `python3` (JSON only; no project code), then executed on the laptop.

## What the reviewer should look at in notebook 27

- **A.** The stage table: each expression's `rate_stage`; the slot table: only a post expression in a
  flow rate and `Time()` in an initial population are refused, with the library's own messages.
- **B.** Three plots: the saved cumulative exposure, the operators on a save spec and on `outputs.ref`,
  and the post-op on a combined output, each on top of its NumPy hand-built twin.
- **C.** R0 from `posterior_runs` lies on `infection / recovery` of the same draws; the array and series
  names print; the quantile table of R0 brackets 3.5.
- **D.** Two outputs from one `defer` match their hand-built series; the call counter prints 1.
- **E.** Three saturation values give ordered epidemic curves from one compiled model; the printed
  gradient with respect to `k` is not zero.
- **F.** mypy's own output for three one-line mistakes, one error each, with the stage in the message;
  nothing is executed.

## Fix round 1

Wording corrections from the claim-by-claim review (docs and notebooks only; nothing under `src/` or `tests/`):

- Phase M's range is "roadmap steps 36 to 44, 53 and 54" in `rate-expressions.md`, notebook 27 (twice) and the CHANGELOG.
- `rate-expressions.md`: parameters, time, state and `outputs.ref(...)` are `RateOps`; a save spec becomes a `Saved` leaf once an operator, NumPy function or post-op is applied.
- CHANGELOG: `derived_fn` / `derived_refs` went in steps 40 and 41, InitialPopulation callables in step 48; `eval_closed` raises when called.
- A post-op on any parameter-only (run-stage) expression raises `TypeError` at run time (`Param("b").rolling(7)`); mypy does not catch it. Reworded in `rate-expressions.md` (twice) and the CHANGELOG.
- `rate-expressions.md` "What it leaves out": added the interpolation or pulse node that also reads outputs (`OutputSet._lift` `TypeError`); the post-op list now includes `between`, `reduce_by`, `resample`; item 3 of the recommendation stands alone.
- `run-stages.md`: `defer` overloads described (a save-spec argument gives `Defer[Post]`), the typing gaps now match the CHANGELOG, `eval_post` shows `stages=`.
- Notebook 27: run time, "can be learned (it has a gradient)", five outputs saved and four compared, "separate named output", save spec and post-op defined in section B; unused `Everything` and `InitialPopulation` imports and the duplicate `PropertyData` import removed.
- `docs/roadmap.md`: "refuses ... with a clear message" (no claim about when). Guide notebook 04: plain lead-in for "What the idiom does not cover".
