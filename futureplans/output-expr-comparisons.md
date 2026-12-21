# Comparisons and `np.where` on output expressions

**Status:** open. Not scheduled. Left out of step 53 (`plans/phase-m-revised.plan.md`) on purpose.  
**Where:** `RateOps` in `src/summer4/flows/rates.py` (no `__lt__`, `__eq__` and so on),
`dispatch_array_function` in `src/summer4/flows/algebra.py` (five functions only),
`eval_post` in `src/summer4/results/expr.py`.

## Problem

A modeller who has `outputs.ref("prev")` may write `outputs.ref("prev") > 0.1` or
`np.where(outputs.ref("prev") > 0.1, a, b)` (a threshold, a switch). Neither builds a
node: `RateOps` defines no ordering operators (so `==` stays the dataclass identity that
save specs, cache keys and tests rely on), and `np.where` is not one of the five NumPy
functions the dispatch accepts.

A hard comparison is also the wrong primitive for a rate that is differentiated through
(`jax.grad` of a step is zero almost everywhere), so adding `>` and `where` as bare nodes
would invite expressions that run but give no gradient to calibrate with.

## Done looks like

Decide with the smooth-interpolators design (`futureplans/smooth-interpolators/`): one
smooth switch node (a sigmoid with a sharpness, like `Interp(kind="sigmoidal")`) rather than
a Boolean one, spelled so a modeller does not need `==`. Only then add the spelling on
`RateOps`, stage it like `BinOp`, and give `eval_post` the same value after the solve.
