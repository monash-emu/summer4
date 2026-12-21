# `np.sum`, `np.cumsum` and other array functions on output expressions

**Status:** open. Not scheduled. Left out of step 53 (`plans/phase-m-revised.plan.md`) on purpose.  
**Where:** `dispatch_array_function` in `src/summer4/flows/algebra.py`;
`RateOps.__array_function__` in `src/summer4/flows/rates.py`;
`_PostOpChain.__array_function__` in `src/summer4/results/plan.py`.

## Problem

Elementwise NumPy ufuncs work on an output expression (`np.exp(outputs.ref("inc"))`,
`np.exp(FlowMass("inf"))`), and so do `np.maximum`, `np.minimum`, `np.power`,
`np.absolute` and `np.clip`. Reductions and reshapes do not: `np.sum(outputs.ref("inc"))` and
`np.cumsum(FlowMass("inf"))` raise `TypeError` ("no implementation found"), the same error for
a ref and for a save spec. The post-op methods already cover the meaningful cases on an
`Output` (`sum_by`, `cumsum`, `cumulative_integral`, `integrate`), and each knows which axis
is time and which carry the property map.

An open `__array_function__` would claim every reduction without that knowledge, and `np.sum`
over an `Output` has no single answer (all axes? time only?).

## Done looks like

Either keep refusing (and say in the error to use `.sum_by()` / `.cumsum()` / `.integrate()`),
or map a short, named list of NumPy reductions onto the matching post-ops with the axis
spelled out, each with a test against the `Output` method.
