# Smooth interpolators: one factory, two choices

Status: design proposal (2026-12-01). Promote to `plans/smooth-interpolators.plan.md` when scheduled.

## What is wrong today

- `InterpKind` offers `linear` (C0), `step` (discontinuous) and `sigmoidal`. The sigmoidal
  (`_norm_sigmoid`, `src/summer4/flows/compiled.py`) is rescaled so its ends land on 0 and 1, which
  leaves a nonzero slope at every knot. As a fraction of the segment's linear slope:
  sharpness 1 → 0.96, 5 → 0.41, 10 → 0.067, 20 → 0.0009. At the default it bends at every knot
  almost as much as `linear`.
- The diffrax backend's `PIDController` gets no `jump_ts`, so each bend in a rate makes the step
  controller reject steps. The accepted-step count then changes in jumps as parameters move, which
  shows up as gradient noise at the level of `rtol`.
- Users who need C1 (the renewal model's cosine sections) write their own, and the next request
  (splines, monotone, C2) would add more kinds.

When does this matter for NUTS? If only the knot *values* are parameters, every scheme below,
`linear` included, is linear in the values, and the ODE integrates over time. The log-density is then
smooth in θ, and the cost is solver noise only. It matters directly when **breakpoints** are
parameters (breakpoints are rate expressions, so they can be), when the interpolant enters the
likelihood without passing through the ODE, and on the fixed-step Euler backend, where a `step`
evaluated on a fixed grid is piecewise constant in its breakpoint (gradient exactly zero).

## Proposal

Every common smooth interpolant is a **piecewise Hermite polynomial**: on each segment the curve
is fixed by its value and its first `k` derivatives at both ends. Two independent choices describe all
of them:

1. **`order`** ∈ {0, 1, 2}: how many derivatives match at the knots, so the curve is C^order in its
   argument. The segment basis follows from it: linear, cubic or quintic Hermite.
2. **`derivs`**: how the knot derivatives are chosen, a *rule* `(xs, ys, order) -> array (order, n)`.
   It's a plain function, so users can write their own; four ship with summer4.

```python
from summer4 import interp

curve = interp.Hermite(order=2, derivs=interp.centred)   # reusable, hashable spec
beta = curve(Time(), breakpoints, values)                 # -> RateOps node
cdr = data.interp(curve)                                  # TableData takes the same spec
own = curve(Time(), breakpoints, values, derivs=[...])    # or explicit derivative expressions
```

No other kinds are added. Named schemes become a table in the docs, not API:

| Familiar name | Spec | C^k in t |
|---|---|---|
| linear | `order=0` | 0 |
| smoothstep (polynomial twin of cosine sections) | `order=1, derivs=flat` | 1 |
| smootherstep | `order=2, derivs=flat` | 2 |
| Catmull-Rom (non-uniform) | `order=1, derivs=centred` | 1 |
| local C2 (no global solve) | `order=2, derivs=centred` | 2 |
| natural cubic spline | `order=1, derivs=spline` | 2 |
| shape-preserving (PCHIP-like) | `order=1, derivs=monotone` | 1 |

`step` stays a separate kind (it's not interpolation), and `sigmoidal` stays for summer2 parity,
documented as C0. The renewal model's cosine is not a Hermite polynomial: smoothstep has the same
end conditions (C1, flat knots) and differs from it by at most 1.0% of a segment's rise. Exact parity
would need its own blend, which is the kind of special case this design avoids.

### The four shipped rules

- **`flat`**: all derivatives zero. Local and linear in the values. The curve pauses at every knot,
  which acts as a hidden prior when knots are dense (random walks).
- **`centred`**: three-point non-uniform finite differences (second derivatives by differencing the
  first). Local and linear in the values. Can overshoot.
- **`spline`**: derivatives from the global continuity system. For `order=1` it's the natural cubic
  spline's tridiagonal solve (`jax.lax.linalg.tridiagonal_solve`), and the result is C2. Linear in the
  values, but not local, and it can overshoot. `order=2` (quintic spline) is deferred.
- **`monotone`**: a *smooth* limiter, `m = d0·d1·(d0+d1) / (d0² + d1² + ε)` over the neighbouring
  secants `d0, d1`. It equals `d` when they agree and is 0 when either is 0. When they share a sign,
  |m/d| ≤ 1.207, inside the Fritsch–Carlson monotone region, so there is no overshoot between
  same-sign secants. At a local extremum it leaves a small slope, so the overshoot is slight, not zero.
  The classic PCHIP limiters switch on the sign of the secants, which is a kink in the values, and the
  Hessian is discontinuous there; that's why they're not used.

Positivity should come from composition, not a rule: `exp(curve(t, bps, log_values))`.

### Smoothness each choice guarantees

| Rule | in t | in values | in breakpoints |
|---|---|---|---|
| `flat`, `centred`, `spline` | C^order | C∞ (linear) | C^order |
| `monotone` | C^order | C∞ (with ε > 0) | C^order |

Breakpoint smoothness follows from t smoothness: moving a knot past `t` is locally the same as moving
`t` past the knot. **Hessian-friendly** therefore means `order=2` (any rule), or `order=1` with
`spline`. This is necessary but not sufficient: second derivatives through an adaptive diffrax solve
stay noisy at about `rtol`.

## How it fits summer4

- **Two nodes.** `KnotDerivs(rule, breakpoints, values, order)` depends on parameters only, so it
  hoists at run start under the existing rule (`docs/dev/run-stages.md`, R3/R4). Rule cost is paid
  once per draw, not once per vector-field call; with constant knots it folds to a constant.
  `HermiteInterp(arg, breakpoints, values, derivs, order)` is the per-step evaluation:
  `searchsorted`, local `u`, Hermite basis scaled by `Δx^j`, vectorised over table columns like the
  current `linear` path, so the program doesn't grow with knots.
- **Rule identity.** A rule is a callable, which follows `AGENTS.md` "accept objects, not
  `kind=` strings". `__rate_bytes__` needs a stable key: `__module__.__qualname__` for functions, or
  `rule.__rate_bytes__()` when a rule carries settings (`monotone(eps=…)`). Open: should lambdas be
  refused?
- **`linear` = `Hermite(order=0)`** under the hood, so there is one evaluator. `InterpKind.LINEAR` keeps
  its digest for cache compatibility.
- **Solver and calibration hooks** read each node's `continuity`:
  - Diffrax passes constant breakpoints of `order=0` and `step` nodes as `jump_ts`.
  - The Euler backend and gradient samplers warn when a C0 or `step` node has parameter breakpoints.
- **Ends.** Outside the knots the value clamps. A clamp joins smoothly only when the end derivatives
  are zero, so every rule zeroes them at the two end knots (option: `ends="extend"`, linear at the end
  slope, C1).

## Calibrated steps and windows: `interp.ramp`

Comparison page with figures and an experiment: <https://claude.ai/artifact/JkxnHPfXMdCcaVhNToPhLZ>
(scripts in `smooth-interpolators/`). An SIR model with daily Poisson incidence calibrates the start of
a window `start < t < end`:

- **Hard window:** autodiff gives exactly 0 for `∂LL/∂start` under diffrax (Tsit5,
  `PIDController(rtol=1e-6, atol=1e-9)`) and under fixed-step Euler.
- **Hard window with `jump_ts=[start, end]`** (traced): autodiff matches finite differences, because the
  step boundary moves with the parameter. The likelihood itself is still kinked at every observation
  time: the jump's term lands in one bin, and when the start crosses a day boundary it moves to a bin
  with a different residual weight. In this example the likelihood also had two local maxima.
- **Smooth windows** (logistic, or order-1/2 ramps, width 7 days): autodiff matches finite
  differences on both solvers, and the likelihood is smooth with one peak.

So the factory gains one primitive, `interp.ramp(arg, at, width, order)`: the two-knot `flat`
Hermite (smoothstep at order 1, smootherstep at order 2), with `at` and `width` as rate expressions.
Steps and windows are arithmetic on ramps, not new kinds:

- **Staircase:** `v0 + Σ (v_i − v_{i−1}) · ramp(t; b_i, w)`. It's valid in any order of `b_i`, unlike
  a `flat` Hermite on doubled knots `b_i ± w/2`, which breaks when a sampler crosses them.
- **Window:** `ramp(t; start, w) · (1 − ramp(t; end, w))`. It stays in [0, 1] and shrinks smoothly as
  `end → start`.

This also replaces sigmoidal's high-sharpness use, with a calibratable width centred on the change
time rather than the segment midpoint.

Independently of the factory, the diffrax backend should gather the breakpoints of every C0 node
(`step`, `linear`) into `jump_ts`, and calibration should warn when a `step` node's breakpoints are
parameters.

The comparison also argues for a **bounded default rule** (`flat` or `monotone`). In the policy-like
example `spline` and `centred` overshoot (a CDR-like input above 1.0, and a sag below both neighbouring
knots), while cosine, sigmoidal, `flat` and `monotone` stay between neighbouring knots.

## Worked examples and the glue they needed

The comparison page's sections 9–11 run three examples on plain JAX, diffrax and numpyro with a
reference module (`smooth-interpolators/smooth.py`, `examples.py`): a random-walk Rt, a calibrated
intervention window, and interpolated input data. NUTS used two chains of 200 warmup and 200 draws, max
tree depth 6 (`examples_*.json` holds the diagnostics):

- **Intervention:** with a hard calibrated window, both chains stayed at their starting values (start
  R-hat ≈ 2000). With `jump_ts` they mixed (ESS 282, 21 leapfrog steps per draw). An order-2 ramp of
  fixed width mixed in 10 leapfrog steps per draw. A calibrated width is weakly identified by daily
  data (ESS 2 in 200 draws), and with a plain log-normal site `init_to_uniform` started it below one
  day, where it stuck; write it non-centred (`7·exp(0.4·z)`).
- **Random-walk Rt (11 knots):** with a diagonal mass matrix the walk did not mix (tree-depth cap,
  R-hat > 2): not with any of the four interpolants on Poisson data with about 10⁴ cases a day, and not
  with order 2 on the final negative-binomial data. `dense_mass=True` fixed it. Linear without jump times
  cost 96 solver steps per solve (49 rejected) and mixed worst; linear with `jump_ts`, cosine and
  centred order 2 took 47–57. Cosine's posterior Rt visibly pauses at each knot.

What summer4 would need beyond the nodes above:

- **Array-valued knot values.** `Hermite(...)(Time(), KNOTS, Param("log_rt"))` with one array
  parameter, so a random walk built in `prepare_fn` feeds the interpolant directly.
- **`jump_ts` from C0 nodes.** In diffrax 0.7 the place for it is
  `diffrax.ClipStepSizeController(controller, jump_ts=…)`; the backend should wrap the user's
  controller rather than replace it. Linear input data without it cost 97 steps (49 rejected)
  against 45 (6 rejected) with it in the input-data example.
- **Failed solves are rejected draws.** Already done: the diffrax backend uses `throw=False` and
  `BayesianModel` maps a non-finite log-likelihood to −1e30. Plain diffrax plus numpyro needs the
  same (`solver_guard`); the first attempt at the random-walk example aborted on `max_steps`.
- **Ordering helpers.** Calibrated Hermite knot times must stay sorted, and staircase change times
  should be ordered for identifiability (label switching), for example as a Dirichlet split of the
  interval in `prepare_fn`.
- **Scale maps instead of bounded special cases.** Use log for rates and logit for proportions;
  `Data.interp(spec)` composes with `exp` and a logistic built from rate expressions.

## Tests a plan should carry

- Continuity: `jax.grad` / `jax.hessian` in t and in a breakpoint, taken just either side of every
  knot, agree to tolerance for the claimed order (and visibly disagree for `linear`).
- Reference values: `centred`, `spline` and `flat` against `scipy.interpolate.CubicHermiteSpline` /
  `CubicSpline(bc_type="natural")` with the same derivatives.
- `monotone` never leaves the [min, max] of same-sign neighbouring values.
- `compile(hoist=False)` gives identical results (R4). Equal specs share a jit-cache entry; different
  rules do not.

## Open questions

1. Is `order=2, derivs=spline` (quintic spline, banded solve) worth having in v1, or does
   `order=2, centred` cover the Hessian case?
2. Should the default for a new `interp.Hermite()` be `order=1, centred` or `order=2, centred`?
3. Should `sigmoidal` be deprecated in favour of `order=1, flat`, which is what most users mean?
