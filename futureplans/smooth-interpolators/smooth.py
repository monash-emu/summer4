"""Smooth interpolation for gradient-based calibration: a runnable reference.

Pure JAX. This is what the proposed ``summer4.interp`` would do inside its rate nodes, written as plain
functions so it can be used with diffrax and numpyro directly today.

Pieces
------
- ``Hermite(order, derivs)``: a reusable interpolator spec; call it as ``spec(x, xs, ys)``.
- Derivative rules ``flat``, ``centred``, ``spline``, ``monotone``: ``rule(xs, ys, order) -> (order, n)``.
- ``ramp``, ``staircase``, ``window``: smooth replacements for step functions.
- ``with_jumps``: tell a diffrax step-size controller where an input is only C0.
- ``random_walk``, ``ordered_times``, ``window_times``: numpyro reparameterisations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp

Array = Any
Rule = Callable[[Array, Array, int], Array]

# --------------------------------------------------------------------------- derivative rules


def _secants(xs: Array, ys: Array) -> tuple[Array, Array]:
    h = jnp.diff(xs)
    return h, jnp.diff(ys) / h


def _pad(interior: Array) -> Array:
    """Zero derivatives at the two end knots, so clamping outside the range stays smooth."""
    z = jnp.zeros((1,), interior.dtype)
    return jnp.concatenate([z, interior, z])


def flat(xs: Array, ys: Array, order: int) -> Array:
    """All knot derivatives zero: smoothstep (order 1) / smootherstep (order 2) segments."""
    return jnp.zeros((order, xs.shape[0]), dtype=ys.dtype)


def centred(xs: Array, ys: Array, order: int) -> Array:
    """Derivatives of the parabola through each knot and its neighbours. Local; can overshoot."""
    h, s = _secants(xs, ys)
    m = _pad((h[1:] * s[:-1] + h[:-1] * s[1:]) / (h[:-1] + h[1:]))
    if order == 1:
        return m[None]
    c = _pad(2.0 * (s[1:] - s[:-1]) / (h[:-1] + h[1:]))
    return jnp.stack([m, c])


def spline(xs: Array, ys: Array, order: int) -> Array:
    """Clamped cubic-spline slopes (the C2 continuity system). Global; can overshoot. order=1."""
    if order != 1:
        raise NotImplementedError("spline is implemented for order=1 (cubic) only")
    h, s = _secants(xs, ys)
    n = xs.shape[0]
    lower = jnp.concatenate([h[1:], jnp.zeros(1)])  # sub-diagonal, row i+1 uses h[i+1]
    diag = jnp.concatenate([jnp.ones(1), 2 * (h[:-1] + h[1:]), jnp.ones(1)])
    upper = jnp.concatenate([jnp.zeros(1), h[:-1]])
    dl = jnp.concatenate([jnp.zeros(1), lower[:-1], jnp.zeros(1)])[:n]
    du = jnp.concatenate([upper, jnp.zeros(1)])[:n]
    rhs = _pad(3 * (h[1:] * s[:-1] + h[:-1] * s[1:]))
    m = jax.lax.linalg.tridiagonal_solve(dl, diag, du, rhs[:, None])[:, 0]
    return m[None]


def monotone(xs: Array, ys: Array, order: int, eps_rel: float = 1e-9) -> Array:
    """Smooth shape-preserving slopes m = d0 d1 (d0 + d1) / (d0^2 + d1^2 + eps). order=1."""
    if order != 1:
        raise NotImplementedError("monotone is implemented for order=1 only")
    _, s = _secants(xs, ys)
    d0, d1 = s[:-1], s[1:]
    eps = eps_rel * jnp.mean(s**2) + jnp.finfo(s.dtype).tiny
    return _pad(d0 * d1 * (d0 + d1) / (d0**2 + d1**2 + eps))[None]


# --------------------------------------------------------------------------- the interpolator


@dataclass(frozen=True)
class Hermite:
    """Piecewise Hermite interpolation: C^order in its argument, knot derivatives from ``derivs``.

    ``order=0`` is linear. ``ys`` may have trailing dimensions (one column per trait); the rule is
    applied along the knot axis. Outside the knots the value clamps to the end values.
    """

    order: int = 1
    derivs: Rule = centred

    def knot_derivatives(self, xs: Array, ys: Array) -> Array:
        """Run-stage work: depends on parameters only, so compute once per draw, not per step."""
        if self.order == 0:
            return jnp.zeros((0,) + ys.shape)
        flat_ys = ys.reshape(ys.shape[0], -1)
        d = jax.vmap(lambda col: self.derivs(xs, col, self.order), in_axes=1, out_axes=-1)(flat_ys)
        return d.reshape((self.order,) + ys.shape)

    def __call__(self, x: Array, xs: Array, ys: Array, D: Array | None = None) -> Array:
        xs = jnp.asarray(xs, dtype=jnp.result_type(float))
        ys = jnp.asarray(ys, dtype=jnp.result_type(float))
        if D is None:
            D = self.knot_derivatives(xs, ys)
        idx = jnp.clip(jnp.searchsorted(xs, x, side="right") - 1, 0, xs.shape[0] - 2)
        x0, x1 = xs[idx], xs[idx + 1]
        h = x1 - x0
        u = jnp.clip((x - x0) / h, 0.0, 1.0)  # clamp outside the knots
        y0, y1 = ys[idx], ys[idx + 1]
        if self.order == 0:
            return y0 + u * (y1 - y0)
        m0, m1 = D[0, idx], D[0, idx + 1]
        if self.order == 1:
            u2, u3 = u * u, u * u * u
            return (
                (2 * u3 - 3 * u2 + 1) * y0
                + (u3 - 2 * u2 + u) * h * m0
                + (3 * u2 - 2 * u3) * y1
                + (u3 - u2) * h * m1
            )
        c0, c1 = D[1, idx], D[1, idx + 1]
        u3, u4, u5 = u**3, u**4, u**5
        return (
            (1 - 10 * u3 + 15 * u4 - 6 * u5) * y0
            + (u - 6 * u3 + 8 * u4 - 3 * u5) * h * m0
            + (0.5 * u**2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5) * h * h * c0
            + (10 * u3 - 15 * u4 + 6 * u5) * y1
            + (-4 * u3 + 7 * u4 - 3 * u5) * h * m1
            + (0.5 * u3 - u4 + 0.5 * u5) * h * h * c1
        )

    @property
    def continuity(self) -> int:
        return self.order


# --------------------------------------------------------------------------- ramps, steps, windows


def ramp(t: Array, at: Array, width: Array, order: int = 2) -> Array:
    """0 before ``at - width/2``, 1 after ``at + width/2``: the two-knot ``flat`` Hermite."""
    u = jnp.clip((t - at) / width + 0.5, 0.0, 1.0)
    if order == 1:
        return u * u * (3 - 2 * u)
    return u**3 * (10 - 15 * u + 6 * u * u)


def staircase(t: Array, times: Array, levels: Array, width: Array, order: int = 2) -> Array:
    """``levels[0]`` before ``times[0]``, ``levels[i+1]`` after ``times[i]``; valid in any order."""
    times = jnp.atleast_1d(times)
    steps = jnp.diff(levels)
    return levels[0] + jnp.sum(steps * ramp(t, times, width, order))


def window(t: Array, start: Array, end: Array, width: Array, order: int = 2) -> Array:
    """1 between ``start`` and ``end`` with ramps of ``width``; stays in [0, 1] if end < start."""
    return ramp(t, start, width, order) * (1.0 - ramp(t, end, width, order))


# --------------------------------------------------------------------------- diffrax glue


def with_jumps(controller: Any, jump_ts: Array | None) -> Any:
    """Wrap a diffrax step-size controller so it steps exactly onto ``jump_ts``.

    ``jump_ts`` may be traced (calibrated breakpoints): the step boundary then moves with the
    parameter, and autodiff through a C0 input gives the right gradient.
    """
    import diffrax

    if jump_ts is None:
        return controller
    return diffrax.ClipStepSizeController(controller, jump_ts=jnp.atleast_1d(jump_ts))


# --------------------------------------------------------------------------- numpyro glue


def random_walk(name: str, n: int, *, loc: Any, scale: Any) -> Array:
    """Non-centred Gaussian random walk of ``n`` knot values: ``loc + scale * cumsum(z)``.

    ``loc`` and ``scale`` are numpyro distributions (sampled as ``name_loc`` and ``name_scale``).
    Sampling standard-normal increments avoids the funnel between the scale and the knots.
    """
    import numpyro
    import numpyro.distributions as dist

    first = numpyro.sample(f"{name}_loc", loc)
    sigma = numpyro.sample(f"{name}_scale", scale)
    z = numpyro.sample(f"{name}_z", dist.Normal(0.0, 1.0).expand([n - 1]).to_event(1))
    values = first + sigma * jnp.concatenate([jnp.zeros(1), jnp.cumsum(z)])
    return numpyro.deterministic(name, values)


def ordered_times(name: str, low: float, high: float, n: int) -> Array:
    """``n`` strictly increasing times in (low, high): a Dirichlet split of the interval."""
    import numpyro
    import numpyro.distributions as dist

    frac = numpyro.sample(f"{name}_frac", dist.Dirichlet(jnp.full(n + 1, 2.0)))
    return numpyro.deterministic(name, low + (high - low) * jnp.cumsum(frac)[:-1])


def window_times(name: str, start: Any, duration: Any) -> tuple[Array, Array]:
    """Start and end with end > start by construction (``end = start + duration``)."""
    import numpyro

    s = numpyro.sample(f"{name}_start", start)
    d = numpyro.sample(f"{name}_duration", duration)
    return s, numpyro.deterministic(f"{name}_end", s + d)


def solver_guard(name: str, sol: Any, value: Array, fallback: Any = 1.0) -> Array:
    """Turn a failed diffrax solve into a rejected NUTS proposal instead of an exception.

    Solve with ``throw=False`` (and a modest ``max_steps``) so a wild warmup proposal cannot abort
    the run; this adds ``-inf`` to the log density when the solve failed and replaces ``value`` by a
    finite ``fallback`` so the likelihood and its gradient stay finite. NUTS treats the ``-inf`` as a
    divergence and rejects the proposal.
    """
    import diffrax
    import numpyro

    ok = sol.result == diffrax.RESULTS.successful
    numpyro.factor(name, jnp.where(ok, 0.0, -jnp.inf))
    return jnp.where(ok, value, fallback)
