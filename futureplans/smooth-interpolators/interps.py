"""Reference implementations: existing summer interpolators and the proposed Hermite factory."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

# ---------------------------------------------------------------- existing


def _seg(xs, x):
    idx = jnp.clip(jnp.searchsorted(xs, x, side="right") - 1, 0, xs.shape[0] - 2)
    x0, x1 = xs[idx], xs[idx + 1]
    return idx, x0, x1 - x0, (x - x0) / (x1 - x0)


def _clamp(xs, ys, x, inner):
    return jnp.where(x <= xs[0], ys[0], jnp.where(x >= xs[-1], ys[-1], inner))


def norm_sigmoid(u, s):
    """summer2/summer4 sigmoidal blend (copied from summer4 flows/compiled.py)."""
    unc = lambda v: 1.0 / (1.0 + jnp.exp(s * (0.5 - v)))  # noqa: E731
    off = unc(0.0)
    return (unc(u) - off) / (1.0 - 2.0 * off)


def cosine_blend(u):
    return (1.0 - jnp.cos(jnp.pi * u)) / 2.0


def blend_interp(xs, ys, x, blend):
    xs, ys = jnp.asarray(xs, dtype=jnp.float64), jnp.asarray(ys, dtype=jnp.float64)
    idx, _, _, u = _seg(xs, x)
    y0, y1 = ys[idx], ys[idx + 1]
    return _clamp(xs, ys, x, y0 + blend(u) * (y1 - y0))


def sigmoidal(xs, ys, x, s=1.0):
    return blend_interp(xs, ys, x, lambda u: norm_sigmoid(u, s))


def cosine(xs, ys, x):
    return blend_interp(xs, ys, x, cosine_blend)


def linear(xs, ys, x):
    return jnp.interp(x, jnp.asarray(xs, dtype=jnp.float64), jnp.asarray(ys, dtype=jnp.float64))


# ---------------------------------------------------------------- proposed: rules


def _secants(xs, ys):
    h = jnp.diff(xs)
    return h, jnp.diff(ys) / h


def flat(xs, ys, order):
    n = xs.shape[0]
    return jnp.zeros((order, n), dtype=ys.dtype)


def centred(xs, ys, order):
    """Three-point (quadratic) derivatives at interior knots; ends zero so a clamp joins smoothly."""
    h, s = _secants(xs, ys)
    m = (h[1:] * s[:-1] + h[:-1] * s[1:]) / (h[:-1] + h[1:])
    m = jnp.concatenate([jnp.zeros(1), m, jnp.zeros(1)])
    if order == 1:
        return m[None]
    c = 2.0 * (s[1:] - s[:-1]) / (h[:-1] + h[1:])
    c = jnp.concatenate([jnp.zeros(1), c, jnp.zeros(1)])
    return jnp.stack([m, c])


def spline(xs, ys, order):
    """Clamped (zero end slope) cubic spline slopes: the C2 system. order=1 only."""
    assert order == 1
    h, s = _secants(xs, ys)
    n = xs.shape[0]
    A = jnp.zeros((n, n)).at[0, 0].set(1.0).at[-1, -1].set(1.0)
    i = jnp.arange(1, n - 1)
    A = A.at[i, i - 1].set(h[1:]).at[i, i].set(2 * (h[:-1] + h[1:])).at[i, i + 1].set(h[:-1])
    rhs = jnp.concatenate([jnp.zeros(1), 3 * (h[1:] * s[:-1] + h[:-1] * s[1:]), jnp.zeros(1)])
    return jnp.linalg.solve(A, rhs)[None]


def monotone(xs, ys, order, eps_rel=1e-9):
    """Smooth shape-preserving limiter m = d0 d1 (d0+d1) / (d0^2 + d1^2 + eps). order=1 only."""
    assert order == 1
    _, s = _secants(xs, ys)
    d0, d1 = s[:-1], s[1:]
    eps = eps_rel * jnp.mean(s**2) + 1e-300
    m = d0 * d1 * (d0 + d1) / (d0**2 + d1**2 + eps)
    return jnp.concatenate([jnp.zeros(1), m, jnp.zeros(1)])[None]


# ---------------------------------------------------------------- proposed: evaluator


def hermite(xs, ys, x, order, rule=flat, derivs=None):
    xs = jnp.asarray(xs, dtype=jnp.float64)
    ys = jnp.asarray(ys, dtype=jnp.float64)
    if order == 0:
        return linear(xs, ys, x)
    D = rule(xs, ys, order) if derivs is None else derivs
    idx, _, h, u = _seg(xs, x)
    y0, y1 = ys[idx], ys[idx + 1]
    m0, m1 = D[0, idx], D[0, idx + 1]
    if order == 1:
        u2, u3 = u * u, u * u * u
        y = (
            (2 * u3 - 3 * u2 + 1) * y0
            + (u3 - 2 * u2 + u) * h * m0
            + (-2 * u3 + 3 * u2) * y1
            + (u3 - u2) * h * m1
        )
    else:
        c0, c1 = D[1, idx], D[1, idx + 1]
        u3, u4, u5 = u**3, u**4, u**5
        y = (
            (1 - 10 * u3 + 15 * u4 - 6 * u5) * y0
            + (u - 6 * u3 + 8 * u4 - 3 * u5) * h * m0
            + (0.5 * u**2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5) * h * h * c0
            + (10 * u3 - 15 * u4 + 6 * u5) * y1
            + (-4 * u3 + 7 * u4 - 3 * u5) * h * m1
            + (0.5 * u3 - u4 + 0.5 * u5) * h * h * c1
        )
    return _clamp(xs, ys, x, y)


# ---------------------------------------------------------------- ramps and windows


def ramp(t, at, width, order):
    """0 -> 1 across [at - w/2, at + w/2]: the two-knot flat Hermite (smoothstep / smootherstep)."""
    u = jnp.clip((t - at) / width + 0.5, 0.0, 1.0)
    if order == 1:
        return u * u * (3 - 2 * u)
    return u**3 * (10 - 15 * u + 6 * u * u)


def logistic_ramp(t, at, width):
    """Logistic with the same 10-90% rise time as... scaled so slope at centre matches smoothstep."""
    k = 6.0 / width  # logistic slope at centre is k/4 = 1.5 / w, smoothstep's peak slope
    return jax.nn.sigmoid(k * (t - at))


def hard_window(t, start, end):
    return jnp.where((t > start) & (t < end), 1.0, 0.0)


def ramp_window(t, start, end, width, order):
    return ramp(t, start, width, order) * (1.0 - ramp(t, end, width, order))


def logistic_window(t, start, end, width):
    return logistic_ramp(t, start, width) * (1.0 - logistic_ramp(t, end, width))
