"""Calibrating an intervention start: log-likelihood and its autodiff gradient vs finite differences.

SIR with beta(t) = beta0 * (1 - 0.6 * window(t; start, end)), daily Poisson incidence data.
"""

from __future__ import annotations

import time

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from interps import hard_window, logistic_window, ramp_window

jax.config.update("jax_enable_x64", True)

BETA0, GAMMA, EFFECT, END, POP = 0.45, 0.2, 0.6, 60.0, 1e5
WIDTH = 7.0
TS = jnp.arange(0.0, 101.0)


def make_rhs(window):
    def rhs(t, y, start):
        s, i, _ = y
        beta = BETA0 * (1.0 - EFFECT * window(t, start))
        inf = beta * s * i
        return jnp.stack([-inf, inf - GAMMA * i, inf])

    return rhs


WINDOWS = {
    "hard": lambda t, a: hard_window(t, a, END),
    "logistic": lambda t, a: logistic_window(t, a, END, WIDTH),
    "ramp1": lambda t, a: ramp_window(t, a, END, WIDTH, 1),
    "ramp2": lambda t, a: ramp_window(t, a, END, WIDTH, 2),
}
Y0 = jnp.array([1.0 - 2e-4, 2e-4, 0.0])


def solve_diffrax(window, start, jumps=False):
    ctrl = (
        diffrax.PIDController(rtol=1e-6, atol=1e-9, jump_ts=jnp.stack([start, END]))
        if jumps
        else diffrax.PIDController(rtol=1e-6, atol=1e-9)
    )
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(make_rhs(window)),
        diffrax.Tsit5(),
        t0=0.0,
        t1=100.0,
        dt0=0.1,
        y0=Y0,
        args=start,
        saveat=diffrax.SaveAt(ts=TS),
        stepsize_controller=ctrl,
        max_steps=100_000,
    )
    return sol.ys[:, 2]


def solve_euler(window, start, dt=0.25):
    rhs = make_rhs(window)
    n_sub = int(round(1.0 / dt))

    def day(y, t0):
        def sub(y, k):
            return y + dt * rhs(t0 + k * dt, y, start), None

        y, _ = jax.lax.scan(sub, y, jnp.arange(n_sub))
        return y, y[2]

    _, cum = jax.lax.scan(day, Y0, TS[:-1])
    return jnp.concatenate([jnp.zeros(1), cum])


def incidence(cum):
    return jnp.maximum(jnp.diff(cum) * POP, 1e-12)


# Data: generated with a smooth (ramp2) window starting on day 30, Poisson noise.
TRUE_START = 30.0
_mu = incidence(solve_diffrax(WINDOWS["ramp2"], jnp.array(TRUE_START)))
DATA = jnp.asarray(np.random.default_rng(7).poisson(np.asarray(_mu)), dtype=jnp.float64)


def loglik(cum):
    mu = incidence(cum)
    return jnp.sum(DATA * jnp.log(mu) - mu)


CASES = {
    "hard · diffrax": (lambda a: loglik(solve_diffrax(WINDOWS["hard"], a))),
    "hard · diffrax + jump_ts": (lambda a: loglik(solve_diffrax(WINDOWS["hard"], a, jumps=True))),
    "hard · Euler dt=0.25": (lambda a: loglik(solve_euler(WINDOWS["hard"], a))),
    "logistic · diffrax": (lambda a: loglik(solve_diffrax(WINDOWS["logistic"], a))),
    "ramp order 1 · diffrax": (lambda a: loglik(solve_diffrax(WINDOWS["ramp1"], a))),
    "ramp order 2 · diffrax": (lambda a: loglik(solve_diffrax(WINDOWS["ramp2"], a))),
    "ramp order 2 · Euler dt=0.25": (lambda a: loglik(solve_euler(WINDOWS["ramp2"], a))),
}

if __name__ == "__main__":
    starts = jnp.linspace(26.0, 34.0, 321)
    h = float(starts[1] - starts[0])
    out = {"starts": np.asarray(starts)}
    for name, f in CASES.items():
        t0 = time.time()
        vg = jax.jit(jax.vmap(jax.value_and_grad(f)))
        try:
            ll, g = vg(starts)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: FAILED {type(exc).__name__}: {exc}"[:300])
            continue
        ll, g = np.asarray(ll), np.asarray(g)
        fd = np.gradient(ll, h)
        out[name + "|ll"] = ll
        out[name + "|ad"] = g
        out[name + "|fd"] = fd
        mid = slice(5, -5)
        rel = np.median(np.abs(g[mid] - fd[mid]) / (np.abs(fd[mid]) + 1e-9))
        print(
            f"{name:32s} {time.time() - t0:5.1f}s  argmax={float(starts[np.argmax(ll)]):.3f}"
            f"  median|AD-FD|/|FD|={rel:.3g}  max|AD|={np.abs(g).max():.3g}  max|FD|={np.abs(fd).max():.3g}"
        )
    np.savez("window_experiment.npz", **out)
