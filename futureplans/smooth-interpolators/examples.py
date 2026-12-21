"""Worked examples: interventions, a random-walk Rt, interpolated input data. diffrax + numpyro NUTS.

Writes examples.npz and examples.json (diagnostics) for the comparison page.
"""

from __future__ import annotations

import json
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import diffrax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS, init_to_median, init_to_uniform, init_to_value  # noqa: E402

from smooth import (
    Hermite,
    centred,
    monotone,
    random_walk,
    solver_guard,
    window,
    window_times,
    with_jumps,
)  # noqa: E402

GAMMA = 0.2
import os  # noqa: E402

ONLY = [k for k in os.environ.get("ONLY", "").split(";") if k]
PID = diffrax.PIDController(rtol=1e-6, atol=1e-9)


# --------------------------------------------------------------------------- one SIR solve


def solve_sir(beta_fn, args, *, days, pop, i0, controller=PID):
    """SIR in fractions plus cumulative infections; returns daily incidence and solver stats."""

    def rhs(t, y, a):
        s, i, _ = y
        inf = beta_fn(t, a) * s * i
        return jnp.stack([-inf, inf - GAMMA * i, inf])

    ts = jnp.arange(0.0, days + 1.0)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=0.0,
        t1=float(days),
        dt0=0.5,
        y0=jnp.array([1.0 - i0 / pop, i0 / pop, 0.0]),
        args=args,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=controller,
        max_steps=4096,
        throw=False,
    )
    incidence = jnp.maximum(jnp.diff(sol.ys[:, 2]) * pop, 1e-9)
    return incidence, sol


def run_nuts(model, data, seed, *, warmup=200, samples=200, chains=2, init=None, dense=False, inits=None):
    """NUTS; ``inits`` (one dict per chain) runs each chain from its own explicit starting point."""

    def one(init_strategy, n_chains, key):
        mcmc = MCMC(
            NUTS(
                model,
                target_accept_prob=0.85,
                max_tree_depth=6,
                dense_mass=dense,
                init_strategy=init_strategy,
            ),
            num_warmup=warmup,
            num_samples=samples,
            num_chains=n_chains,
            chain_method="sequential",
            progress_bar=False,
        )
        mcmc.run(key, data, extra_fields=("diverging", "num_steps"))
        return mcmc.get_samples(group_by_chain=True), mcmc.get_extra_fields(group_by_chain=True)

    t0 = time.time()
    if inits is None:
        by_chain, extra = one(init or init_to_uniform(radius=1.5), chains, jax.random.PRNGKey(seed))
    else:
        parts = [one(init_to_value(values=v), 1, jax.random.PRNGKey(seed + k)) for k, v in enumerate(inits)]
        by_chain = {k: np.concatenate([np.asarray(p[0][k]) for p in parts]) for k in parts[0][0]}
        extra = {k: np.concatenate([np.asarray(p[1][k]) for p in parts]) for k in parts[0][1]}
    stats = summary(by_chain, prob=0.9)
    return {
        "samples": {k: np.asarray(v).reshape((-1,) + np.asarray(v).shape[2:]) for k, v in by_chain.items()},
        "divergences": int(np.sum(extra["diverging"])),
        "leapfrog_per_draw": float(np.mean(extra["num_steps"])),
        "summary": {
            k: {
                "mean": np.asarray(v["mean"]).tolist(),
                "n_eff": np.asarray(v["n_eff"]).tolist(),
                "r_hat": np.asarray(v["r_hat"]).tolist(),
            }
            for k, v in stats.items()
        },
        "seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------- A: a calibrated intervention

A_POP, A_I0, A_DAYS = 1e5, 20.0, 100
A_TRUE = dict(beta0=0.5, effect=0.6, start=30.0, end=60.0, width=7.0)


def a_beta(kind):
    def beta(t, a):
        if kind.startswith("hard"):
            w = jnp.where((t > a["start"]) & (t < a["end"]), 1.0, 0.0)
        else:
            w = window(t, a["start"], a["end"], a["width"], order=2)
        return a["beta0"] * (1.0 - a["effect"] * w)

    return beta


def a_model(kind):
    def model(data):
        beta0 = numpyro.sample("beta0", dist.LogNormal(jnp.log(0.4), 0.5))
        effect = numpyro.sample("effect", dist.Beta(2.0, 2.0))
        start, end = window_times(
            "win", start=dist.Uniform(10.0, 50.0), duration=dist.LogNormal(jnp.log(30.0), 0.4)
        )
        if kind == "ramp, width calibrated":
            # Non-centred: the unconstrained site is z, so any init lands near the prior's bulk
            z = numpyro.sample("width_z", dist.Normal(0.0, 1.0))
            width = numpyro.deterministic("width", 7.0 * jnp.exp(0.4 * z))
        else:
            width = 7.0
        args = dict(beta0=beta0, effect=effect, start=start, end=end, width=width)
        controller = with_jumps(PID, jnp.stack([start, end])) if kind == "hard + jump_ts" else PID
        inc, sol = solve_sir(a_beta(kind), args, days=A_DAYS, pop=A_POP, i0=A_I0, controller=controller)
        inc = solver_guard("solve_ok", sol, inc)
        numpyro.sample("obs", dist.Poisson(inc), obs=data)

    return model


# --------------------------------------------------------------------------- B: a random-walk Rt

B_POP, B_I0, B_DAYS = 2e5, 20.0, 140
B_PHI = 10.0  # negative-binomial concentration
B_KNOTS = jnp.arange(0.0, 141.0, 14.0)


def b_true_rt(t):
    return 1.15 + 0.45 * jnp.cos(2 * jnp.pi * t / 110.0)


def cosine_interp(x, xs, ys):
    idx = jnp.clip(jnp.searchsorted(xs, x, side="right") - 1, 0, xs.shape[0] - 2)
    u = jnp.clip((x - xs[idx]) / (xs[idx + 1] - xs[idx]), 0.0, 1.0)
    return ys[idx] + (1 - jnp.cos(jnp.pi * u)) / 2 * (ys[idx + 1] - ys[idx])


B_INTERP = {
    "linear": Hermite(order=0),
    "linear + jump_ts": Hermite(order=0),
    "cosine": cosine_interp,
    "centred, order 2": Hermite(order=2, derivs=centred),
}


def b_beta(kind):
    f = B_INTERP[kind]

    def beta(t, a):
        return GAMMA * jnp.exp(f(t, B_KNOTS, a["log_rt"]))

    return beta


def b_model(kind):
    def model(data):
        log_rt = random_walk(
            "log_rt", B_KNOTS.shape[0], loc=dist.Normal(jnp.log(1.3), 0.5), scale=dist.HalfNormal(0.3)
        )
        controller = with_jumps(PID, B_KNOTS[1:-1]) if kind == "linear + jump_ts" else PID
        inc, sol = solve_sir(
            b_beta(kind), dict(log_rt=log_rt), days=B_DAYS, pop=B_POP, i0=B_I0, controller=controller
        )
        inc = solver_guard("solve_ok", sol, inc)
        numpyro.sample("obs", dist.NegativeBinomial2(inc, B_PHI), obs=data)

    return model


# --------------------------------------------------------------------------- C: interpolated input data

C_T = jnp.array([0.0, 14.0, 28.0, 35.0, 42.0, 70.0, 98.0, 126.0, 140.0])
C_P = jnp.array([0.05, 0.05, 0.30, 0.55, 0.60, 0.60, 0.62, 0.40, 0.38])  # proportion isolated
logit = lambda p: jnp.log(p) - jnp.log1p(-p)  # noqa: E731
C_INPUTS = {
    "linear": lambda t: Hermite(0)(t, C_T, C_P),
    "linear + jump_ts": lambda t: Hermite(0)(t, C_T, C_P),
    "centred order 2, raw scale": lambda t: Hermite(2, centred)(t, C_T, C_P),
    "centred order 2, logit scale": lambda t: jax.nn.sigmoid(Hermite(2, centred)(t, C_T, logit(C_P))),
    "monotone order 1, logit scale": lambda t: jax.nn.sigmoid(Hermite(1, monotone)(t, C_T, logit(C_P))),
}


def main(which: str) -> None:
    out: dict = {}
    arrays: dict = {}
    if "A" in which:
        truth_inc, _ = solve_sir(
            a_beta("ramp"), {k: jnp.asarray(v) for k, v in A_TRUE.items()}, days=A_DAYS, pop=A_POP, i0=A_I0
        )
        data = jnp.asarray(np.random.default_rng(11).poisson(np.asarray(truth_inc)), float)
        arrays["A_data"] = np.asarray(data)
        out["A"] = {}
        for i, kind in enumerate(["hard", "hard + jump_ts", "ramp, width fixed", "ramp, width calibrated"]):
            if ONLY and kind not in ONLY:
                continue
            base = dict(beta0=0.4, effect=0.5, win_duration=30.0)
            if kind == "ramp, width calibrated":
                base["width_z"] = 0.0
            inits = [{**base, "win_start": 18.0}, {**base, "win_start": 42.0}]  # either side of 30
            r = run_nuts(a_model(kind), data, seed=100, inits=inits)
            arrays[f"A|{kind}|start"] = r["samples"]["win_start"]
            arrays[f"A|{kind}|end"] = r["samples"]["win_end"]
            arrays[f"A|{kind}|effect"] = r["samples"]["effect"]
            if "width" in r["samples"]:
                arrays[f"A|{kind}|width"] = r["samples"]["width"]
            out["A"][kind] = {k: v for k, v in r.items() if k != "samples"}
            print("A", kind, r["divergences"], r["leapfrog_per_draw"], round(r["seconds"]), flush=True)
    if "B" in which:
        t = jnp.arange(0.0, B_DAYS + 1.0)
        truth_inc, _ = solve_sir(
            lambda tt, a: GAMMA * b_true_rt(tt), None, days=B_DAYS, pop=B_POP, i0=B_I0
        )
        mu = np.asarray(truth_inc)
        rng = np.random.default_rng(12)
        data = jnp.asarray(rng.negative_binomial(B_PHI, B_PHI / (B_PHI + mu)), float)
        arrays["B_data"] = np.asarray(data)
        arrays["B_true_rt"] = np.asarray(b_true_rt(t))
        out["B"] = {}
        for i, kind in enumerate(B_INTERP):
            if ONLY and kind not in ONLY:
                continue
            r = run_nuts(b_model(kind), data, seed=200 + i, init=init_to_median(), dense=True)
            knots = r["samples"]["log_rt"]  # (draws, n_knots)
            f = B_INTERP[kind]
            curves = jax.vmap(lambda k: jnp.exp(jax.vmap(lambda x: f(x, B_KNOTS, k))(t)))(knots[::4])
            arrays[f"B|{kind}|rt"] = np.asarray(curves)
            mean_knots = jnp.asarray(knots.mean(0))
            ctrl = with_jumps(PID, B_KNOTS[1:-1]) if kind == "linear + jump_ts" else PID
            _, st = solve_sir(
                b_beta(kind), dict(log_rt=mean_knots), days=B_DAYS, pop=B_POP, i0=B_I0, controller=ctrl
            )
            res = {k: v for k, v in r.items() if k != "samples"}
            res["solver_steps"] = int(st.stats["num_steps"])
            res["solver_rejected"] = int(st.stats["num_rejected_steps"])
            out["B"][kind] = res
            print("B", kind, r["divergences"], r["leapfrog_per_draw"], round(r["seconds"]), flush=True)
    if "C" in which:
        t = jnp.linspace(-5.0, 145.0, 1501)
        out["C"] = {}
        for kind, p in C_INPUTS.items():
            arrays[f"C|{kind}"] = np.asarray(jax.vmap(p)(t))
            ctrl = with_jumps(PID, C_T[1:-1]) if kind == "linear + jump_ts" else PID
            _, st = solve_sir(
                lambda tt, a, p=p: 0.45 * (1.0 - p(tt)), None, days=140, pop=1e6, i0=50.0, controller=ctrl
            )
            out["C"][kind] = {
                "solver_steps": int(st.stats["num_steps"]),
                "solver_rejected": int(st.stats["num_rejected_steps"]),
                "min": float(arrays[f"C|{kind}"].min()),
                "max": float(arrays[f"C|{kind}"].max()),
            }
            print("C", kind, out["C"][kind], flush=True)
        arrays["C_t"] = np.asarray(t)
    np.savez(f"examples_{which}.npz", **arrays)
    with open(f"examples_{which}.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ABC")
