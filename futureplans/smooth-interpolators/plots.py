"""Figures for the smooth-interpolator comparison page. Writes theme-tokenised SVGs into out/."""

from __future__ import annotations

import io
import pathlib
import re

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from interps import (  # noqa: E402
    centred,
    cosine,
    flat,
    hard_window,
    hermite,
    linear,
    logistic_window,
    monotone,
    norm_sigmoid,
    cosine_blend,
    ramp_window,
    sigmoidal,
    spline,
)

jax.config.update("jax_enable_x64", True)
OUT = pathlib.Path("out")
OUT.mkdir(exist_ok=True)

# Placeholder colours (light palette); post-processing swaps each for a CSS token.
C = {
    "linear": "#808080",  # --muted
    "cosine": "#2a78d6",  # --s-blue
    "sigmoid": "#eb6834",  # --s-orange
    "flat": "#1baf7a",  # --s-aqua
    "centred": "#6250d6",  # --s-violet
    "spline": "#e87ba4",  # --s-magenta
    "monotone": "#008300",  # --s-green
    "hard": "#e34948",  # --s-red
    "logistic": "#eda100",  # --s-yellow
}
TOKENS = {
    "#808080": "var(--muted)",
    "#2a78d6": "var(--s-blue)",
    "#eb6834": "var(--s-orange)",
    "#1baf7a": "var(--s-aqua)",
    "#6250d6": "var(--s-violet)",
    "#e87ba4": "var(--s-magenta)",
    "#008300": "var(--s-green)",
    "#e34948": "var(--s-red)",
    "#eda100": "var(--s-yellow)",
    "#000000": "var(--ink)",
    "#555555": "var(--ink-2)",
    "#c8c8c8": "var(--grid)",
    "#999999": "var(--axis)",
    "#ffffff": "var(--surface)",
}

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "smooth-interp",
        "font.size": 10,
        "font.family": "sans-serif",
        "text.color": "#000000",
        "axes.labelcolor": "#555555",
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#c8c8c8",
        "grid.linewidth": 0.5,
        "xtick.color": "#999999",
        "ytick.color": "#999999",
        "xtick.labelcolor": "#555555",
        "ytick.labelcolor": "#555555",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
    }
)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=70, facecolor="white", bbox_inches="tight")
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r'<svg([^>]*?) width="[^"]*" height="[^"]*"', r"<svg\1", svg, count=1)
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    for hexv, tok in TOKENS.items():
        svg = re.sub(hexv, tok, svg, flags=re.I)
    # matplotlib writes named black as "#000000" already; catch "black" just in case
    svg = svg.replace("fill: black", "fill: var(--ink)")
    (OUT / f"{name}.svg").write_text(svg)
    print(name, len(svg) // 1024, "KB")


def ev(f, xs):
    return np.asarray(jax.vmap(f)(jnp.asarray(xs)))


def derivs(f, t):
    d1 = jax.grad(f)
    d2 = jax.grad(d1)
    return ev(f, t), ev(d1, t), ev(d2, t)


def knots(ax, xs, ys):
    ax.plot(xs, ys, "o", ms=5, mfc="#ffffff", mec="#000000", mew=1.0, zorder=5, ls="none")


# ------------------------------------------------------------- fig 1: one segment
u = np.linspace(0.0, 1.0, 801)
SEG = [
    ("linear", lambda v: v, C["linear"], ":"),
    ("cosine (current)", cosine_blend, C["cosine"], "-"),
    ("sigmoidal s=1 (current default)", lambda v: norm_sigmoid(v, 1.0), C["sigmoid"], "-"),
    ("sigmoidal s=10", lambda v: norm_sigmoid(v, 10.0), C["sigmoid"], "--"),
    ("Hermite flat, order 1 (smoothstep)", lambda v: v * v * (3 - 2 * v), C["flat"], "-"),
    ("Hermite flat, order 2 (smootherstep)", lambda v: v**3 * (10 - 15 * v + 6 * v * v), C["flat"], "--"),
]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
for label, b, col, ls in SEG:
    f, d1, d2 = derivs(lambda v: b(v) + 0.0 * v, u)
    for ax, y in zip(axs, (f, d1, d2)):
        ax.plot(u, y, color=col, ls=ls, label=label)
axs[0].set_title("value", loc="left")
axs[1].set_title("slope (× secant)", loc="left")
axs[2].set_title("curvature (× secant / segment)", loc="left")
axs[2].set_ylim(-12, 12)
for ax in axs:
    ax.set_xlabel("position in segment, u")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
fig.tight_layout()
save(fig, "fig1_segment")

# ------------------------------------------------------------- fig 2/3: policy-like knots
XS = np.array([0.0, 20.0, 35.0, 40.0, 60.0, 90.0, 100.0])
YS = np.array([1.0, 1.0, 0.4, 0.35, 0.6, 0.62, 0.9])
t = np.linspace(-5.0, 105.0, 1101)


def triple(series, name, title_note):
    fig, axs = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    for label, f, col, ls in series:
        y, d1, d2 = derivs(f, t)
        for ax, v in zip(axs, (y, d1, d2)):
            ax.plot(t, v, color=col, ls=ls, label=label)
    knots(axs[0], XS, YS)
    for k in XS:
        for ax in axs[1:]:
            ax.axvline(k, color="#c8c8c8", lw=0.8, zorder=0)
    axs[0].set_ylabel("f(t)")
    axs[1].set_ylabel("f′(t)")
    axs[2].set_ylabel("f″(t)")
    axs[1].set_ylim(-0.06, 0.04)
    axs[2].set_ylim(-0.012, 0.012)
    axs[2].set_xlabel("time (days)")
    axs[0].legend(loc="lower left", ncol=2)
    axs[0].set_title(title_note, loc="left")
    fig.tight_layout()
    save(fig, name)


triple(
    [
        ("linear", lambda x: linear(XS, YS, x), C["linear"], ":"),
        ("cosine", lambda x: cosine(XS, YS, x), C["cosine"], "-"),
        ("sigmoidal s=1", lambda x: sigmoidal(XS, YS, x, 1.0), C["sigmoid"], "-"),
        ("sigmoidal s=10", lambda x: sigmoidal(XS, YS, x, 10.0), C["sigmoid"], "--"),
    ],
    "fig2_existing",
    "Existing: linear, cosine, sigmoidal",
)
triple(
    [
        ("flat, order 2", lambda x: hermite(XS, YS, x, 2, flat), C["flat"], "--"),
        ("centred, order 2", lambda x: hermite(XS, YS, x, 2, centred), C["centred"], "-"),
        ("spline, order 1", lambda x: hermite(XS, YS, x, 1, spline), C["spline"], "-"),
        ("monotone, order 1", lambda x: hermite(XS, YS, x, 1, monotone), C["monotone"], "-"),
    ],
    "fig3_proposed",
    "Proposed: Hermite order × derivative rule",
)

# ------------------------------------------------------------- fig 4: random walk knots
rng = np.random.default_rng(3)
RX = np.arange(0.0, 121.0, 10.0)
RY = np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.25, RX.size - 1)])) * 1.2
tr = np.linspace(-5, 125, 1301)
fig, axs = plt.subplots(2, 1, figsize=(8.5, 5.0), sharex=True)
for label, f, col, ls in [
    ("cosine", lambda x: cosine(RX, RY, x), C["cosine"], "-"),
    ("centred, order 2", lambda x: hermite(RX, RY, x, 2, centred), C["centred"], "-"),
    ("spline, order 1", lambda x: hermite(RX, RY, x, 1, spline), C["spline"], "-"),
    ("monotone, order 1", lambda x: hermite(RX, RY, x, 1, monotone), C["monotone"], "-"),
]:
    y, d1, _ = derivs(f, tr)
    axs[0].plot(tr, y, color=col, ls=ls, label=label)
    axs[1].plot(tr, d1, color=col, ls=ls)
knots(axs[0], RX, RY)
for k in RX:
    axs[1].axvline(k, color="#c8c8c8", lw=0.8, zorder=0)
axs[0].set_ylabel("Rt-like process")
axs[1].set_ylabel("slope")
axs[1].set_xlabel("time (days)")
axs[0].legend(loc="upper left", ncol=2)
axs[0].set_title("Random-walk knot values every 10 days", loc="left")
fig.tight_layout()
save(fig, "fig4_randomwalk")

# ------------------------------------------------------------- fig 5: calibrated breakpoint
BX = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
BY = np.array([1.0, 0.8, 0.3, 0.5, 0.8])
T_OBS = 50.0
bs = np.linspace(36.0, 64.0, 1121)


def at_obs(method):
    def f(b):
        xs = jnp.asarray(BX).at[2].set(b)
        return method(xs, jnp.asarray(BY), jnp.asarray(T_OBS))

    return f


fig, axs = plt.subplots(3, 1, figsize=(8.5, 6.6), sharex=True)
for label, m, col, ls in [
    ("linear", lambda xs, ys, x: linear(xs, ys, x), C["linear"], ":"),
    ("cosine", lambda xs, ys, x: cosine(xs, ys, x), C["cosine"], "-"),
    ("sigmoidal s=1", lambda xs, ys, x: sigmoidal(xs, ys, x, 1.0), C["sigmoid"], "-"),
    ("flat, order 2", lambda xs, ys, x: hermite(xs, ys, x, 2, flat), C["flat"], "--"),
    ("centred, order 2", lambda xs, ys, x: hermite(xs, ys, x, 2, centred), C["centred"], "-"),
]:
    y, d1, d2 = derivs(at_obs(m), bs)
    for ax, v in zip(axs, (y, d1, d2)):
        ax.plot(bs, v, color=col, ls=ls, label=label)
for ax in axs:
    ax.axvline(T_OBS, color="#c8c8c8", lw=0.8, zorder=0)
axs[0].set_ylabel("f(50 ; b)")
axs[1].set_ylabel("∂f/∂b")
axs[2].set_ylabel("∂²f/∂b²")
axs[2].set_ylim(-0.004, 0.004)
axs[2].set_xlabel("calibrated knot time b (the knot passes the observation at b = 50)")
axs[0].legend(loc="upper left", ncol=3)
axs[0].set_title("A breakpoint as a parameter, read at a fixed time", loc="left")
fig.tight_layout()
save(fig, "fig5_breakpoint")

# ------------------------------------------------------------- fig 6: windows
tw = np.linspace(15.0, 75.0, 1201)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4))
for label, f, col, ls in [
    ("hard if start < t < end", lambda x: hard_window(x, 30.0, 60.0), C["hard"], "-"),
    ("logistic, w = 7", lambda x: logistic_window(x, 30.0, 60.0, 7.0), C["logistic"], "-"),
    ("ramp order 1, w = 7", lambda x: ramp_window(x, 30.0, 60.0, 7.0, 1), C["flat"], "-"),
    ("ramp order 2, w = 7", lambda x: ramp_window(x, 30.0, 60.0, 7.0, 2), C["flat"], "--"),
]:
    axs[0].plot(tw, ev(f, tw), color=col, ls=ls, label=label)
axs[0].set_title("Window, start 30, end 60", loc="left")
axs[0].set_xlabel("time (days)")
axs[0].legend(loc="center", fontsize=8.5)
for dur, ls in [(20.0, "-"), (7.0, "--"), (4.0, "-."), (1.5, ":")]:
    f = lambda x, d=dur: ramp_window(x, 40.0, 40.0 + d, 7.0, 2)  # noqa: E731
    axs[1].plot(tw, ev(f, tw), color=C["flat"], ls=ls, label=f"end − start = {dur:g}")
axs[1].set_xlim(25, 75)
axs[1].set_title("Product form as start and end close up (w = 7)", loc="left")
axs[1].set_xlabel("time (days)")
axs[1].legend(loc="upper right", fontsize=8.5)
fig.tight_layout()
save(fig, "fig6_windows")

# ------------------------------------------------------------- fig 7: window experiment
Z = np.load("window_experiment.npz")
st = Z["starts"]
fig = plt.figure(figsize=(10.5, 7.6))
gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 1])
ax = fig.add_subplot(gs[0, :])
for name, col, ls in [
    ("hard · Euler dt=0.25", C["hard"], ":"),
    ("hard · diffrax", C["hard"], "-"),
    ("ramp order 2 · diffrax", C["flat"], "-"),
    ("ramp order 2 · Euler dt=0.25", C["flat"], ":"),
]:
    ll = Z[name + "|ll"]
    ax.plot(st, ll - ll.max(), color=col, ls=ls, label=name)
ax.set_ylim(-400, 20)
ax.set_xlim(28.8, 31.2)
ax.set_ylabel("log-likelihood − max")
ax.set_title("Log-likelihood as the intervention start is calibrated (true start 30)", loc="left")
ax.legend(loc="upper left", ncol=1, fontsize=8.5)
PANELS = [
    ("hard · diffrax", C["hard"]),
    ("hard · diffrax + jump_ts", C["hard"]),
    ("hard · Euler dt=0.25", C["hard"]),
    ("logistic · diffrax", C["logistic"]),
    ("ramp order 2 · diffrax", C["flat"]),
    ("ramp order 2 · Euler dt=0.25", C["flat"]),
]
for k, (name, col) in enumerate(PANELS):
    a = fig.add_subplot(gs[1 + k // 3, k % 3])
    a.plot(st, Z[name + "|fd"], color="#808080", lw=3.2, alpha=0.55, label="finite difference")
    a.plot(st, Z[name + "|ad"], color=col, lw=1.4, label="autodiff gradient")
    a.set_ylim(-1.5e4, 1.5e4)
    a.set_title(name, loc="left", fontsize=9.5)
    a.ticklabel_format(axis="y", style="sci", scilimits=(3, 3))
    if k >= 3:
        a.set_xlabel("start (day)")
    if k == 0:
        a.legend(loc="lower left", fontsize=8)
fig.tight_layout()
save(fig, "fig7_experiment")
