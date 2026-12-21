"""Figures for the worked examples (A interventions, B random walk, C input data)."""

from __future__ import annotations

import numpy as np

import plots  # noqa: F401  (rcParams, colours, save)
from plots import C, plt, save

# ------------------------------------------------------------- A: intervention posteriors
A = np.load("examples_A.npz")
kinds = ["hard", "hard + jump_ts", "ramp, width fixed", "ramp, width calibrated"]
cols = [C["hard"], C["hard"], C["flat"], C["flat"]]
fig, axs = plt.subplots(1, 4, figsize=(10.5, 2.9), sharey=True)
for ax, k, col in zip(axs, kinds, cols):
    s = A[f"A|{k}|start"]
    n = s.size // 2
    ax.plot(np.arange(n), s[:n], color=col, lw=1.2, label="chain 1 (from day 18)")
    ax.plot(np.arange(n), s[n:], color="#808080", lw=1.2, label="chain 2 (from day 42)")
    ax.axhline(30.0, color="#000000", lw=1.0, ls="--")
    ax.set_title(k, loc="left", fontsize=9.5)
    ax.set_xlabel("draw")
    ax.set_ylim(10, 50)
axs[0].set_ylabel("start (day)")
axs[0].legend(loc="upper right", fontsize=7.5)
fig.tight_layout()
save(fig, "fig8_intervention")

# ------------------------------------------------------------- B: Rt ribbons
B = np.load("examples_B.npz")
t = np.arange(B["B_true_rt"].size)
kindsB = ["linear", "cosine", "centred, order 2"]
colsB = [C["linear"], C["cosine"], C["centred"]]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, k, col in zip(axs, kindsB, colsB):
    rt = B[f"B|{k}|rt"]
    lo, mid, hi = np.quantile(rt, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(t, lo, hi, color=col, alpha=0.25, lw=0)
    ax.plot(t, mid, color=col, label="posterior median, 90% band")
    ax.plot(t, B["B_true_rt"], color="#000000", lw=1.0, ls="--", label="truth")
    for kt in np.arange(0, 141, 14):
        ax.axvline(kt, color="#c8c8c8", lw=0.6, zorder=0)
    ax.set_title(k, loc="left", fontsize=9.5)
    ax.set_xlabel("day")
    ax.set_ylim(0.4, 2.2)
axs[0].set_ylabel("Rt")
axs[0].legend(loc="upper center", fontsize=8)
fig.tight_layout()
save(fig, "fig9_randomwalk_fit")

# ------------------------------------------------------------- C: input data
Cz = np.load("examples_C.npz")
ct = Cz["C_t"]
CT = np.array([0.0, 14.0, 28.0, 35.0, 42.0, 70.0, 98.0, 126.0, 140.0])
CP = np.array([0.05, 0.05, 0.30, 0.55, 0.60, 0.60, 0.62, 0.40, 0.38])
fig, ax = plt.subplots(figsize=(8.5, 3.4))
for k, col, ls in [
    ("linear", C["linear"], ":"),
    ("centred order 2, raw scale", C["centred"], "-"),
    ("centred order 2, logit scale", C["centred"], "--"),
    ("monotone order 1, logit scale", C["monotone"], "-"),
]:
    ax.plot(ct, Cz[f"C|{k}"], color=col, ls=ls, label=k)
ax.plot(CT, CP, "o", ms=5, mfc="#ffffff", mec="#000000", mew=1.0, zorder=5, ls="none")
ax.set_xlabel("day")
ax.set_ylabel("proportion isolated")
ax.legend(loc="lower right", fontsize=8.5)
ax.set_title("Weekly-to-monthly input data, four interpolants", loc="left")
fig.tight_layout()
save(fig, "fig10_inputdata")
