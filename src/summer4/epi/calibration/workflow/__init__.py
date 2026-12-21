"""Composable calibration workflow stages (Phase J, WP19).

Re-exported as ``from summer4.epi.calibration import workflow as wf``.
"""

from __future__ import annotations

from summer4.epi.calibration.posterior import NumpyroPosterior, Posterior
from summer4.epi.calibration.workflow.candidates import Candidates, StageRecord
from summer4.epi.calibration.workflow.design import lhs, prior_draws
from summer4.epi.calibration.workflow.evaluate import evaluate
from summer4.epi.calibration.workflow.mcmc import (
    Decision,
    MCMCRun,
    Stop,
    StopRule,
    replay,
    resolve_chain_method,
    run_mcmc,
    sample_until,
)
from summer4.epi.calibration.workflow.optimize import (
    CMAES,
    AutoTune,
    Optax,
    OptimizeBackend,
    OptimizeMethod,
    OptimizeRun,
    optimize,
)
from summer4.epi.calibration.workflow.plots import (
    DEFAULT_QUANTILES,
    add_targets,
    plot_chains,
    plot_design,
    plot_optimisation,
    plot_ribbons,
    plot_scenarios,
    plot_spaghetti,
)
from summer4.epi.calibration.workflow.tune import (
    PILOT_WARMUP_RULE,
    LaplaceMetric,
    NutsSetting,
    NutsTuning,
    Pilot,
    laplace_metric,
    metric_screen,
    pilot,
    time_gradient,
    trajectory_screen,
    tune_nuts,
)
from summer4.epi.calibration.workflow.warmup import (
    OnRound,
    WarmupCheck,
    WarmupRule,
    WarmupRun,
    warmup_until,
)

__all__ = [
    "PILOT_WARMUP_RULE",
    "AutoTune",
    "CMAES",
    "Candidates",
    "DEFAULT_QUANTILES",
    "Decision",
    "LaplaceMetric",
    "MCMCRun",
    "NumpyroPosterior",
    "NutsSetting",
    "NutsTuning",
    "OnRound",
    "Optax",
    "OptimizeBackend",
    "OptimizeMethod",
    "OptimizeRun",
    "Pilot",
    "Posterior",
    "StageRecord",
    "Stop",
    "StopRule",
    "WarmupCheck",
    "WarmupRule",
    "WarmupRun",
    "add_targets",
    "evaluate",
    "laplace_metric",
    "lhs",
    "metric_screen",
    "optimize",
    "pilot",
    "plot_chains",
    "plot_design",
    "plot_optimisation",
    "plot_ribbons",
    "plot_scenarios",
    "plot_spaghetti",
    "prior_draws",
    "replay",
    "resolve_chain_method",
    "run_mcmc",
    "sample_until",
    "time_gradient",
    "trajectory_screen",
    "tune_nuts",
    "warmup_until",
]
