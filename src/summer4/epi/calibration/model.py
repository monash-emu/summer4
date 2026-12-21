"""Bayesian model assembly: numpyro sampling and MAP over a compiled flow model.

Run-start transforms belong on ``FlowModel.compile(prepare_fn=...)``, not a
second ``preprocess`` hook on this class (see the deleted
``futureplans/wp10-preprocess-is-prepare-fn.md`` note).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from summer4.epi.calibration.likelihoods import prior_sites
from summer4.epi.calibration.priors import Prior
from summer4.flows.compiled import CompiledModel
from summer4.flows.initial import InitialPopulation
from summer4.results.outputset import OutputSet
from summer4.results.plan import SavePlan
from summer4.results.targets import Target, TargetSet

SampleKind = Literal["nuts", "aies", "ess", "sa"]


def _one_chunk(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Stop callable for :meth:`BayesianModel.sample`: stop after the first chunk."""
    del row
    return True, "num_samples"


def _require_numpyro() -> Any:
    try:
        import numpyro  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "BayesianModel requires the calibration extra: pip install summer4[calibration]"
        ) from exc
    return numpyro


def _require_optax() -> Any:
    try:
        import optax  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "find_map requires the calibration extra: pip install summer4[calibration]"
        ) from exc
    return optax


def _require_arviz() -> Any:
    try:
        import arviz  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "sample() requires arviz (calibration extra): pip install summer4[calibration]"
        ) from exc
    return arviz


def _params_as_dict(params: Any) -> dict[str, Any]:
    """Flatten fixed params to a writable mapping (NamedTuple → ``_asdict``)."""
    if isinstance(params, Mapping):
        return dict(params)
    asdict = getattr(params, "_asdict", None)
    if callable(asdict):
        return dict(asdict())
    raise TypeError(
        "BayesianModel fixed_params must be a mapping or NamedTuple, "
        f"got {type(params).__name__}."
    )


def _collect_priors(
    priors: Sequence[Prior],
    targets: TargetSet,
) -> tuple[Prior, ...]:
    """Priors plus hierarchical scales nested in target likelihoods, unique by name."""
    by_name: dict[str, Prior] = {}
    for prior in priors:
        if prior.name in by_name and by_name[prior.name] is not prior:
            raise ValueError(f"Duplicate prior name {prior.name!r}.")
        by_name[prior.name] = prior
    for target in targets.targets:
        if target.likelihood is None:
            continue
        for nested in prior_sites(target.likelihood):
            existing = by_name.get(nested.name)
            if existing is None:
                by_name[nested.name] = nested
            elif existing is not nested:
                raise ValueError(
                    f"Prior {nested.name!r} appears both in priors= and on "
                    f"target {target.key!r} with different objects."
                )
    return tuple(by_name.values())


class BayesianModel:
    """Numpyro-backed calibration of a :class:`~summer4.flows.compiled.CompiledModel`.

    Samples ``priors`` (and any prior-valued likelihood scales), merges them into
    ``fixed_params``, runs the model, optionally evaluates an
    :class:`~summer4.results.outputset.OutputSet`, then scores
    :meth:`TargetSet.log_likelihood`. A failed solve
    (``result.solver.ok`` is false) contributes a large finite negative
    factor (``-1e30``) — numpyro rejects non-finite ``factor`` values — so a
    diverged trajectory cannot look like a good fit.

    A target may name an output of ``outputs`` instead of a saved quantity, so
    a transformed output (a rolling sum, a cumulative count) is a target like any
    other. Such a target adds nothing to the save plan: the outputs are saved on
    the run's own grid, evaluated, and read at the target's times by
    :meth:`Output.at_times` (linear interpolation; exact for times on the grid).
    Pinning those saves to the observation times would compute a time-window
    output over the sparse observation points instead. ``rolling(n)`` counts
    saved points, so it is an ``n``-day window only on a daily grid.

    Run-start work (a yearly mixing stack, interpolator knots) is a rate
    expression that reads only parameters, which is evaluated once per run:
    ``field_refs(defer(build_stack)(Params()), Stacks).mixing``, indexed by
    ``Lookup(..., floor(Time() - year0))``. ``FlowModel.compile(prepare_fn=...)``
    remains for transforms of the parameter pytree itself. Passing
    ``preprocess=`` raises.
    """

    def __init__(
        self,
        compiled: CompiledModel,
        fixed_params: Any,
        priors: Sequence[Prior],
        targets: TargetSet,
        *,
        outputs: OutputSet | None = None,
        init: InitialPopulation | None = None,
        y0: Any | None = None,
        run_kwargs: Mapping[str, Any] | None = None,
        preprocess: Any = None,
    ) -> None:
        if preprocess is not None:
            raise TypeError(
                "BayesianModel does not take preprocess=; put run-start transforms on "
                "FlowModel.compile(prepare_fn=...) so they share the CompiledModel "
                "digest and hoist table."
            )
        if not isinstance(compiled, CompiledModel):
            raise TypeError(f"compiled must be a CompiledModel, got {type(compiled).__name__}.")
        self.compiled = compiled
        self.fixed_params = fixed_params
        self.priors = tuple(priors)
        self.targets = targets
        self.outputs = outputs
        self.init = init
        self.y0 = y0
        self.run_kwargs = dict(run_kwargs or {})
        self._sites = _collect_priors(self.priors, targets)
        self._save_plan = self._build_save_plan()
        self._potential_fn: Any | None = None
        self._postprocess_fn: Any | None = None
        self._init_z: Any | None = None

    @property
    def save_plan(self) -> SavePlan:
        """The save plan every likelihood run uses, built from targets and outputs."""
        return self._save_plan

    def _build_save_plan(self) -> SavePlan:
        if self.outputs is None:
            return self.targets.plan(SavePlan())
        plan = self.outputs.plan(SavePlan())
        output_names = set(self.outputs.keys())
        own: list[Target] = []
        for target in self.targets.targets:
            if target.key in output_names:
                continue  # Scored from the evaluated output; saving it is the OutputSet's job.
            if target.key in plan.requests:
                raise ValueError(
                    f"Target key {target.key!r} is a save key the OutputSet uses for one of "
                    "its inputs. Rename the target, or name an output instead."
                )
            own.append(target)
        return TargetSet(targets=tuple(own)).plan(plan)

    def merge_params(self, draws: Mapping[str, Any]) -> dict[str, Any]:
        """Merge prior draws into a copy of ``fixed_params`` (as a dict)."""
        params = _params_as_dict(self.fixed_params)
        params.update(dict(draws))
        return params

    def _resolve_y0(self, params: Any) -> Any | None:
        if self.y0 is not None:
            return self.y0
        if self.init is not None:
            prepared = self.compiled.prepare(params)
            return self.init.compile(self.compiled.pmap).evaluate(prepared.params)
        return None

    def _run(self, params: Any) -> Any:
        kwargs = dict(self.run_kwargs)
        if "save" in kwargs:
            raise ValueError(
                "run_kwargs must not include save=; BayesianModel builds the save "
                "plan from targets and outputs."
            )
        y0 = self._resolve_y0(params)
        return self.compiled.run(params, y0, save=self._save_plan, **kwargs)

    def numpyro_model(self) -> Any:
        """Return the numpyro model callable (priors → run → factor)."""
        numpyro = _require_numpyro()

        sites = self._sites

        def model() -> None:
            draws: dict[str, Any] = {}
            for prior in sites:
                draws[prior.name] = numpyro.sample(prior.name, prior.to_numpyro())
            numpyro.factor("likelihood", self.log_likelihood(draws))

        return model

    def check_params(self, params: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` if ``params`` misses a prior site or names an unknown one.

        Reads names only, never values, so it is safe under ``jax.jit`` and on
        batched arrays. *Missing* means a prior site (:meth:`prior_names`) absent
        from ``params``; *unknown* means a name that is neither a prior site nor a
        top-level key of ``fixed_params``. When both hold, one error lists both
        (missing first). Fixed names may be present or absent.

        Raises:
            ValueError: on any missing or unknown name.
        """
        names = set(params)
        prior_names = set(self.prior_names())
        fixed_names = set(_params_as_dict(self.fixed_params))
        missing = sorted(prior_names - names)
        unknown = sorted(names - prior_names - fixed_names)
        parts: list[str] = []
        if missing:
            parts.append(f"missing prior sites: {missing}")
        if unknown:
            parts.append(
                f"unknown parameter names: {unknown} "
                "(not a prior site or a fixed_params name of this model)"
            )
        if not parts:
            return
        message = "; ".join(parts)
        if any("." in name for name in unknown):
            message += (
                ". Prefixed joint-model site names? Map them with local_params(draws, prefix)."
            )
        raise ValueError(message)

    def log_likelihood(self, draws: Mapping[str, Any], *, strict: bool = False) -> Any:
        """Target log-likelihood (and solver-failure penalty) at constrained draws.

        ``draws`` should name every site in :meth:`prior_names`; with the default
        ``strict=False``, names omitted fall back to :attr:`fixed_params` and
        misspelled names are silently ignored. Use ``strict=True`` whenever the
        dict is built by hand, especially in a joint model: it calls
        :meth:`check_params` first, so a missing or unknown name raises
        ``ValueError``. :meth:`factor` always uses strict. Traceable under
        ``jax.jit`` (the strict check reads names only).
        """
        import jax.numpy as jnp

        if strict:
            self.check_params(draws)
        params = self.merge_params(draws)
        result = self._run(params)
        scored = result
        if self.outputs is not None:
            # Every name, so a target may score an intermediate (keep=False).
            scored = self.outputs.evaluate(result, params, names=self.outputs.keys())
        ll = self.targets.log_likelihood(scored, params)
        ok = True if result.solver is None else result.solver.ok
        fail = jnp.asarray(-1.0e30, dtype=jnp.result_type(ll))
        ll = jnp.where(ok, ll, fail)
        ll = jnp.nan_to_num(ll, nan=-1.0e30, posinf=-1.0e30, neginf=-1.0e30)
        return ll

    def sample_params(
        self,
        prefix: str = "",
        *,
        given: Mapping[str, Any] | None = None,
        record: bool = True,
    ) -> dict[str, Any]:
        """Sample this model's priors under ``prefix`` inside a numpyro model.

        Each prior site is sampled as ``numpyro.sample(prefix + name, ...)``,
        unless ``given`` supplies its value (a hierarchical member value, a
        parameter shared with another model, or a value held fixed). With
        ``record=True`` every given value is also stored as
        ``numpyro.deterministic(prefix + name, value)``, so posterior samples carry
        it and :meth:`local_params` can rebuild the full dict. Returns the
        local-name dict: prior sites in :meth:`site_priors` order, then given
        names that are not prior sites (``fixed_params`` overrides), in ``given``
        order.

        A given value replaces the prior entirely: neither its density nor its
        support applies. A hierarchical value such as ``exp(mu + tau * z)`` is
        unbounded, so the model must run sensibly across the whole range the
        hierarchy can reach (a fixed-step Euler solve that goes unstable at large
        rates puts cliffs in the likelihood there).

        With ``prefix=""`` and ``record=True``, a given value whose name is already
        a site in the joint model gives numpyro's duplicate-site error; pass
        ``record=False`` or use a prefix. Plate members and centred hierarchical
        children are not stratified by ``wf.lhs``; they are filled by ``Predictive``
        (see :class:`~summer4.epi.calibration.posterior.NumpyroPosterior`).

        Example, a two-model joint model with a hierarchical shared rate::

            rec = jnp.exp(mu + tau * z)  # mu, tau, z sampled above, non-centred
            pa = bm_a.sample_params("a.", given={"recovery": rec}); bm_a.factor("a", pa)
            pb = bm_b.sample_params("b.", given={"recovery": rec}); bm_b.factor("b", pb)

        Raises:
            ValueError: if a ``given`` key is not a prior site or a ``fixed_params`` name.
        """
        numpyro = _require_numpyro()
        given_map = dict(given or {})
        local_names = set(self.prior_names()) | set(_params_as_dict(self.fixed_params))
        bad = sorted(set(given_map) - local_names)
        if bad:
            raise ValueError(
                f"given names are not parameters of this model: {bad} "
                "(not a prior site or a fixed_params name)"
            )
        out: dict[str, Any] = {}
        for prior in self.site_priors():
            if prior.name in given_map:
                out[prior.name] = given_map[prior.name]
            else:
                out[prior.name] = numpyro.sample(prefix + prior.name, prior.to_numpyro())
        if record:
            for name, value in given_map.items():
                numpyro.deterministic(prefix + name, value)
        for name, value in given_map.items():
            if name not in out:
                out[name] = value
        return out

    def factor(self, name: str, params: Mapping[str, Any]) -> None:
        """Add this model's strict log-likelihood to a numpyro model as factor ``name``.

        Exactly::

            numpyro.factor(name, self.log_likelihood(params, strict=True))
        """
        numpyro = _require_numpyro()
        numpyro.factor(name, self.log_likelihood(params, strict=True))

    def local_params(self, draws: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
        """Rebuild this model's local-name dict from joint-model site names.

        The inverse of :meth:`sample_params`' naming. Every prior site must be
        present as ``draws[prefix + name]``. A fixed name present as
        ``draws[prefix + name]`` (an override recorded by ``sample_params``) is also
        returned. Order: prior sites in :meth:`site_priors` order, then fixed names
        in ``fixed_params`` order. Other keys (other models' sites, hyperparameters,
        plate offsets) are ignored. Works on any leaf shape, batched draws included.
        With ``prefix=""`` any key equal to a fixed name is taken as an override,
        including another model's bare site or a hyperparameter of that name; use a
        prefix when several models share the draws.

        Raises:
            ValueError: if a prior site is absent from ``draws``.
        """
        prior_names = self.prior_names()
        missing = sorted(prefix + name for name in prior_names if prefix + name not in draws)
        if missing:
            raise ValueError(
                f"draws lack sites for this model's priors: {missing}. "
                "Sample them with sample_params(prefix), or record given values (record=True)."
            )
        out: dict[str, Any] = {name: draws[prefix + name] for name in prior_names}
        for name in _params_as_dict(self.fixed_params):
            if name not in out and prefix + name in draws:
                out[name] = draws[prefix + name]
        return out

    def _ensure_potential(self, rng_key: Any | None = None) -> tuple[Any, Any, Any]:
        """Lazily build unconstrained potential / postprocess via ``initialize_model``."""
        from jax import random
        from numpyro.infer.util import initialize_model  # type: ignore[import-untyped]

        _require_numpyro()
        if self._potential_fn is not None:
            assert self._postprocess_fn is not None and self._init_z is not None
            return self._potential_fn, self._postprocess_fn, self._init_z

        key = random.PRNGKey(0) if rng_key is None else rng_key
        params_info, potential_fn, postprocess_fn, _trace = initialize_model(
            key, self.numpyro_model()
        )
        self._potential_fn = potential_fn
        self._postprocess_fn = postprocess_fn
        self._init_z = params_info.z
        return potential_fn, postprocess_fn, params_info.z

    @property
    def potential_fn(self) -> Any:
        """Unconstrained potential ``-log_density`` (for optax / multi-start).

        Traceable under ``jax.jit``. Built lazily via numpyro
        ``initialize_model`` on first access.
        """
        potential, _post, _z = self._ensure_potential()
        return potential

    @property
    def postprocess_fn(self) -> Any:
        """Map unconstrained values to constrained parameters (numpyro ``initialize_model``)."""
        _potential, postprocess, _z = self._ensure_potential()
        return postprocess

    def log_density(self, unconstrained: Mapping[str, Any]) -> Any:
        """Joint log density at an **unconstrained** site dict (NUTS space).

        Traceable under ``jax.jit``. Equals ``-potential_fn(unconstrained)``.
        """
        return -self.potential_fn(dict(unconstrained))

    def _site_transforms(self) -> dict[str, Any]:
        """Per-site bijectors from unconstrained space onto prior support."""
        from numpyro.distributions.transforms import biject_to  # type: ignore[import-untyped]

        _require_numpyro()
        return {p.name: biject_to(p.to_numpyro().support) for p in self._sites}

    def constrain(self, z: Mapping[str, Any]) -> dict[str, Any]:
        """Map unconstrained site values to constrained parameters.

        Elementwise on array leaves, so a leading batch axis is fine under
        ``jax.vmap`` / ``jax.lax.map``.
        """
        import jax.numpy as jnp

        transforms = self._site_transforms()
        out: dict[str, Any] = {}
        for name, transform in transforms.items():
            if name not in z:
                raise KeyError(f"constrain missing site {name!r}.")
            out[name] = transform(jnp.asarray(z[name]))
        return out

    def unconstrain(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Map constrained parameters to unconstrained site values.

        Elementwise on array leaves (batch axis allowed).
        """
        import jax.numpy as jnp

        transforms = self._site_transforms()
        out: dict[str, Any] = {}
        for name, transform in transforms.items():
            if name not in params:
                raise KeyError(f"unconstrain missing site {name!r}.")
            out[name] = transform.inv(jnp.asarray(params[name]))
        return out

    def init_point(self, seed: int = 0) -> dict[str, Any]:
        """numpyro's initial point for this model: an **unconstrained** site dict.

        Drawn by ``numpyro.infer.util.initialize_model`` (``init_to_uniform``)
        with ``PRNGKey(seed)``; the same space as :meth:`log_density`.
        """
        from jax import random
        from numpyro.infer.util import initialize_model

        _require_numpyro()
        params_info = initialize_model(random.PRNGKey(int(seed)), self.numpyro_model())[0]
        return dict(params_info.z)

    def find_map(
        self,
        init: Mapping[str, Any] | None = None,
        *,
        steps: int = 500,
        optimizer: Any | None = None,
        seed: int = 0,
    ) -> Any:
        """Maximise the joint density from one start; return the :class:`OptimizeRun`.

        ``run.best_params`` is the MAP estimate as a dict of constrained values;
        ``run.extend(steps)`` keeps optimising. ``optimizer`` is any optax
        ``GradientTransformation`` (default ``optax.adam(0.05)``); ``init`` is an
        unconstrained site dict (default :meth:`init_point`). Exactly::

            z0 = model.init_point(seed) if init is None else init
            start = wf.Candidates.from_z(model, {k: jnp.asarray(v)[None] for k, v in z0.items()})
            return wf.optimize(model, start, method=wf.Optax(optimizer or optax.adam(0.05)),
                               max_steps=steps, chunk_steps=min(50, steps), seed=seed)
        """
        import jax.numpy as jnp

        from summer4.epi.calibration.workflow.candidates import Candidates
        from summer4.epi.calibration.workflow.optimize import Optax, optimize

        optax = _require_optax()
        z0 = self.init_point(seed) if init is None else dict(init)
        start = Candidates.from_z(self, {k: jnp.asarray(v)[None] for k, v in z0.items()})
        steps = max(1, int(steps))
        return optimize(
            self,
            start,
            method=Optax(optax.adam(0.05) if optimizer is None else optimizer),
            max_steps=steps,
            chunk_steps=min(50, steps),
            seed=seed,
        )

    def sample(
        self,
        kernel: Any = "nuts",
        *,
        init: Any = None,
        stop: Any = None,
        num_warmup: int = 500,
        num_samples: int = 500,
        num_chains: int = 1,
        seed: int = 0,
        chain_method: str = "auto",
        progress_bar: bool = False,
        **kernel_kwargs: Any,
    ) -> Any:
        """Run MCMC on this model and return the resumable :class:`MCMCRun`.

        ``kernel`` is a numpyro kernel you built from :meth:`numpyro_model`
        (``NUTS(model.numpyro_model(), target_accept_prob=0.95)``), or a name —
        ``"nuts"``, ``"aies"``, ``"ess"``, ``"sa"`` — built with
        ``**kernel_kwargs``. ``init`` seeds the chains from :class:`Candidates`.
        With ``stop=None`` the run takes ``num_samples`` draws per chain in one
        chunk; with a :class:`StopRule` it samples in chunks of ``num_samples``
        until the rule decides. ``run.idata`` is the ``arviz.InferenceData``.
        Exactly::

            return wf.run_mcmc(model, init, make_kernel=lambda: kernel_object,
                               num_chains=num_chains, num_warmup=num_warmup,
                               chunk_samples=num_samples,
                               stop=stop or (lambda row: (True, "num_samples")),
                               seed=seed, chain_method=chain_method,
                               progress_bar=progress_bar)

        where ``kernel_object`` is ``kernel`` or the named kernel class applied to
        ``model.numpyro_model()``. ``chain_method="auto"`` currently
        means vectorized; ``"parallel"`` (one chain per device) is opt-in and fails on
        recent JAX with the adaptive default solver (works with ``solver="euler"``); see
        :func:`summer4.epi.calibration.resolve_chain_method`.
        """
        from numpyro.infer import AIES, ESS, NUTS, SA  # type: ignore[import-untyped]

        from summer4.epi.calibration.workflow.mcmc import run_mcmc

        _require_numpyro()
        if isinstance(kernel, str):
            key = kernel.strip().lower()
            kernels: dict[str, Any] = {"nuts": NUTS, "aies": AIES, "ess": ESS, "sa": SA}
            if key not in kernels:
                raise ValueError(
                    f"Unknown kernel {kernel!r}; expected a numpyro kernel or one of "
                    f"{sorted(kernels)}."
                )
            if key in ("aies", "ess") and int(num_chains) < 2:
                raise ValueError(f"{key} requires num_chains >= 2 (ensemble walkers).")
            kernel_object = kernels[key](self.numpyro_model(), **kernel_kwargs)
        else:
            if kernel_kwargs:
                raise ValueError(
                    "kernel keyword arguments are sugar for a named kernel; configure "
                    f"the {type(kernel).__name__} you passed instead."
                )
            kernel_object = kernel
        return run_mcmc(
            self,
            init,
            make_kernel=lambda: kernel_object,
            num_chains=int(num_chains),
            num_warmup=int(num_warmup),
            chunk_samples=int(num_samples),
            stop=_one_chunk if stop is None else stop,
            seed=int(seed),
            chain_method=chain_method,
            progress_bar=progress_bar,
        )

    def prior_names(self) -> tuple[str, ...]:
        """Names of every sampled site (top-level priors and hierarchical scales)."""
        return tuple(p.name for p in self._sites)

    def site_priors(self) -> tuple[Prior, ...]:
        """Prior objects for every sampled site (same order as :meth:`prior_names`)."""
        return self._sites

    def posterior_runs(
        self,
        draws: Any,
        *,
        n: int | None = 1000,
        burn_in: int = 0,
        seed: int = 0,
        scenarios: Mapping[str, Any] | None = None,
        batch_size: int = 64,
        params_fn: Callable[[Mapping[str, np.ndarray]], Mapping[str, Any]] | None = None,
    ) -> Any:
        """Batched forward runs under scenarios; see :class:`PosteriorRuns`.

        ``draws`` is an ``arviz.InferenceData``, a ``wf.MCMCRun`` (its draws), a
        ``wf.OptimizeRun`` (its best points), ``wf.Candidates`` from any stage
        (via ``.params``), or a mapping of constrained site arrays with leading
        axis ``n``. ``scenarios`` maps names to ``None`` (baseline) or
        :class:`Scenario`. Draw the result with ``wf.plot_spaghetti``,
        ``wf.plot_ribbons`` and ``wf.plot_scenarios``.

        ``params_fn`` replays a joint posterior through this model. Sites are
        flattened to a leading draw axis (plate sites allowed), cast to float,
        subsampled with ``n`` and ``seed``, and handed once, batched, to ``params_fn``, which must
        return this model's local parameter arrays with the same leading axis.
        The result goes through :meth:`check_params` (so a mis-mapped replay
        fails) and each value must be one scalar per draw. Typical call::

            bm_a.posterior_runs(run.idata, params_fn=lambda d: bm_a.local_params(d, "a."))

        ``PosteriorRuns.draws`` then holds the local dict.
        """
        from summer4.epi.calibration.posterior_runs import run_posterior

        return run_posterior(
            self,
            draws,
            n=n,
            burn_in=burn_in,
            seed=seed,
            scenarios=scenarios,
            batch_size=batch_size,
            params_fn=params_fn,
        )


__all__ = [
    "BayesianModel",
    "SampleKind",
]
