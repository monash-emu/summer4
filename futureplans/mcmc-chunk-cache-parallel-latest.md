# Parallel chains: one extra compile in the first sampling chunk on JAX >= 0.11

Not `CX45` (no diffrax or equinox is involved).

## Symptom

`tests/test_calib_mcmc_chunk_cache.py::test_after_warmup_until_matches_numpyro[parallel]` fails in
the `latest` pixi environment with `assert stop.compiles[1:] == [0, 0]` -> `[1, 0]`: the first
sampling chunk after warmup compiles the chunk function, and the second chunk compiles it
again. From the third chunk on nothing compiles. The `default` environment gets `[0, 0]`.
Vectorized chains are fine in both.

## Reproduction

```
pixi run -e latest pytest tests/test_calib_mcmc_chunk_cache.py::test_after_warmup_until_matches_numpyro -q
```

Versions: `latest` = JAX 0.11.1, numpyro 0.21.0; `default` = JAX 0.6.2, numpyro 0.18.0
(10 host devices in both on the laptop).

## What was established

- It is a real XLA compile, not a counting artefact: `jax_log_compiles` shows two full
  `Finished XLA compilation of jit(_fun)` (about 0.24 s each) in the sampling phase, with
  identical global shapes and argument shardings in the log message.
- It is not summer4's cache: `_ChainMapCache` holds one `jax.pmap(fn)` for the run, and the
  second call reuses that same object.
- It reproduces with plain `jax.pmap` and no numpyro: `f = jax.pmap(lambda x: x*2+1)`;
  `f(jnp.ones((2,3)))` compiles, `f(f_output)` compiles once more on JAX 0.11.1 (not on 0.6.2),
  and a third call is cached. So the first chunk's inputs (unsharded arrays from the warmup
  state) and the later chunks' inputs (pmap outputs, already sharded) get different cache
  entries in JAX >= 0.11's pmap. A one-off cost per run (a few hundred ms here, longer for
  a big model), not a per-chunk cost.

## Ruled out

- numpyro's pmap construction (the plain `jax.pmap` probe shows it without numpyro).
- A different function object or closure between chunks.
- Counter artefact (the compile events are real compilations).
- Not checked: which JAX release between 0.6.2 and 0.11.1 introduced it; the xfail uses 0.11.

## Done looks like

Either JAX stops compiling twice, or the first chunk's inputs are placed with the sharding
pmap outputs have (for example `jax.device_put` of the state to the pmap sharding in
`_ChainMapCache`), so the steady state is `[0, 0]`. Then remove `PARALLEL_RECOMPILE_XFAIL`
(`tests/helpers/latest_jax.py`) from `tests/test_calib_mcmc_chunk_cache.py`.
