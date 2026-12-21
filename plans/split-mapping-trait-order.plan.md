# Split mapping weights follow trait order

## Problem

`Split(prop, {...})` with mapping keys written in a different order from the
property's traits put each weight on the wrong trait.

## Cause

`_validate_weights` stacked the weight table in the mapping's insertion order,
but the table is indexed by trait code.

## Fix

Stack the weights in `prop.traits` order (`keys = tuple(prop.traits)` in
`src/summer4/flows/initial.py`). Validation of missing, extra and `REMAINDER`
keys is unchanged.

## Tests

`tests/test_initial_population.py`: out-of-order keys, with a number and with
`REMAINDER`; a three-trait run-stage `Param` weight with `normalize=True`; two
key orders of the same weights share one plan digest.

## Notebook

`examples/notebooks/10-initial-population.ipynb`, section 5b: weights written as
`old, young, middle` for traits `young, middle, old`; the table shows each weight
on its own trait.
