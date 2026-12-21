# Typed stages

Implements Step 43 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44.

Closes `CX34`. Typing only: no runtime behaviour changes, and no existing test is edited.

## Decisions

### `defer`: the typed form works

`defer(fn)` returns a `_Deferred` protocol with three overloads of `__call__`, not a
`Callable[..., Defer[Any]]`:

1. `(*args: Operand, **kwargs: Operand) -> Defer[Run]`: numbers and arrays only. Without this
   overload mypy cannot solve `S` and a bare `x = defer(f)(1.0)` asks for an annotation.
2. `[S: Post](*args: RateOps[S] | Operand, **kwargs: ...) -> Defer[S]`: `S` is the largest
   stage of the arguments (mypy joins the covariant parameter).
3. `(*args: RateOps[Any] | Operand | Quantity, **kwargs: ...) -> Defer[Post]`: a save spec
   (`Compartments()`, `FlowMass(...)`) among the arguments, which are post-stage but not `RateOps`.

The union with `Operand` did not defeat the join. The fallback the plan allowed was not needed.
`Defer` and `Lookup` are `[S: Post = Any]`, as in the spike.

## Warts (documented, not fought)

- The error code depends on context: an operator written inline in a slot is `[operator]`, through
  a variable `[arg-type]`; `dict` values and keyword slots add `[dict-item]`. The cases in
  `tests/typing/stage_slots_reject.py` go through a variable.
- A post-op on a run-stage receiver (`Param("b").rolling(7)`) type-checks, because `RateOps[Run]`
  is a subtype of `RateOps[Post]`. The step 53 runtime check stays.
- `np.sin(expr)` is `Any` (NumPy stubs).
- Mixing an array with a rate in `maximum` / `minimum` / `clip` type-checks for any stage (the
  array is legal next to a post-stage operand); the runtime still rejects it for a run or step
  rate.
- `Compartments() + rate` and the other save-spec operators take `Any` (they forward to the
  `Saved` leaf), so their operand is unchecked.

## Deviations from the plan, and why

- **`TableInterp` is a `RateOps[Step]` leaf, not generic.** Its `arg` defaults to `Time()`, and
  mypy rejects a default of type `Time` for a field typed `RateOps[S]`. A `RateOps[Run]` argument
  is accepted (covariance) but the node is typed `Step`.
- **`Capture.inner`, `Multiply.value`, `Overwrite.value`, `Transform.args`, flow `rate` and
  `ForceOfInfection.contact_rate` / `exponent` are typed `RateOps[Step]`** (fields, not only
  `__init__`), so a built flow carries its stage.
- **`custom_kind.args`, `AdjustSpec` and `SplitSpec`** take `RateOps[Step] | float` (the roadmap's
  slot list). `SplitValue`, the normalised internal form, stays `float | RateOps[Any]`; a small
  `_number` helper replaces three `float(cast(float, value))` in `join.py` (removing a `cast`,
  same behaviour: it raises `TypeError` only for a rate-valued proportion, which the callers had
  already excluded).
- **Likelihood `sd=` / `dispersion=`** are `float | Prior | RateOps[Run]`: a `Prior` was already
  accepted (`resolve_scale`) so the slot keeps it.
- **Operators take `Operand`** (`float | np.ndarray | np.generic | jax.Array`) rather than `float`
  alone, since an array beside a rate was valid. `Operand` and `EvaluatedValue` are `type` aliases
  whose names (`jax`, `GroupedRate`, `PropertyData`, `Output`, `Quantity`) are imported under
  `TYPE_CHECKING`; `rates.py` has `from __future__ import annotations` and the aliases are lazy.
- **Save-spec operators** (`_PostOpChain` in `results/plan.py`) return `RateOps[Post]`; the
  `OutputSet` methods that build outputs (`set`, `ref`, `__getitem__`, `aggregate`, `cumsum`, ...)
  return `RateOps[Post]`.
- **`tests/conftest.py` is new** (none existed): it only holds `collect_ignore = ["typing"]`.
- The typing test takes about 1 second with a warm mypy cache and about 6 seconds cold (including
  the ssh round trip), so it is not marked `slow`.
