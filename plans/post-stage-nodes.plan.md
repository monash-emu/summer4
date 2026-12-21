Implements Step 37 of `plans/phase-m-revised.plan.md`; notebook: 27, written in step 44.

Deviations:

- `_quantity_bytes` stays private in `results/plan.py`; `results/expr.py` imports it by its private name
  rather than moving or renaming it, so `plan.py` is untouched.
- `PostOp` raises `AttributeError` (as `OutputExpr._call` does today) for a method outside `POST_METHODS`;
  the plan did not name the exception type.
- `PostValue.__rate_bytes__` treats a JAX tracer as untraceable by `isinstance(value, jax.core.Tracer)`;
  every other value, including a Python `int` or `bool`, digests as dtype, shape and bytes of `np.asarray(value)`.
- `Defer` stores its keyword arguments sorted by name, so `eval_post` passes them to the function in that order
  (`OutputExpr` kept call order). Only a function that takes two `Output` keywords and relies on which comes
  first for the return-shape contract can notice; step 38 inherits this.
