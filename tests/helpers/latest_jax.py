"""Strict expected failures for known problems on JAX >= 0.11 (the ``latest`` environment).

Both markers are strict: once the problem is gone the xfail turns into a failure, and the
marker should be removed.

- ``CX45_XFAIL`` / ``cx45_xfail``: parallel chains through the adaptive diffrax solve fail
  in equinox's closure-convert check (``futureplans/parallel-chains-diffrax-grad.md``).
- ``PARALLEL_RECOMPILE_XFAIL``: the first sampling chunk under parallel chains compiles once
  more than the second-chunk steady state on JAX >= 0.11 (a pmap input-sharding cache miss;
  ``futureplans/mcmc-chunk-cache-parallel-latest.md``).
"""

from __future__ import annotations

import jax
import pytest

JAX_AT_LEAST_0_11 = tuple(int(part) for part in jax.__version__.split(".")[:2]) >= (0, 11)


def cx45_xfail(raises: type[BaseException] = ValueError) -> pytest.MarkDecorator:
    """Return the strict CX45 xfail; ``raises`` is the type the failing test surfaces."""
    return pytest.mark.xfail(
        JAX_AT_LEAST_0_11,
        raises=raises,
        strict=True,
        reason=(
            "CX45: on JAX >= 0.11, parallel chains through an adaptive diffrax solve fail in "
            "equinox's closure-convert check (futureplans/parallel-chains-diffrax-grad.md)."
        ),
    )


CX45_XFAIL = cx45_xfail()


PARALLEL_RECOMPILE_XFAIL = pytest.mark.xfail(
    JAX_AT_LEAST_0_11,
    raises=AssertionError,
    strict=True,
    reason=(
        "On JAX >= 0.11 the first sampling chunk compiles once more under parallel chains "
        "(pmap input-sharding cache miss, not CX45; "
        "futureplans/mcmc-chunk-cache-parallel-latest.md)."
    ),
)
