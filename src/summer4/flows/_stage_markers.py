"""Stage markers: the type parameter of :class:`~summer4.flows.rates.RateOps`.

A leaf module with no summer4 imports, so both ``rates`` and ``stages`` can use it.
The markers exist for the type checker only; nothing is instantiated. They form the
lattice ``Run <= Step <= Post`` as a subclass chain, so a ``RateOps[Run]`` is accepted
wherever a ``RateOps[Step]`` or a ``RateOps[Post]`` is expected.
"""

from __future__ import annotations


class Post:
    """Stage marker: may read post-solve outputs. The top of the lattice."""


class Step(Post):
    """Stage marker: may read time, state and flows (and everything a run-stage node reads)."""


class Run(Step):
    """Stage marker: reads parameters and constants only. The bottom of the lattice."""
