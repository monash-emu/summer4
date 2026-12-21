"""pytest configuration shared by every test module."""

from __future__ import annotations

# ``tests/typing/`` holds source files for mypy (see ``tests/test_typed_stages.py``), with
# deliberate type errors on lines marked ``# type: ignore[...]``. They are not tests.
collect_ignore = ["typing"]
