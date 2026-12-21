"""``posterior_runs`` keeps time-free and array-valued outputs beside the series block."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tests.test_epi_calibration import _sir_fixture

from summer4 import Compartments, OutputSet, Param, Property
from summer4.epi.calibration import BayesianModel, Scenario, Uniform

STATE = Property("state", ("S", "I", "R"))
INFECTIONS = np.array([0.2, 0.3, 0.4, 0.5])
RECOVERIES = np.array([0.08, 0.1, 0.12, 0.15])
DRAWS = {"infection": INFECTIONS, "recovery": RECOVERIES}


def _bm(outputs: OutputSet) -> BayesianModel:
    cm, y0, targets, params, _ = _sir_fixture()
    return BayesianModel(
        cm,
        params,
        priors=(Uniform("infection", 0.05, 0.8), Uniform("recovery", 0.05, 0.5)),
        targets=targets,
        outputs=outputs,
        y0=y0,
        run_kwargs=dict(t0=0.0, t1=40.0, dt=1.0, solver="euler"),
    )


def _series_only() -> OutputSet:
    outputs = OutputSet()
    outputs["I"] = Compartments(where=STATE["I"]).sum_by()
    return outputs


def _with_extras() -> OutputSet:
    outputs = _series_only()
    outputs["total"] = outputs.ref("I").integrate()
    outputs["r0"] = Param("infection") / Param("recovery")
    return outputs


def _runs(outputs: OutputSet, **kwargs: Any) -> Any:
    return _bm(outputs).posterior_runs(DRAWS, n=None, batch_size=3, **kwargs)


def test_parameter_only_output_is_the_ratio_of_the_draws() -> None:
    runs = _runs(_with_extras())
    r0 = runs.samples("baseline", "r0")
    assert r0.shape == (4,)
    np.testing.assert_allclose(r0, INFECTIONS / RECOVERIES, rtol=1e-6)
    assert runs.array_names == ("total", "r0")
    assert runs.output_names == ("I",)


def test_time_free_integral_is_the_trapezoid_of_each_draws_series() -> None:
    runs = _runs(_with_extras())
    total = runs.samples("baseline", "total")
    series = runs.samples("baseline", "I")
    assert total.shape == (4,)
    t = runs.times
    expected = np.sum((series[:, :-1] + series[:, 1:]) * 0.5 * np.diff(t), axis=1)
    np.testing.assert_allclose(total, expected, rtol=1e-5)
    assert len(np.unique(total)) == 4  # draws differ, so this is not a constant


def test_time_free_only_output_set_has_no_series_and_reads_as_an_array() -> None:
    outputs = OutputSet()
    outputs.set("I", Compartments(where=STATE["I"]).sum_by(), keep=False)
    outputs["total"] = outputs.ref("I").integrate()
    runs = _runs(outputs)
    assert runs.output_names == ()
    assert "total" in runs.array_names
    total = runs.samples("baseline", "total")
    assert total.shape == (4,)
    series = _runs(_series_only()).samples("baseline", "I")
    expected = np.sum((series[:, :-1] + series[:, 1:]) * 0.5 * np.diff(runs.times), axis=1)
    np.testing.assert_allclose(total, expected, rtol=1e-5)


def test_differences_rejects_a_time_free_output_before_indexing() -> None:
    runs = _runs(_with_extras())
    with pytest.raises(ValueError, match="is not a time series"):
        runs.differences("baseline", {"total": "total"}, at=10.0)


def test_series_block_is_identical_with_and_without_extra_outputs() -> None:
    plain = _runs(_series_only())
    extra = _runs(_with_extras())
    assert plain.array_names == ()
    assert plain.output_names == extra.output_names == ("I",)
    assert np.array_equal(plain.samples("baseline", "I"), extra.samples("baseline", "I"))
    assert np.array_equal(plain.times, extra.times)
    plain_q = plain.quantiles()["baseline"]
    extra_q = extra.quantiles()["baseline"]
    assert list(extra_q.columns) == list(plain_q.columns)  # series only
    assert np.array_equal(plain_q.to_numpy(), extra_q.to_numpy())


def test_array_quantiles_match_numpy_quantiles_of_r0() -> None:
    runs = _runs(_with_extras(), scenarios={"a": None, "b": Scenario()})
    q = (0.1, 0.5, 0.9)
    frames = runs.array_quantiles(q=q)
    assert set(frames) == {"a", "b"}
    frame = frames["a"]
    assert list(frame.columns) == ["total", "r0"]
    np.testing.assert_allclose(frame.index.to_numpy(), q)
    np.testing.assert_allclose(
        frame["r0"].to_numpy(), np.quantile(INFECTIONS / RECOVERIES, q), rtol=1e-6
    )
    np.testing.assert_allclose(
        frame["total"].to_numpy(), np.quantile(runs.samples("a", "total"), q), rtol=1e-6
    )


def test_array_quantiles_rejects_a_non_scalar_array_and_names_it() -> None:
    outputs = _series_only()
    outputs["curve"] = outputs.ref("I").array()
    runs = _runs(outputs)
    assert runs.samples("baseline", "curve").shape == (4, 41)
    with pytest.raises(ValueError, match="curve"):
        runs.array_quantiles()


def test_unknown_output_lists_series_and_arrays() -> None:
    runs = _runs(_with_extras())
    with pytest.raises(KeyError, match="r0"):
        runs.samples("baseline", "nope")


def test_multi_column_series_still_raises_its_existing_error() -> None:
    outputs = _series_only()
    outputs["by_state"] = Compartments()
    with pytest.raises(ValueError, match="scalar time series"):
        _runs(outputs)
