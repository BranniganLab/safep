"""Tests for confirmed stage filtering and confidence interval requirements."""

import pandas as pd
import pytest

from safep.processing import get_empirical_CI
from safep.RFEP_analysis import read_and_sanitize_TI_data

@pytest.mark.xfail(reason="This tests a potential bug")
def test_ti_data_discards_first_sample_in_each_stage(tmp_path):
    """Given: Two stages with samples at each step and no initial equilibration.
    When: The TI trajectory is read and sanitized.
    Then: Only the first sample of each stage is removed.
    """
    trajectory = tmp_path / "restraint.traj"
    trajectory.write_text(
        "# step DBC\n" + "".join(f"{step} {step}.0\n" for step in range(20))
    )
    restraint = {
        "targetEquilSteps": 0,
        "colvar": "DBC",
        "lambdaSchedule": [0.0, 0.5],
        "targetNumSteps": 10,
    }
    result = read_and_sanitize_TI_data(restraint, ["step", "DBC"], trajectory)
    assert result.index.tolist() == list(range(1, 10)) + list(range(11, 20))
    assert result["DBC"].tolist() == list(range(1, 10)) + list(range(11, 20))
    assert result["L"].tolist() == [0.0] * 9 + [0.5] * 9


@pytest.mark.parametrize(("confidence", "count"), [(0.5, 3), (0.95, 39)])
@pytest.mark.xfail(reason="This tests a potential bug")
def test_empirical_ci_rejects_insufficient_tail_samples(confidence, count):
    """Given: Too few samples to place one observation in each confidence tail.
    When: An empirical confidence interval is requested.
    Then: The function raises an error.
    """
    samples = pd.DataFrame({"variable": [100] * count, "value": range(count)})
    with pytest.raises(ValueError):
        get_empirical_CI(samples, CI=confidence)


@pytest.mark.parametrize(("confidence", "count"), [(0.5, 4), (0.95, 40)])
@pytest.mark.xfail(reason="This tests a potential bug")
def test_empirical_ci_accepts_minimum_tail_samples(confidence, count):
    """Given: Enough samples to place one observation in each confidence tail.
    When: An empirical confidence interval is requested.
    Then: Finite ordered bounds and the mean are returned.
    """
    samples = pd.DataFrame({"variable": [100] * count, "value": range(count)})
    upper, lower, means = get_empirical_CI(samples, CI=confidence)
    assert 0 <= lower[0] <= means[0] <= upper[0] <= count - 1

@pytest.mark.xfail(reason="This tests a potential bug")
def test_empirical_ci_uses_nearest_observation_between_percentiles():
    """Given: Six ordered observations and a central 50 percent interval.
    When: Percentile endpoints fall between observations.
    Then: The nearest observations provide the interval bounds.
    """
    samples = pd.DataFrame({"variable": [100] * 6, "value": range(6)})
    upper, lower, _ = get_empirical_CI(samples, CI=0.5)
    assert lower == [1]
    assert upper == [4]
