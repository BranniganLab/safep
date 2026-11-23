"""Tests of bootstrap summary statistics."""

import numpy as np
import pandas as pd
import pytest

from safep.processing import bootstrap_estimate, get_empirical_CI, get_limits


def test_get_limits_summarizes_each_sample_size():
    """Given: Bootstrap samples in two sample-size groups.
    When: Means and one-standard-deviation limits are calculated.
    Then: Each group's limits and mean match their analytical values.
    """
    samples = pd.DataFrame({"variable": [10, 10, 20, 20], "value": [1, 3, 4, 8]})
    upper, lower, means = get_limits(samples)
    np.testing.assert_allclose(means, [2, 6])
    np.testing.assert_allclose(lower, [1, 4])
    np.testing.assert_allclose(upper, [3, 8])


def test_bootstrap_rejects_unknown_estimator():
    """Given: An energy table and an unsupported estimator.
    When: Bootstrap estimates are requested.
    Then: A ValueError identifies the unsupported estimator.
    """
    index = pd.MultiIndex.from_tuples([(0, 0.0)], names=["time", "fep-lambda"])
    energies = pd.DataFrame({0.0: [0.0]}, index=index)
    with pytest.raises(ValueError, match="unknown estimator"):
        bootstrap_estimate(energies, estimator="unknown")


def test_empirical_ci_contains_central_95_percent():
    """Given: Ordered empirical samples from 0 through 200.
    When: A 95 percent confidence interval is requested.
    Then: Its limits are the 2.5th and 97.5th percentiles.
    """
    samples = pd.DataFrame({"variable": [100] * 201, "value": np.arange(201)})
    upper, lower, means = get_empirical_CI(samples, CI=0.95)
    np.testing.assert_allclose(lower, [5])
    np.testing.assert_allclose(upper, [195])
    np.testing.assert_allclose(means, [100])


def test_bootstrap_exp_with_constant_state_offsets():
    """Given: Two states with a constant free energy difference of two.
    When: EXP bootstrap estimates are drawn at multiple sample sizes.
    Then: Every forward, backward, and mean estimate equals two.
    """
    index = pd.MultiIndex.from_product(
        [range(4), [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    energies = pd.DataFrame(
        [[0.0, 2.0] if state == 0 else [-2.0, 0.0] for _, state in index],
        index=index,
        columns=[0.0, 1.0],
    )
    mean, forward, backward = bootstrap_estimate(
        energies, estimator="EXP", iterations=3, schedule=[50, 100]
    )
    for result in (mean, forward, backward):
        assert result.groupby("variable").size().to_dict() == {50: 3, 100: 3}
        np.testing.assert_allclose(result.value, 2.0)
