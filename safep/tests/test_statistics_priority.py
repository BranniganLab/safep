"""Tests of bootstrap summary statistics."""

import numpy as np
import pandas as pd
import pytest

from safep.processing import bootstrap_estimate, get_limits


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
