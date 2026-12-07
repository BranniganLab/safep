"""Tests for numerical helpers and reduced-potential conversion."""

import numpy as np
import pandas as pd
from scipy.constants import R, calorie
import pytest
from safep.helpers import cum_Fn, get_Rsq, pdf_Fn
from safep.processing import u_nk_from_DF

@pytest.mark.xfail(reason="This tests a potential bug")
def test_r_squared_uses_variation_in_observations():
    """Given: Observations and predictions with a known residual error.
    When: The coefficient of determination is calculated.
    Then: Residual variance is compared with variation in the observations.
    """
    x = np.array([0.0, 1.0, 2.0])
    observed = np.array([0.0, 10.0, 20.0])
    predicted = np.array([0.0, 10.0, 15.0])
    assert np.isclose(get_Rsq(x, observed, predicted), 0.875)


def test_normal_wrappers_match_known_values():
    """Given: A standard normal distribution evaluated at its center.
    When: Its cumulative and density functions are evaluated.
    Then: They match the standard normal's known values.
    """
    assert np.isclose(cum_Fn(0, 0, 1), 0.5)
    assert np.isclose(pdf_Fn(0, 0, 1), 1 / np.sqrt(2 * np.pi))


def test_u_nk_conversion_scales_energy_and_removes_equilibration():
    """Given: Forward energy differences at several simulation steps.
    When: They are converted into reduced potentials after equilibration.
    Then: Time filtering, state indexes, and energy units are preserved.
    """
    data = pd.DataFrame(
        {
            "step": [0, 1, 2],
            "FromLambda": [0.0] * 3,
            "ToLambda": [1.0] * 3,
            "dE": [1.0, 2.0, 3.0],
        }
    )
    temperature = 300.0
    result = u_nk_from_DF(data, temperature, eqTime=1, warnings=False)
    assert result.index.names == ["time", "fep-lambda"]
    assert result.index.tolist() == [(1, 0.0), (2, 0.0)]
    np.testing.assert_allclose(result[0.0], [0.0, 0.0])
    np.testing.assert_allclose(
        result[1.0], np.array([2.0, 3.0]) * (1000 * calorie) / (R * temperature)
    )
