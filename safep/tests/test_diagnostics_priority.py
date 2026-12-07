"""Tests for numerical diagnostics used by plots."""

import numpy as np
import pytest
from safep.processing import get_PDF, get_moving_ave_slope


def test_moving_average_slope_for_linear_cdf():
    """Given: A linear function sampled at evenly spaced points.
    When: Slopes are estimated over successive windows.
    Then: Every slope equals the known linear slope.
    """
    x = np.arange(6, dtype=float)
    result = get_moving_ave_slope(x, 0.25 * x + 1, window=3)
    np.testing.assert_allclose(result, [0.25] * 4)


def test_pdf_maximum_likelihood_fits_discrepancies():
    """Given: Forward and backward estimates with known discrepancies.
    When: A normal distribution is fitted by maximum likelihood.
    Then: Its fitted mean and standard deviation match those discrepancies.
    """
    forward = np.array([1.0, 2.0, 3.0, 4.0])
    backward = np.array([-0.5, -1.5, -2.0, -2.0])
    _, _, _, _, fitted, _, _, _ = get_PDF(
        forward, backward, DiscrepancyFitting="ML", binNum=3
    )
    differences = forward + backward
    np.testing.assert_allclose(fitted, [np.mean(differences), np.std(differences)])

@pytest.mark.xfail(reason="This tests a potential bug")
def test_pdf_least_squares_returns_finite_fit():
    """Given: A range of finite forward and backward discrepancies.
    When: A normal distribution is fitted by least squares.
    Then: The fit yields finite parameters and a positive scale.
    """
    forward = np.array([-1.2, -0.6, -0.2, 0.2, 0.6, 1.2])
    backward = np.zeros_like(forward)
    _, _, _, _, fitted, _, _, _ = get_PDF(forward, backward, DiscrepancyFitting="LS")
    assert np.isfinite(fitted).all()
    assert fitted[1] > 0
