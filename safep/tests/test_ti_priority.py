"""Analytical tests for restraint thermodynamic integration."""

import numpy as np
import pandas as pd
import pytest
import warnings

from safep.TI import harmonicWall_U, harmonicWall_dUdL, make_harmonicWall, process_TI


@pytest.mark.parametrize("coordinate", [-1.0, 0.0, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("decoupling", [False, True])
def test_wall_derivative_matches_analytical_energy(coordinate, decoupling):
    """Given: A harmonic wall with a quadratic lambda schedule.
    When: Energy and derivative are evaluated at and around both walls.
    Then: Both match the analytical expressions.
    """
    wall = make_harmonicWall(
        FC=4,
        targetFC=8,
        upperWalls=2,
        lowerWalls=0.5,
        lambdaExp=2,
        decoupling=decoupling,
    )
    wall["lambdaExponent"] = 2
    distance = (
        coordinate - 2
        if coordinate > 2
        else coordinate - 0.5 if coordinate < 0.5 else 0
    )
    coupling = 0.25
    if decoupling:
        expected_energy = 0.5 * 4 * (1 - coupling) ** 2 * distance**2
        expected_gradient = -4 * (1 - coupling) * distance**2
    else:
        expected_energy = 0.5 * (4 + 4 * coupling**2) * distance**2
        expected_gradient = 4 * coupling * distance**2
    assert harmonicWall_U(wall, coordinate, coupling) == pytest.approx(expected_energy)
    assert harmonicWall_dUdL(wall, coordinate, coupling) == pytest.approx(
        expected_gradient
    )


def test_process_ti_integrates_linear_gradient():
    """Given: Uniform lambda windows with a linear analytical gradient.
    When: Thermodynamic integration processes the samples.
    Then: Trapezoidal integration yields the exact cumulative free energy.
    """
    wall = make_harmonicWall(
        FC=0, targetFC=4, upperWalls=1, lambdaExp=2, decoupling=False
    )
    wall["lambdaExponent"] = 2
    data = pd.DataFrame({"L": [0, 0, 0.5, 0.5, 1, 1], "DBC": [2] * 6})
    per_window, cumulative = process_TI(data, wall, [0, 0.5, 1])
    np.testing.assert_allclose(per_window.dGdL, [0, 2, 4])
    np.testing.assert_allclose(per_window.error, [0, 0, 0])
    np.testing.assert_allclose(cumulative.dG, [0, 0.5, 2])
    np.testing.assert_allclose(cumulative.error, [0, 0, 0])

@pytest.mark.xfail(reason="This tests a potential bug")
def test_process_ti_nonuniform_window_uncertainty():
    """Given: A nonuniform lambda schedule and varying gradients in every window.
    When: Thermodynamic integration estimates cumulative uncertainty.
    Then: Each interval contribution uses that interval's lambda width.
    """
    wall = make_harmonicWall(FC=0, targetFC=2, upperWalls=1, decoupling=False)
    data = pd.DataFrame({"L": [0, 0, 0.2, 0.2, 1, 1], "DBC": [1, 3] * 3})
    per_window, cumulative = process_TI(data, wall, [0, 0.2, 1])
    np.testing.assert_allclose(per_window.error, [2, 2, 2])
    np.testing.assert_allclose(cumulative.error, [0, 0.4, np.sqrt(0.4**2 + 1.6**2)])

@pytest.mark.xfail(reason="This tests a potential bug")
def test_process_ti_missing_endpoint_warns(capsys):
    """Given: Samples stop before lambda one.
    When: Thermodynamic integration processes the samples.
    Then: A zero-gradient endpoint is added and a warning is issued.
    """
    wall = make_harmonicWall(FC=0, targetFC=4, upperWalls=1, decoupling=False)
    data = pd.DataFrame({"L": [0, 0, 0.5, 0.5], "DBC": [2, 2, 2, 2]})
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        per_window, _ = process_TI(data, wall, [0, 0.5, 1])
    assert per_window.loc[1, "dGdL"] == 0
    captured = capsys.readouterr()
    assert emitted or "warning" in (captured.out + captured.err).lower()
