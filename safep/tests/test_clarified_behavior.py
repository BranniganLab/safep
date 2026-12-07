"""Tests for behavioral expectations confirmed during coverage review."""

import numpy as np
import pandas as pd
import pytest

from safep.TI import harmonicWall_U, harmonicWall_dUdL, make_harmonicWall
from safep.estimators import do_estimation
from safep.moving_wall_TI import ColvarsTraj, MovingWallConfig
from safep.RFEP_analysis import get_precomputed_gradients

@pytest.mark.xfail(reason="This tests a potential bug")
def test_harmonic_wall_at_zero_is_active():
    """Given: An upper harmonic wall at coordinate zero.
    When: Energy and derivative are calculated outside the wall.
    Then: The wall contributes the expected energy and gradient.
    """
    wall = make_harmonicWall(FC=0, targetFC=2, upperWalls=0, decoupling=False)
    assert harmonicWall_U(wall, 2, 0.5) == pytest.approx(2)
    assert harmonicWall_dUdL(wall, 2, 0.5) == pytest.approx(4)

@pytest.mark.xfail(reason="This tests a potential bug")
def test_precomputed_gradients_do_not_change_input():
    """Given: A quadratic restraint with a missing endpoint gradient.
    When: Precomputed gradients are extracted.
    Then: The input trajectory retains its original missing value.
    """
    restraint = {"name": "wall", "lambdaExponent": 2, "decoupling": True}
    trajectory = {"wall": {"L": [0.0, 1.0], "dAdL": [-2.0, np.nan]}}
    get_precomputed_gradients(restraint, trajectory)
    assert np.isnan(trajectory["wall"]["dAdL"][-1])

@pytest.mark.xfail(reason="This tests a potential bug")
def test_unknown_estimator_returns_empty_dataframes():
    """Given: Valid energy samples and an unknown estimator name.
    When: Estimation is requested.
    Then: Empty per-window and cumulative dataframes are returned.
    """
    index = pd.MultiIndex.from_tuples([(0, 0.0)], names=["time", "fep-lambda"])
    energies = pd.DataFrame({0.0: [0.0]}, index=index)
    per_window, cumulative = do_estimation(energies, method="unknown")
    assert per_window.empty
    assert cumulative.empty


def test_moving_wall_stage_boundaries_exclude_upper_bound():
    """Given: Samples immediately before and on stage boundaries.
    When: Moving-wall stages are assigned.
    Then: Each boundary sample belongs to the following stage.
    """
    config = MovingWallConfig(
        {
            "stepsperstage": 10,
            "stages": 2,
            "initialequil": 0,
            "initialWall": 4,
            "finalWall": 2,
        }
    )
    trajectory = ColvarsTraj(pd.DataFrame({"DBC": [1, 1, 1, 1]}, index=[0, 9, 10, 19]))
    trajectory.get_stages(config)
    assert trajectory.stage.tolist() == [0, 0, 1, 1]
