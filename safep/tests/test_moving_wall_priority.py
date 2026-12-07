"""Boundary and validation tests for moving-wall thermodynamic integration."""

import numpy as np
import pandas as pd
import pytest

from safep.moving_wall_TI import ColvarsTraj, MovingWallConfig, get_total_free_energy


@pytest.fixture
def moving_config():
    """Given: A two-stage moving wall with a linear schedule.
    When: Its configuration is constructed.
    Then: It contains the timing, endpoints, and spring constant.
    """
    return MovingWallConfig(
        {
            "stepsperstage": 10,
            "stages": 2,
            "initialequil": 5,
            "initialWall": 4,
            "finalWall": 2,
            "spring": 3,
        }
    )


@pytest.mark.parametrize("missing", MovingWallConfig._required_keys)
def test_moving_wall_config_requires_parameters(moving_config, missing):
    """Given: A moving-wall configuration missing a required parameter.
    When: It is validated.
    Then: A ValueError identifies the missing parameter.
    """
    config = dict(moving_config)
    del config[missing]
    with pytest.raises(ValueError, match=missing):
        MovingWallConfig(config)


def test_moving_wall_rejects_nonlinear_schedule(moving_config):
    """Given: A moving wall with a nonlinear schedule.
    When: Wall positions are calculated.
    Then: The unsupported schedule raises NotImplementedError.
    """
    moving_config["exponent"] = 2
    traj = ColvarsTraj(pd.DataFrame({"DBC": [3]}, index=[0]))
    with pytest.raises(NotImplementedError, match="Non-linear"):
        traj.get_wall_position(moving_config)


def test_moving_wall_force_at_and_outside_wall(moving_config):
    """Given: Coordinates below, at, and above a stationary wall.
    When: Restraint forces are computed.
    Then: Only the coordinate above the wall has a restoring force.
    """
    traj = ColvarsTraj(
        pd.DataFrame({"DBC": [3, 4, 5], "wall_position": [4, 4, 4]}, index=[0, 1, 2])
    )
    traj.get_force(moving_config)
    np.testing.assert_allclose(traj.force, [0, 0, -3])


def test_moving_wall_integrates_nonuniform_positions():
    """Given: Linear gradients sampled at nonuniform wall positions.
    When: Their free energy is integrated.
    Then: Trapezoidal integration yields the analytical signed result.
    """
    gradients = pd.DataFrame(
        {"wall_position": [3.0, 2.0, 0.0], "dUdw": [6.0, 4.0, 0.0]}
    )
    assert get_total_free_energy(gradients) == pytest.approx(-9.0)
