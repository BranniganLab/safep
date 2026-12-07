"""Tests for interpreting harmonic-wall restraint configurations."""

import numpy as np
import pytest

from safep.TI import make_harmonicWall, make_harmonicWall_from_Colvars


def test_harmonic_wall_default_decoupling_tracks_force_constants():
    """Given: Restraints with zero and nonzero target force constants.
    When: Harmonic-wall configurations are constructed without an explicit mode.
    Then: The restraint is decoupling only when its force constant goes to zero.
    """
    assert make_harmonicWall(FC=10, targetFC=0)["decoupling"] is True
    assert make_harmonicWall(FC=0, targetFC=10)["decoupling"] is False


@pytest.fixture
def colvars_config():
    """Given: A single-coordinate Colvars harmonic wall.
    When: Its string-valued configuration is supplied.
    Then: It contains all fields required for a restraint conversion.
    """
    return {
        "key": "harmonicwalls",
        "name": "wall",
        "colvars": "{DBC}",
        "forceConstant": "4",
        "targetForceConstant": "0",
        "lowerWalls": "{1}",
        "upperWalls": "{3}",
        "targetNumSteps": "100",
        "targetNumStages": "2",
        "targetEquilSteps": "10",
        "decoupling": "on",
        "lambdaExponent": "2",
        "lambdaSchedule": "{0 0.3 1}",
    }


def test_colvars_harmonic_wall_converts_values(colvars_config):
    """Given: A Colvars harmonic-wall configuration with an explicit schedule.
    When: The restraint is converted for TI.
    Then: Numeric fields, the coordinate, and the schedule retain their meaning.
    """
    wall = make_harmonicWall_from_Colvars(colvars_config)
    assert wall["colvar"] == "DBC"
    assert wall["forceConstant"] == 4
    assert wall["lowerWalls"] == 1
    assert wall["upperWalls"] == 3
    assert wall["decoupling"] is True
    assert wall["lambdaExponent"] == 2
    np.testing.assert_allclose(wall["lambdaSchedule"], [0, 0.3, 1])


def test_colvars_harmonic_wall_requires_one_coordinate(colvars_config):
    """Given: A harmonic wall acting on multiple coordinates.
    When: The restraint is converted for TI.
    Then: The unsupported configuration raises an error.
    """
    colvars_config["colvars"] = "{DBC distance}"
    with pytest.raises(RuntimeError, match="exactly one colvar"):
        make_harmonicWall_from_Colvars(colvars_config)
