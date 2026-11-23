"""Focused tests of restraint free-energy input transformations."""

import numpy as np
import pandas as pd

from safep.RFEP_analysis import get_colvars_traj_filename, get_precomputed_gradients


def test_precomputed_gradients_preserve_coupling_values():
    """Given: Precomputed gradients for a coupling restraint.
    When: Gradients are extracted.
    Then: Their lambda indexes and signed values are preserved.
    """
    restraint = {"name": "wall", "lambdaExponent": 1, "decoupling": False}
    trajectory = {"wall": {"L": [0.0, 0.5, 1.0], "dAdL": [1.0, 2.0, 3.0]}}
    result = get_precomputed_gradients(restraint, trajectory)
    pd.testing.assert_series_equal(
        result, pd.Series([1.0, 2.0, 3.0], index=[0.0, 0.5, 1.0])
    )


def test_precomputed_gradients_convert_decoupling_to_coupling():
    """Given: Gradients and lambdas for a decoupling restraint.
    When: Gradients are extracted.
    Then: Both lambda direction and gradient sign are converted to coupling.
    """
    restraint = {"name": "wall", "lambdaExponent": 1, "decoupling": True}
    trajectory = {"wall": {"L": [0.0, 0.5, 1.0], "dAdL": [-3.0, -2.0, -1.0]}}
    result = get_precomputed_gradients(restraint, trajectory)
    pd.testing.assert_series_equal(
        result, pd.Series([3.0, 2.0, 1.0], index=[1.0, 0.5, 0.0])
    )


def test_precomputed_gradients_replace_missing_quadratic_endpoint():
    """Given: A quadratic restraint with an undefined final gradient.
    When: Precomputed gradients are extracted.
    Then: The final gradient is zero.
    """
    restraint = {"name": "wall", "lambdaExponent": 2, "decoupling": True}
    trajectory = {"wall": {"L": [0.0, 1.0], "dAdL": [-2.0, np.nan]}}
    result = get_precomputed_gradients(restraint, trajectory)
    pd.testing.assert_series_equal(result, pd.Series([2.0, 0.0], index=[1.0, 0.0]))


def test_colvars_trajectory_path_uses_explicit_filename(tmp_path):
    """Given: A configuration specifying a trajectory filename and output prefix.
    When: The trajectory path is selected.
    Then: The explicit filename is resolved against the log directory.
    """
    config = {"traj_file": "chosen.traj", "output_prefix": "other"}
    assert get_colvars_traj_filename(config, tmp_path) == tmp_path / "chosen.traj"


def test_colvars_trajectory_path_defaults_to_prefix(tmp_path):
    """Given: A configuration with an output prefix and no trajectory filename.
    When: The trajectory path is selected.
    Then: The default Colvars trajectory name is resolved against the log directory.
    """
    assert (
        get_colvars_traj_filename({"output_prefix": "run"}, tmp_path)
        == tmp_path / "run.colvars.traj"
    )
