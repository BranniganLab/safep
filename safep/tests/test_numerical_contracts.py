"""Independent numerical and boundary checks for analysis utilities."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from safep import TI
from safep import estimators, fileIO, helpers, processing
from safep.moving_wall_TI import ColvarsTraj, MovingWallConfig, get_total_free_energy


def test_normal_helpers_and_moving_average():
    """
    Given known normal distributions and a short sequence,
    When the helper functions are evaluated,
    Then the CDF, PDF, moving average and perfect-fit score match their expected values.
    """
    assert helpers.cum_Fn(2, 2, 3) == pytest.approx(0.5)
    assert helpers.pdf_Fn(2, 2, 3) == pytest.approx(norm.pdf(2, 2, 3))
    np.testing.assert_allclose(
        helpers.moving_average([1, 2, 3, 4], 3), [1, 2, 3, 7 / 3]
    )
    assert (
        helpers.get_Rsq(np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0, 1, 2]))
        == 1
    )


@pytest.mark.parametrize(
    "decoupling,energy,derivative", [(True, 1.25, -5), (False, 6.0, 4.0)]
)
def test_harmonic_wall_energy_and_gradient(decoupling, energy, derivative):
    """
    Given a harmonic wall and coordinates inside and outside it,
    When energy and lambda derivatives are calculated for coupling and decoupling,
    Then the values match analytical results and finite differences.
    """
    wall = TI.make_harmonicWall(
        FC=10,
        targetFC=18,
        targetFE=2,
        upperWalls=1,
        lowerWalls=-1,
        decoupling=decoupling,
    )
    for coordinate in (2, -2):
        assert TI.harmonicWall_U(wall, coordinate, 0.5) == pytest.approx(energy)
        assert TI.harmonicWall_dUdL(wall, coordinate, 0.5) == pytest.approx(derivative)
        h = 1e-6
        finite_difference = (
            TI.harmonicWall_U(wall, coordinate, 0.5 + h)
            - TI.harmonicWall_U(wall, coordinate, 0.5 - h)
        ) / (2 * h)
        assert finite_difference == pytest.approx(derivative)
    assert TI.harmonicWall_U(wall, 0, 0.5) == 0
    assert TI.harmonicWall_dUdL(wall, 0, 0.5) == 0


def test_moving_wall_boundary_stages_and_force(capsys):
    """
    Given a linear moving wall and samples at stage boundaries,
    When stages, positions and forces are calculated,
    Then their values and validation warnings match the configuration.
    """
    config = MovingWallConfig(
        dict(
            stepsperstage=10,
            stages=2,
            initialequil=5,
            initialWall=3,
            finalWall=1,
            spring=2,
        )
    )
    traj = ColvarsTraj(
        pd.DataFrame({"DBC": [4, 3, 3, 3, 3]}, index=[5, 14, 15, 25, 35])
    )
    traj.get_force(config)
    assert list(traj.stage) == [0, 0, 1, 2, 3]
    np.testing.assert_allclose(traj.wall_position, [3, 3, 2, 1, 0])
    np.testing.assert_allclose(traj.force, [-2, 0, -2, -4, -6])
    assert "WARNING" in capsys.readouterr().out
    config["exponent"] = 2
    with pytest.raises(NotImplementedError):
        traj.get_wall_position(config)
    with pytest.raises(ValueError, match="stepsperstage"):
        MovingWallConfig({})


def test_integral_nonuniform_and_reversed():
    """
    Given gradients on a nonuniform wall-position grid,
    When the gradients are integrated in both directions,
    Then the trapezoidal results have equal magnitude and opposite signs.
    """
    frame = pd.DataFrame({"wall_position": [3.0, 2.0, 0.0], "dUdw": [1.0, 3.0, 5.0]})
    assert get_total_free_energy(frame) == pytest.approx(-10)
    assert get_total_free_energy(frame.iloc[::-1]) == pytest.approx(10)


def test_bar_extraction_uses_adjacent_differences_and_quadrature():
    """
    Given a fitted BAR-like result with three states,
    When the BAR values are extracted,
    Then state differences and accumulated errors match adjacent values and quadrature.
    """
    bar = SimpleNamespace(
        states_=["0", "0.4", "1"],
        delta_f_=pd.DataFrame([[0, 2, 5], [-2, 0, 3], [-5, -3, 0]]),
        d_delta_f_=pd.DataFrame([[0, 0.3, 0], [0.3, 0, 0.4], [0, 0.4, 0]]),
    )
    l, mid, cumulative, delta, error, total = estimators.get_BAR(bar)
    np.testing.assert_allclose(l, [0, 0.4, 1])
    np.testing.assert_allclose(mid, [0.2, 0.7])
    np.testing.assert_allclose(cumulative, [0, 2, 5])
    np.testing.assert_allclose(delta, [2, 3])
    np.testing.assert_allclose(error, [0.3, 0.4])
    np.testing.assert_allclose(total, [0, 0.3, 0.5])


def test_csv_roundtrip_and_overwrite_guard(tmp_path):
    """
    Given an energy dataframe and a new CSV path,
    When it is saved, reloaded and saved again with safety on and off,
    Then the data round-trip and the overwrite guard preserves the original until disabled.
    """
    idx = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 1.0)], names=["time", "fep-lambda"]
    )
    frame = pd.DataFrame([[0.0, 1.0], [-1.0, 0.0]], index=idx, columns=[0.0, 1.0])
    path = tmp_path / "unk.csv"
    fileIO.save_UNK(frame, path)
    pd.testing.assert_frame_equal(fileIO.read_UNK(path), frame)
    fileIO.save_UNK(frame * 2, path)
    pd.testing.assert_frame_equal(fileIO.read_UNK(path), frame)
    fileIO.save_UNK(frame * 2, path, safety=False)
    pd.testing.assert_frame_equal(fileIO.read_UNK(path), frame * 2)
    assert fileIO.guess_lambda("replica2/window_75.fepout") == 0.75


def test_statistics_and_linear_slopes():
    """
    Given grouped samples and a linear sequence,
    When limits and moving slopes are calculated,
    Then the results match the means, deviations and linear slope.
    """
    samples = pd.DataFrame({"variable": [10, 10, 20, 20], "value": [1, 3, 4, 8]})
    upper, lower, mean = processing.get_limits(samples)
    np.testing.assert_allclose(upper, [3, 8])
    np.testing.assert_allclose(lower, [1, 4])
    np.testing.assert_allclose(mean, [2, 6])
    np.testing.assert_allclose(
        processing.get_moving_ave_slope(np.arange(5), np.arange(5) * 3 + 2, 3),
        [3, 3, 3],
    )
    with pytest.raises(ValueError, match="unknown estimator"):
        processing.bootstrap_estimate(
            pd.DataFrame(
                index=pd.MultiIndex.from_tuples([(0, 0)], names=["time", "fep-lambda"])
            ),
            estimator="bad",
        )


def test_colvars_wall_configuration_and_schedule():
    """
    Given Colvars wall configurations with explicit and default schedules,
    When the configurations are converted into harmonic walls,
    Then the settings, schedules and invalid-input handling are correct.
    """
    conf = dict(
        key="harmonicwalls",
        colvars="{DBC}",
        name="wall",
        forceConstant="10",
        targetForceConstant="0",
        lowerWalls="{-2}",
        upperWalls="{2}",
        targetNumSteps="100",
        targetNumStages="2",
        targetEquilSteps="10",
        decoupling="yes",
        targetForceExponent="2",
        lambdaSchedule="{0, 0.2, 1}",
    )
    wall = TI.make_harmonicWall_from_Colvars(conf)
    assert wall["colvar"] == "DBC"
    assert wall["lambdaExponent"] == 2
    assert wall["decoupling"] is True
    assert wall["lambdaSchedule"] == [0, 0.2, 1]
    conf["lambdaSchedule"] = "{}"
    conf["lambdaExponent"] = "3"
    conf["decoupling"] = "off"
    wall = TI.make_harmonicWall_from_Colvars(conf)
    np.testing.assert_allclose(wall["lambdaSchedule"], [0, 0.5, 1])
    assert wall["lambdaExponent"] == 3
    assert wall["decoupling"] is False
    conf["colvars"] = "{one two}"
    with pytest.raises(RuntimeError, match="exactly one"):
        TI.make_harmonicWall_from_Colvars(conf)
    conf["key"] = "harmonic"
    assert TI.make_harmonicWall_from_Colvars(conf) is None


def test_process_ti_integration_and_endpoint():
    """
    Given two TI windows for a decoupling wall,
    When the gradients and cumulative free energies are computed,
    Then the missing endpoint and trapezoidal integrals have the expected values.
    """
    wall = TI.make_harmonicWall(FC=2, targetFE=1, upperWalls=1)
    data = pd.DataFrame({"L": [0, 0, 0.5, 0.5], "DBC": [2, 3, 2, 3]})
    per, cumulative = TI.process_TI(data, wall, [0, 0.5])
    np.testing.assert_allclose(per.index, [0, 0.5, 1])
    np.testing.assert_allclose(per.dGdL, [-2.5, -2.5, 0])
    np.testing.assert_allclose(per.error, [1.5, 1.5, 0])
    np.testing.assert_allclose(cumulative.dG, [0, -1.25, -1.875])


def test_exponential_estimation_and_bootstrap():
    """
    Given constant energy differences for two lambda states,
    When exponential estimates, bootstrap samples and a percentile subset are computed,
    Then the estimates and selected sample times match the constructed data.
    """
    idx = pd.MultiIndex.from_product(
        [[0, 1, 2, 3], [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    energies = pd.DataFrame(
        [[0, 2] if state == 0 else [-2, 0] for _, state in idx],
        index=idx,
        columns=[0.0, 1.0],
    )
    per, cumulative = estimators.do_estimation(energies, method="EXP")
    np.testing.assert_allclose(per[("EXP", "dG_f")], [2])
    np.testing.assert_allclose(per[("EXP", "dG_b")], [-2])
    np.testing.assert_allclose(cumulative[("EXP", "ff")], [0, 2])
    np.testing.assert_allclose(cumulative[("EXP", "fb")], [0, 2])
    all_values, forward, backward = processing.bootstrap_estimate(
        energies, estimator="EXP", iterations=2, schedule=[25, 100]
    )
    for result in (all_values, forward, backward):
        assert list(result.variable) == [25, 25, 100, 100]
        np.testing.assert_allclose(result.value, 2)
    subset = processing.subsample(energies.groupby("fep-lambda"), 0, 50)
    assert len(subset) == 4
    assert set(subset.index.get_level_values("time")) == {0, 1}


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="parsed lambda is a string passed to numpy.isnan",
)
def test_fepout_parser_with_real_sample():
    """
    Given the bundled NAMD FEP output files,
    When the files are parsed and combined,
    Then their window, direction and energy differences are consistent.
    """
    from pathlib import Path

    files = sorted(
        (Path(__file__).parent.parent.parent / "Sample_Notebooks" / "Sample_Data").glob(
            "idws*.fepout"
        )
    )
    data = fileIO.read_Files([str(p) for p in files])
    assert len(data) > 100
    np.testing.assert_allclose(data.window, (data.FromLambda + data.ToLambda) / 2)
    np.testing.assert_allclose(data.dVdW, data.vdW_ldl - data.vdW_l)
    assert (data.up == (data.ToLambda > data.FromLambda)).all()


def test_reduced_energy_conversion_and_filter():
    """
    Given dense forward and backward energy records,
    When they are converted to reduced energies,
    Then the temperature scaling, state alignment and zero diagonal are correct.
    """
    from scipy.constants import R, calorie

    data = pd.DataFrame(
        {
            "step": [0, 1, 0, 1],
            "FromLambda": [0.0, 0.0, 1.0, 1.0],
            "ToLambda": [1.0, 1.0, 0.0, 0.0],
            "dE": [1.0, 2.0, -1.0, -2.0],
        }
    )
    result = processing.u_nk_from_DF(data, 300, 0)
    beta = 1000 * calorie / (R * 300)
    assert result.loc[(0, 0.0), 1.0] == pytest.approx(beta)
    assert result.loc[(1, 0.0), 1.0] == pytest.approx(2 * beta)
    assert result.loc[(1, 1.0), 0.0] == pytest.approx(-beta)
    assert result.loc[(1, 1.0), 1.0] == 0


def test_free_energy_from_dense_input():
    """
    Given constant forward and backward energy changes,
    When exponential free energies are calculated at a known temperature,
    Then the results match the analytical reduced energies.
    """
    from scipy.constants import R, calorie

    data = pd.DataFrame(
        {"up": [True, True, False, False], "dE": [1.0, 1.0, -2.0, -2.0]},
        index=[0.5, 0.5, 0.5, 0.5],
    )
    forward, backward = estimators.get_dG_from_data(data, 300)
    beta = 1000 * calorie / (R * 300)
    assert forward.loc[0.5] == pytest.approx(beta)
    assert backward.loc[0.5] == pytest.approx(-2 * beta)


def test_pdf_maximum_likelihood_and_empirical_interval():
    """
    Given a symmetric set of discrepancies and grouped samples,
    When the PDF and empirical interval are calculated,
    Then the fitted parameters, array sizes and interval values match expectations.
    """
    x, y, centers, hist, fitted, grid, pdf, expected = processing.get_PDF(
        np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        np.zeros(5),
        DiscrepancyFitting="ML",
        dx=0.5,
        binNum=4,
    )
    np.testing.assert_allclose(x, [-2, -1, 0, 1, 2])
    np.testing.assert_allclose(y, [0, 0.2, 0.4, 0.6, 0.8])
    assert fitted[0] == pytest.approx(0)
    assert fitted[1] == pytest.approx(np.sqrt(2))
    assert len(centers) == len(hist) == len(expected) == 4
    assert len(grid) == len(pdf) == 8
    samples = pd.DataFrame({"variable": [1] * 10, "value": range(10)})
    upper, lower, mean = processing.get_empirical_CI(samples, 0.8)
    assert upper == [8] and lower == [2] and mean == [4.5]


def test_read_and_process_option_dispatch(monkeypatch):
    """
    Given FEP input files and selected processing options,
    When the input is read with and without equilibrium detection and decorrelation,
    Then files are naturally sorted and the requested processing path is called.
    """
    calls = []
    original = pd.DataFrame({"value": [1]})
    monkeypatch.setattr(
        processing.namd,
        "extract_u_nk",
        lambda files, temperature: calls.append((files, temperature)) or original,
    )
    monkeypatch.setattr(
        processing, "decorrelate_u_nk", lambda data: calls.append("decorrelate") or data
    )
    monkeypatch.setattr(
        processing,
        "detect_equilibrium_u_nk",
        lambda data: calls.append("equilibrium") or data,
    )
    assert (
        processing.read_and_process(["file10", "file2"], 300, False, False) is original
    )
    assert calls.pop() == (["file2", "file10"], 300)
    processing.read_and_process([], 300, True, False)
    assert calls.pop() == "decorrelate"
    processing.read_and_process([], 300, True, True)
    assert calls.pop() == "equilibrium"


def test_decorrelation_and_sample_counts(monkeypatch):
    """
    Given unsorted lambda windows including an empty sample,
    When sample counts and decorrelation are computed,
    Then counts exclude empty samples and each sorted window uses the requested method.
    """
    idx = pd.MultiIndex.from_tuples(
        [(1, 1.0), (0, 0.0), (1, 0.0), (0, 1.0)], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame(
        {1.0: [3.0, np.nan, 2.0, 4.0], 0.0: [2.0, np.nan, 1.0, 3.0]}, index=idx
    )
    counts = processing.get_n_samples(data)
    assert counts.to_dict() == {0.0: 1, 1.0: 2}
    seen = []

    def select_first(group, method):
        seen.append(
            (group.index.get_level_values("fep-lambda")[0], method, list(group.columns))
        )
        return group.iloc[:1]

    monkeypatch.setattr(processing.subsampling, "decorrelate_u_nk", select_first)
    out = processing.decorrelate_u_nk(data, method="dE")
    assert seen == [(0.0, "dE", [0.0, 1.0]), (1.0, "dE", [0.0, 1.0])]
    assert len(out) == 2
