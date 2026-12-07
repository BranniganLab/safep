"""Tests of analysis options and free-energy summaries."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from safep import AFEP_parse, RFEP_analysis, processing


def test_precomputed_gradients_decoupling_and_missing_endpoint():
    """
    Given decoupling gradients with a missing final value,
    When precomputed gradients are converted,
    Then the endpoint is zeroed and lambda and gradient signs are reversed.
    """
    restraint = {"name": "wall", "lambdaExponent": 2, "decoupling": True}
    trajectory = {"wall": {"L": [0.0, 0.4, 1.0], "dAdL": [2.0, 3.0, np.nan]}}
    result = RFEP_analysis.get_precomputed_gradients(restraint, trajectory)
    np.testing.assert_allclose(result.index, [1.0, 0.6, 0.0])
    np.testing.assert_allclose(result.values, [-2.0, -3.0, 0.0])
    assert trajectory["wall"]["dAdL"][-1] == 0


def test_precomputed_gradients_coupling_preserves_values():
    """
    Given coupling gradients with no conversion requested,
    When precomputed gradients are read,
    Then their lambda indices and values are preserved.
    """
    trajectory = {"bias": {"L": [0.0, 1.0], "dAdL": [4.0, 7.0]}}
    result = RFEP_analysis.get_precomputed_gradients({"name": "bias"}, trajectory)
    np.testing.assert_allclose(result.index, [0, 1])
    np.testing.assert_allclose(result.values, [4, 7])


def test_trajectory_filename_selection(tmp_path):
    """
    Given explicit and prefix-based trajectory configurations,
    When the trajectory filename is resolved,
    Then the explicit filename takes precedence and the prefix provides a fallback.
    """
    assert (
        RFEP_analysis.get_colvars_traj_filename(
            {"traj_file": "custom.traj", "output_prefix": "ignored"}, tmp_path
        )
        == tmp_path / "custom.traj"
    )
    assert (
        RFEP_analysis.get_colvars_traj_filename({"output_prefix": "result"}, tmp_path)
        == tmp_path / "result.colvars.traj"
    )


def test_summary_statistics_natural_order_and_error():
    """
    Given two replicas with known BAR values and errors,
    When summary statistics are calculated,
    Then replicas are naturally ordered and the mean and propagated error are correct.
    """

    def run(value, error):
        return SimpleNamespace(
            cumulative=pd.DataFrame(
                {("BAR", "f"): [0, value], ("BAR", "errors"): [0, error]}
            )
        )

    args = SimpleNamespace(RT_kcal_per_mol=2.0)
    text, values, mean, error = AFEP_parse.get_summary_statistics(
        args, {"replica10": run(3, 0.2), "replica2": run(1, 0.15)}
    )
    assert text.index("replica2") < text.index("replica10")
    assert values == [2.0, 6.0]
    assert mean == 4 and error == 0.5
    assert "mean: 4.0 kcal/mol" in text


def test_convergence_exp_uses_sample_percentiles(monkeypatch):
    """
    Given lambda-window data and deterministic exponential estimates,
    When forward and backward convergence are computed,
    Then the requested percentile ranges and returned estimates and errors match.
    """
    idx = pd.MultiIndex.from_product(
        [range(4), [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame({"energy": range(8)}, index=idx)
    calls = []

    def sample(groups, low, high):
        calls.append((low, high))
        return (low, high)

    def estimate(partial):
        low, high = partial
        return [], [], np.array([low + 2]), np.array([high + 4])

    monkeypatch.setattr(processing, "subsample", sample)
    monkeypatch.setattr(processing, "get_exponential", estimate)
    forward, ferr, backward, berr = processing.do_convergence(
        data, num_points=2, estimator="EXP"
    )
    assert calls == [(0, 50), (50, 100), (0, 100), (0, 100)]
    np.testing.assert_allclose(forward, [28, 53])
    np.testing.assert_allclose(ferr, [26, 51])
    np.testing.assert_allclose(backward, [78, 53])
    np.testing.assert_allclose(berr, [26, 51])
    with pytest.raises(AssertionError):
        processing.do_convergence(data, estimator="bad")


def test_convergence_bar_returns_estimate_and_error_for_each_direction(monkeypatch):
    """
    Given lambda-window data and deterministic BAR estimates,
    When forward and backward convergence are computed,
    Then each sampling range yields the expected estimate and error.
    """
    idx = pd.MultiIndex.from_product(
        [range(4), [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame({"energy": range(8)}, index=idx)
    monkeypatch.setattr(processing, "subsample", lambda groups, low, high: (low, high))

    class FakeBAR:
        def fit(self, sample):
            return sample

    monkeypatch.setattr(processing, "BAR", FakeBAR)
    monkeypatch.setattr(
        processing,
        "get_BAR",
        lambda sample: (
            None,
            None,
            pd.Series([0, sample[0] + sample[1]]),
            None,
            None,
            [0, sample[1] - sample[0]],
        ),
    )
    forward, ferr, backward, berr = processing.do_convergence(
        data, num_points=2, estimator="BAR"
    )
    np.testing.assert_allclose(forward, [50, 100])
    np.testing.assert_allclose(ferr, [50, 100])
    np.testing.assert_allclose(backward, [150, 100])
    np.testing.assert_allclose(berr, [50, 100])


def test_missing_initialization_and_empty_log():
    """
    Given an empty log and a log with a Colvars initialization line,
    When global configuration is initialized,
    Then the empty log is rejected and the version and line number are returned.
    """
    from safep.fileIO import initialize_global_conf

    with pytest.raises(ValueError, match="empty"):
        initialize_global_conf([])
    result, line = initialize_global_conf(
        [
            "header\n",
            "colvars: Initializing the collective variables module, version 2024.\n",
            "other\n",
        ]
    )
    assert result == {"version": "2024"}
    assert line == 1


def test_fepout_guess_lambda_and_both_directions(tmp_path, capsys):
    """
    Given FEP records without an initial lambda but with forward and backward targets,
    When the files are parsed using the filename-derived lambda,
    Then the resulting windows, directions and energy differences are correct.
    """
    from safep.fileIO import read_FEPOUT, read_Files

    path = tmp_path / "window75.fepout"
    path.write_text(
        "# LAMBDA2 0.90 LAMBDA_IDWS 0.50\nFepEnergy: 10 1 2 3 5 6 7 300 8\nFepE_back: 20 2 3 4 7 -1 -2 301 -3\n"
    )
    result = read_FEPOUT(str(path))
    assert "lambda is not defined" in capsys.readouterr().out
    assert list(result.columns) == [
        "step",
        "Elec_l",
        "Elec_ldl",
        "vdW_l",
        "vdW_ldl",
        "dE",
        "dE_avg",
        "Temp",
        "dG",
        "FromLambda",
        "ToLambda",
        "window",
        "up",
    ]
    np.testing.assert_allclose(result.step, [10, 20])
    np.testing.assert_allclose(result.FromLambda, [0.75, 0.75])
    np.testing.assert_allclose(result.ToLambda, [0.9, 0.5])
    np.testing.assert_allclose(result.window, [0.825, 0.625])
    assert result.up.tolist() == [True, False]
    np.testing.assert_allclose(result.dE, [6, -1])
    combined = read_Files([str(path)])
    np.testing.assert_allclose(combined.index, [0.825, 0.625])
    np.testing.assert_allclose(combined.dVdW, [2, 3])


def test_fepout_unexpected_record_is_reported(tmp_path, capsys):
    """
    Given an FEP file containing an unrecognized record,
    When the file is parsed,
    Then the parser reports the unexpected record.
    """
    from safep.fileIO import read_FEPOUT

    path = tmp_path / "window50.fepout"
    path.write_text("not_an_energy_record 1 2\n")
    assert read_FEPOUT(str(path)) == 0
    assert "Unexpected line start: not_an_energy_record" in capsys.readouterr().out


def test_pdf_ml_grid_histogram_and_fit():
    """
    Given asymmetric forward and backward discrepancies,
    When a maximum-likelihood PDF is calculated,
    Then the sorted data, fit, histogram and density grids agree with independent calculations.
    """
    from scipy.stats import norm

    forward = np.array([1.0, 4.0, 0.0, 3.0, 2.0])
    backward = np.array([0.5, -1.0, 0.0, 0.5, -2.0])
    ordered, empirical, centers, hist, params, grid, density, expected = (
        processing.get_PDF(
            forward, backward, DiscrepancyFitting="ML", dx=0.25, binNum=3
        )
    )
    differences = forward + backward
    np.testing.assert_allclose(ordered, np.sort(differences))
    np.testing.assert_allclose(empirical, [0, 0.2, 0.4, 0.6, 0.8])
    np.testing.assert_allclose(params, [np.mean(differences), np.std(differences)])
    counts, edges = np.histogram(differences, bins=3, density=True)
    np.testing.assert_allclose(hist, counts)
    np.testing.assert_allclose(centers, (edges[:-1] + edges[1:]) / 2)
    np.testing.assert_allclose(
        grid, np.arange(min(differences), max(differences), 0.25)
    )
    np.testing.assert_allclose(density, norm.pdf(grid, *params))
    np.testing.assert_allclose(expected, norm.pdf(centers, *params))


def test_per_lambda_convergence_uses_half_windows_and_error_quadrature(monkeypatch):
    """
    Given BAR estimates and uncertainties for the first and second halves,
    When per-lambda convergence is calculated,
    Then window differences and quadrature-combined errors are returned.
    """
    idx = pd.MultiIndex.from_product(
        [range(2), [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame({"energy": range(4)}, index=idx)
    calls = []

    def subsample(groups, low, high):
        calls.append((low, high))
        return low

    def estimate(partial, method):
        assert method == "BAR"
        if partial == 0:
            return (
                pd.DataFrame(
                    {("BAR", "df"): [1.0, 4.0], ("BAR", "ddf"): [0.3, 0.5]},
                    index=[0.25, 0.75],
                ),
                None,
            )
        return (
            pd.DataFrame(
                {("BAR", "df"): [3.0, 3.0], ("BAR", "ddf"): [0.4, 1.2]},
                index=[0.25, 0.75],
            ),
            None,
        )

    monkeypatch.setattr(processing, "subsample", subsample)
    monkeypatch.setattr(processing, "do_estimation", estimate)
    result = processing.do_per_lambda_convergence(data)
    assert calls == [(0, 50), (50, 100)]
    np.testing.assert_allclose(result.BAR.df, [2, -1])
    np.testing.assert_allclose(result.BAR.ddf, [0.5, 1.3])
    np.testing.assert_allclose(result.index, [0.25, 0.75])


def test_bootstrap_exp_aggregates_windows_and_respects_sample_size(monkeypatch):
    """
    Given three lambda windows and deterministic bootstrap draws,
    When exponential bootstrap estimates are calculated at two sample sizes,
    Then the sampled sizes and forward, backward and mean totals are correct.
    """
    idx = pd.MultiIndex.from_product(
        [range(4), [0.0, 0.5, 1.0]], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame({"energy": range(12)}, index=idx)
    sizes = []

    def fake_choice(n, size):
        sizes.append((n, size))
        return np.arange(size) % n

    def estimate(sample):
        assert len(sample) in (3, 6)
        return [0, 0.5, 1], [0.25, 0.75], np.array([1.0, 3.0]), np.array([-2.0, -4.0])

    monkeypatch.setattr(processing.np.random, "choice", fake_choice)
    monkeypatch.setattr(processing, "get_exponential", estimate)
    mean, forward, backward = processing.bootstrap_estimate(
        data, estimator="EXP", iterations=2, schedule=[10, 50]
    )
    assert sizes == [(4, 1)] * 6 + [(4, 2)] * 6
    assert mean.variable.tolist() == [10, 10, 50, 50]
    np.testing.assert_allclose(forward.value, [4] * 4)
    np.testing.assert_allclose(backward.value, [6] * 4)
    np.testing.assert_allclose(mean.value, [5] * 4)


def test_estimation_both_returns_per_window_and_cumulative(monkeypatch):
    """
    Given known BAR and exponential estimator results for three states,
    When both estimates are combined,
    Then per-window and cumulative results contain the expected values and errors.
    """
    from safep import estimators

    idx = pd.MultiIndex.from_tuples(
        [(0, 0.0), (0, 0.5), (0, 1.0)], names=["time", "fep-lambda"]
    )
    data = pd.DataFrame(
        [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], index=idx, columns=[0.0, 0.5, 1.0]
    )

    class FakeBAR:
        def fit(self, samples):
            assert len(samples) == 3
            return self

    monkeypatch.setattr(estimators, "BAR", FakeBAR)
    monkeypatch.setattr(
        estimators,
        "get_BAR",
        lambda bar: (
            np.array([0.0, 0.5, 1.0]),
            np.array([0.25, 0.75]),
            pd.Series([0.0, 2.0, 5.0]),
            np.array([2.0, 3.0]),
            np.array([0.3, 0.4]),
            np.array([0.0, 0.3, 0.5]),
        ),
    )
    monkeypatch.setattr(
        estimators,
        "get_exponential",
        lambda samples: ([0.0, 0.5, 1.0], [0.25, 0.75], [1.0, 4.0], [-2.0, -3.0]),
    )
    per, cum = estimators.do_estimation(data, method="both")
    np.testing.assert_allclose(per.index, [0.25, 0.75])
    np.testing.assert_allclose(per.BAR.df, [2, 3])
    np.testing.assert_allclose(per.BAR.ddf, [0.3, 0.4])
    np.testing.assert_allclose(per.EXP.difference, [-1, 1])
    np.testing.assert_allclose(cum.index, [0, 0.5, 1])
    np.testing.assert_allclose(cum.BAR.f, [0, 2, 5])
    np.testing.assert_allclose(cum.BAR.errors, [0, 0.3, 0.5])
    np.testing.assert_allclose(cum.EXP.ff, [0, 1, 5])
    np.testing.assert_allclose(cum.EXP.fb, [0, 2, 5])


def test_process_replicas_uses_cache_or_raw_and_skips_missing(tmp_path, monkeypatch):
    """
    Given replicas with cached data, raw data and no files,
    When the replicas are processed,
    Then cache and raw paths are selected, missing input is skipped and colors are assigned.
    """
    from safep import fepruns

    for name in ("replica1", "replica2", "replica3"):
        (tmp_path / name).mkdir()
    (tmp_path / "replica1" / "decorrelated.csv").write_text("cached")
    (tmp_path / "replica2" / "raw.fepout").write_text("raw")
    args = SimpleNamespace(
        dataroot=tmp_path,
        replicas=["replica1", "replica2", "replica3"],
        filename_pattern="*.fepout",
    )
    calls = []
    monkeypatch.setattr(
        fepruns.safep,
        "read_UNK",
        lambda path: calls.append(("cache", path)) or "cached-data",
    )
    monkeypatch.setattr(
        fepruns,
        "read_and_decorrelate",
        lambda args, replica, path, files: calls.append(("raw", replica, path, files))
        or "raw-data",
    )
    monkeypatch.setattr(fepruns, "FepRun", lambda *args: args)
    result = fepruns.process_replicas(args, iter(["red", "blue"]))
    assert list(result) == ["replica1", "replica2"]
    assert result["replica1"][0] == "cached-data" and result["replica1"][-1] == "red"
    assert result["replica2"][0] == "raw-data" and result["replica2"][-1] == "blue"
    assert calls[0] == ("cache", tmp_path / "replica1" / "decorrelated.csv")
    assert calls[1] == (
        "raw",
        "replica2",
        tmp_path / "replica2" / "decorrelated.csv",
        [tmp_path / "replica2" / "raw.fepout"],
    )


@pytest.mark.parametrize(
    "force,decoupling,selected",
    [
        ("-1", "off", False),
        ("0", "off", True),
        ("2", "off", True),
        ("-1", "on", True),
        ("-1", "yes", True),
        ("-1", "true", True),
    ],
)
def test_find_changing_bias(force, decoupling, selected, monkeypatch):
    """
    Given a bias with specified target force and decoupling setting,
    When the changing bias is selected,
    Then the bias is converted only when its settings indicate a change.
    """
    bias = {"targetForceConstant": force, "decoupling": decoupling}
    converted = {"name": "selected"}
    calls = []
    monkeypatch.setattr(
        RFEP_analysis.safep,
        "make_harmonicWall_from_Colvars",
        lambda item: calls.append(item) or converted,
    )
    result = RFEP_analysis.get_changing_bias([bias])
    assert result == (converted if selected else None)
    assert calls == ([bias] if selected else [])


def test_find_changing_bias_skips_unchanging_and_stops_after_first(monkeypatch):
    """
    Given multiple biases including an unchanged bias and two changing biases,
    When the changing bias is selected,
    Then the first changing bias is returned and later biases are ignored.
    """
    biases = [
        {"targetForceConstant": "-1", "decoupling": "off"},
        {"targetForceConstant": "0", "decoupling": "off"},
        {"targetForceConstant": "1", "decoupling": "off"},
    ]
    calls = []
    monkeypatch.setattr(
        RFEP_analysis.safep,
        "make_harmonicWall_from_Colvars",
        lambda b: calls.append(b) or b,
    )
    assert RFEP_analysis.get_changing_bias(biases) is biases[1]
    assert calls == [biases[1]]
    assert RFEP_analysis.get_changing_bias([]) is None


def test_report_fepout_total_size_and_count(tmp_path, capsys):
    """
    Given two small FEP files or an empty file list,
    When file totals are reported,
    Then the printed counts and total sizes match the input.
    """
    from safep.fepruns import report_number_and_size_of_fepout_files

    one, two = tmp_path / "first", tmp_path / "second"
    one.write_bytes(b"a" * 10)
    two.write_bytes(b"b" * 20)
    report_number_and_size_of_fepout_files([one, two])
    out = capsys.readouterr().out
    assert "Will process 2 fepout files." in out
    assert "Total size:0.0GB" in out
    report_number_and_size_of_fepout_files([])
    assert "Will process 0 fepout files." in capsys.readouterr().out


def test_report_file_sizes_in_gigabytes(monkeypatch, capsys):
    """
    Given two files with known sizes,
    When their total size is reported,
    Then the count and rounded total in gigabytes are correct.
    """
    from safep import fepruns

    sizes = {"a": 1_000_000_000, "b": 280_000_000}
    monkeypatch.setattr(fepruns.os.path, "getsize", sizes.__getitem__)
    fepruns.report_number_and_size_of_fepout_files(["a", "b"])
    output = capsys.readouterr().out
    assert "2 fepout files" in output
    assert "Total size:1.28GB" in output
