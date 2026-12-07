"""Focused tests of sampling and preprocessing orchestration."""

import numpy as np
import pandas as pd
import pytest

from safep import processing


@pytest.fixture
def energies():
    """Given: Two lambda windows with four times each.
    When: The energies are assembled in a multi-indexed frame.
    Then: Each row identifies its time and sampling window.
    """
    index = pd.MultiIndex.from_product(
        [[0, 1, 2, 3], [0.0, 1.0]], names=["time", "fep-lambda"]
    )
    return pd.DataFrame({0.0: np.arange(8), 1.0: np.arange(8) + 1}, index=index)


@pytest.mark.parametrize(
    ("decorrelate", "detect_eq", "expected"),
    [
        (False, False, "raw"),
        (True, False, "decorrelated"),
        (False, True, "equilibrium"),
        (True, True, "equilibrium"),
    ],
)
def test_read_and_process_selects_preprocessing(
    monkeypatch, energies, decorrelate, detect_eq, expected
):
    """Given: Unsorted file names and preprocessing options.
    When: A replica is read and processed.
    Then: Files are naturally sorted and the selected preprocessing runs once.
    """
    calls = []
    monkeypatch.setattr(
        processing.namd,
        "extract_u_nk",
        lambda files, temperature: calls.append((files, temperature)) or energies,
    )
    monkeypatch.setattr(
        processing,
        "detect_equilibrium_u_nk",
        lambda frame: calls.append("equilibrium") or frame.assign(result="equilibrium"),
    )
    monkeypatch.setattr(
        processing,
        "decorrelate_u_nk",
        lambda frame: calls.append("decorrelated")
        or frame.assign(result="decorrelated"),
    )
    result = processing.read_and_process(["run10", "run2"], 300, decorrelate, detect_eq)
    assert calls[0] == (["run2", "run10"], 300)
    assert calls[1:] == ([] if expected == "raw" else [expected])
    if expected == "raw":
        pd.testing.assert_frame_equal(result, energies)
    else:
        assert result.result.eq(expected).all()


def test_decorrelate_processes_sorted_windows(monkeypatch, energies):
    """Given: Interleaved samples from multiple lambda windows.
    When: Samples are decorrelated.
    Then: Each sorted window is passed to the requested method and retained.
    """
    calls = []

    def fake_decorrelate(group, method):
        calls.append(
            (group.index.get_level_values("fep-lambda").unique().tolist(), method)
        )
        return group.iloc[::2]

    monkeypatch.setattr(processing.subsampling, "decorrelate_u_nk", fake_decorrelate)
    result = processing.decorrelate_u_nk(energies, method="dE")
    assert calls == [([0.0], "dE"), ([1.0], "dE")]
    assert result.index.tolist() == [(0, 0.0), (2, 0.0), (0, 1.0), (2, 1.0)]


def test_subsample_selects_each_window_by_time(energies):
    """Given: Two windows with samples at four times.
    When: Each window is subsampled from the 50th through 100th percentile.
    Then: Both percentile endpoints and intervening samples are retained.
    """
    result = processing.subsample(energies.groupby("fep-lambda"), 50, 100)
    assert result.index.tolist() == [
        (1, 0.0),
        (2, 0.0),
        (3, 0.0),
        (1, 1.0),
        (2, 1.0),
        (3, 1.0),
    ]

@pytest.mark.xfail(reason="This tests a potential bug")
def test_equilibrium_detection_aligns_energy_series_with_sorted_samples(
    monkeypatch, energies
):
    """Given: Window samples in reverse time order and a duplicate sample.
    When: Equilibrium detection receives each window.
    Then: Its energy series has the same ordered index as the samples.
    """
    shuffled = pd.concat([energies.iloc[::-1], energies.iloc[[0]]])
    calls = []

    def check_alignment(group, series):
        calls.append((group.index.tolist(), series.index.tolist()))
        return group

    monkeypatch.setattr(
        processing.subsampling, "equilibrium_detection", check_alignment
    )
    processing.detect_equilibrium_u_nk(shuffled)
    assert len(calls) == 2
    for group_index, series_index in calls:
        assert group_index == series_index


@pytest.mark.parametrize("offsets", [[0.0, 2.0], [0.0, 1.0, 3.0]])
@pytest.mark.xfail(reason="This tests a potential bug")
def test_exp_convergence_recovers_total_free_energy(offsets):
    """Given: Well-converged states separated by known constant energy offsets.
    When: EXP convergence is calculated from either end of the trajectory.
    Then: Both estimates equal the total free energy and have zero discrepancy.
    """
    states = np.linspace(0, 1, len(offsets))
    index = pd.MultiIndex.from_product([range(4), states], names=["time", "fep-lambda"])
    state_offsets = dict(zip(states, offsets))
    frame = pd.DataFrame(
        [[offset - state_offsets[state] for offset in offsets] for _, state in index],
        index=index,
        columns=states,
    )
    forward, forward_error, backward, backward_error = processing.do_convergence(
        frame, num_points=2, estimator="EXP"
    )
    np.testing.assert_allclose(forward, offsets[-1] - offsets[0])
    np.testing.assert_allclose(backward, offsets[-1] - offsets[0])
    np.testing.assert_allclose(forward_error, 0, atol=1e-12)
    np.testing.assert_allclose(backward_error, 0, atol=1e-12)


def test_per_lambda_convergence_compares_trajectory_halves(monkeypatch, energies):
    """Given: Known per-window estimates for the first and last trajectory halves.
    When: Per-lambda convergence is calculated.
    Then: It uses inclusive bounds and reports differences and combined uncertainties.
    """
    estimates = iter(
        [
            pd.DataFrame(
                {("BAR", "df"): [1.0, 2.0], ("BAR", "ddf"): [3.0, 5.0]},
                index=[0.25, 0.75],
            ),
            pd.DataFrame(
                {("BAR", "df"): [4.0, 1.0], ("BAR", "ddf"): [4.0, 12.0]},
                index=[0.25, 0.75],
            ),
        ]
    )
    calls = []

    def estimate(frame, method):
        calls.append((frame.index.get_level_values("time").unique().tolist(), method))
        return next(estimates), None

    monkeypatch.setattr(processing, "do_estimation", estimate)
    result = processing.do_per_lambda_convergence(energies)
    assert calls == [([0, 1], "BAR"), ([1, 2, 3], "BAR")]
    np.testing.assert_allclose(result[("BAR", "df")], [3, -1])
    np.testing.assert_allclose(result[("BAR", "ddf")], [5, 13])

@pytest.mark.xfail(reason="This tests a potential bug")
def test_batch_process_builds_results_for_one_replica(tmp_path, monkeypatch, energies):
    """Given: A replica with energy samples and known estimator results.
    When: The replica is batch processed.
    Then: Its energy table and free-energy summaries are returned.
    """
    replica = tmp_path / "replica"
    replica.mkdir()
    (replica / "data.fepout").write_text("input")
    monkeypatch.setattr(processing, "read_and_process", lambda *args: energies)

    class KnownBAR:
        def fit(self, frame):
            return self

    monkeypatch.setattr(processing, "BAR", KnownBAR)
    monkeypatch.setattr(
        processing,
        "get_BAR",
        lambda bar: ([0, 1], [0.5], pd.Series([0, 2]), [2], [0.1], [0, 0.1]),
    )
    monkeypatch.setattr(
        processing, "get_exponential", lambda frame: ([0, 1], [0.5], [2], [-2])
    )
    u_nks, cumulative, per_window, _ = processing.batch_process(
        [str(replica) + "/"], 1.0, False, "*.fepout", 300, False
    )
    pd.testing.assert_frame_equal(u_nks["replica"], energies)
    np.testing.assert_allclose(cumulative[("replica", "f")], [0, 2])
    np.testing.assert_allclose(per_window[("replica", "df")], [2])


def test_bar_convergence_tracks_forward_and_backward_time(monkeypatch, energies):
    """Given: Window samples with known time-dependent stand-in BAR estimates.
    When: Convergence is computed from each end of the trajectory.
    Then: Each result reflects its selected samples and the full-data estimates agree.
    """

    class TimeBAR:
        def fit(self, frame):
            self.mean_time = np.mean(frame.index.get_level_values("time").to_numpy())
            return self

    monkeypatch.setattr(processing, "BAR", TimeBAR)
    monkeypatch.setattr(
        processing,
        "get_BAR",
        lambda estimate: (
            None,
            None,
            pd.Series([0.0, estimate.mean_time]),
            None,
            None,
            [0.0, 0.2],
        ),
    )
    forward, forward_error, backward, backward_error = processing.do_convergence(
        energies, num_points=2, estimator="BAR"
    )
    np.testing.assert_allclose(forward, [0.5, 1.5])
    np.testing.assert_allclose(backward, [2.0, 1.5])
    np.testing.assert_allclose(forward_error, [0.2, 0.2])
    np.testing.assert_allclose(backward_error, [0.2, 0.2])


def test_equilibrium_detection_selects_neighboring_state_energies(monkeypatch):
    """Given: Endpoint windows with energy values for both neighboring states.
    When: Equilibrium detection is applied to each window.
    Then: Each window uses the other state's energies as its time series.
    """
    index = pd.MultiIndex.from_tuples(
        [(0, 0.0), (1, 0.0), (0, 1.0), (1, 1.0)],
        names=["time", "fep-lambda"],
    )
    energies = pd.DataFrame({0.0: [0, 0, -3, -4], 1.0: [1, 2, 0, 0]}, index=index)
    observed = []

    def detect(group, series):
        observed.append(series.tolist())
        return group

    monkeypatch.setattr(processing.subsampling, "equilibrium_detection", detect)
    result = processing.detect_equilibrium_u_nk(energies)
    assert observed == [[1, 2], [-3, -4]]
    pd.testing.assert_frame_equal(result, energies)
