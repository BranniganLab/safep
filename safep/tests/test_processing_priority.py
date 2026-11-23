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
