"""Tests for selecting cached, raw, and missing replica inputs."""

from types import SimpleNamespace

import pandas as pd
import pytest
import safep
from matplotlib import pyplot as plt

from safep import fepruns

@pytest.mark.xfail(reason="This tests a potential bug")
def test_process_replicas_uses_cache_and_skips_missing(tmp_path, monkeypatch, capsys):
    """Given: A cached replica and a replica with no input files.
    When: Replicas are processed.
    Then: The cache is used and the missing replica is reported and skipped.
    """
    cached_dir = tmp_path / "cached"
    cached_dir.mkdir()
    (cached_dir / "decorrelated.csv").write_text("cache")
    (tmp_path / "missing").mkdir()
    energies = pd.DataFrame({0.0: [0.0]})
    calls = []
    monkeypatch.setattr(safep, "read_UNK", lambda path: calls.append(path) or energies)
    monkeypatch.setattr(fepruns, "FepRun", lambda *args: (args[0], args[-1]))
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["cached", "missing"], filename_pattern="*.fepout"
    )
    result = fepruns.process_replicas(args, iter(["red", "blue"]))
    assert list(result) == ["cached"]
    assert result["cached"][0] is energies
    assert result["cached"][1] == "red"
    assert calls == [cached_dir / "decorrelated.csv"]
    assert "no fepout files found" in capsys.readouterr().out.lower()

@pytest.mark.xfail(reason="This tests a potential bug")
def test_process_replicas_reads_raw_files_when_cache_is_absent(tmp_path, monkeypatch):
    """Given: A replica with a raw FEP file and no cache.
    When: Replicas are processed.
    Then: The raw file is processed and its result populates the replica.
    """
    replica_dir = tmp_path / "raw"
    replica_dir.mkdir()
    raw_file = replica_dir / "run.fepout"
    raw_file.write_text("raw")
    energies = pd.DataFrame({0.0: [0.0]})
    calls = []
    monkeypatch.setattr(
        fepruns, "read_and_decorrelate", lambda *args: calls.append(args) or energies
    )
    monkeypatch.setattr(fepruns, "FepRun", lambda *args: args[0])
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["raw"], filename_pattern="*.fepout"
    )
    result = fepruns.process_replicas(args, iter(["red"]))
    assert result["raw"] is energies
    assert calls == [(args, "raw", replica_dir / "decorrelated.csv", [raw_file])]


@pytest.mark.parametrize("detect_equilibrium", [False, True])
@pytest.mark.xfail(reason="This tests a potential bug")
def test_read_and_decorrelate_saves_only_equilibrated_samples(
    tmp_path, monkeypatch, detect_equilibrium
):
    """Given: Raw replica data and an equilibrium detection setting.
    When: The replica is read and processed.
    Then: Detection and caching occur only when requested.
    """
    index = pd.MultiIndex.from_tuples(
        [(1, 1.0), (0, 0.0)], names=["time", "fep-lambda"]
    )
    energies = pd.DataFrame({1.0: [1.0, 2.0], 0.0: [3.0, 4.0]}, index=index)
    calls = []
    monkeypatch.setattr(
        fepruns.namd, "extract_u_nk", lambda files, temperature: energies
    )
    monkeypatch.setattr(safep, "plot_samples", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        safep,
        "detect_equilibrium_u_nk",
        lambda frame: calls.append("detect") or frame.iloc[:1],
    )
    monkeypatch.setattr(
        safep,
        "save_UNK",
        lambda frame, path: calls.append((frame.copy(), path)),
    )
    args = SimpleNamespace(
        dataroot=tmp_path, temperature=300, detect_equilibrium=detect_equilibrium
    )
    cache = tmp_path / "decorrelated.csv"
    result = fepruns.read_and_decorrelate(
        args, "replica", cache, [tmp_path / "raw.fepout"]
    )
    expected = energies.sort_index(axis=0, level=1).sort_index(axis=1)
    pd.testing.assert_frame_equal(
        result, expected.iloc[:1] if detect_equilibrium else expected
    )
    if detect_equilibrium:
        assert calls[0] == "detect"
        pd.testing.assert_frame_equal(calls[1][0], expected.iloc[:1])
        assert calls[1][1] == cache
    else:
        assert calls == []
    assert (tmp_path / "replica_FEP_number_of_samples.pdf").is_file()
    plt.close("all")


def test_fep_run_uses_supplied_results_without_reestimating(monkeypatch):
    """Given: Energy samples and complete precomputed replica results.
    When: A FepRun is constructed.
    Then: It retains the results without rerunning estimators.
    """

    def unexpected(*args, **kwargs):
        pytest.fail("precomputed results should not trigger estimation")

    monkeypatch.setattr(safep, "do_estimation", unexpected)
    monkeypatch.setattr(safep, "do_convergence", unexpected)
    monkeypatch.setattr(safep, "do_per_lambda_convergence", unexpected)
    energies = pd.DataFrame({"0.0": [0.0], "1.0": [1.0]})
    per_window = pd.DataFrame({"df": [2.0]})
    cumulative = pd.DataFrame({"f": [0.0, 2.0]})
    convergence = pd.DataFrame({"df": [0.1]})
    run = fepruns.FepRun(
        energies,
        per_window,
        cumulative,
        [1, 2],
        [0.1, 0.2],
        [2, 1],
        [0.2, 0.1],
        convergence,
        "red",
    )
    assert run.u_nk.columns.tolist() == [0.0, 1.0]
    pd.testing.assert_frame_equal(run.per_window, per_window)
    pd.testing.assert_frame_equal(run.cumulative, cumulative)
    assert run.forward.tolist() == [1, 2]
    assert run.backward.tolist() == [2, 1]
