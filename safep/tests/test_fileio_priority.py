"""Tests for FEP input parsing and energy cache persistence."""

import pandas as pd
import pytest

from safep.fileIO import read_FEPOUT, read_UNK, save_UNK


def test_read_fepout_assigns_forward_and_backward_lambdas(tmp_path):
    """Given: A FEP output file with forward and backward energy records.
    When: The file is parsed.
    Then: Each record retains its energy and associated lambda direction.
    """
    path = tmp_path / "window.fepout"
    path.write_text(
        "# LAMBDA SET TO 0.5 LAMBDA2 0.75 LAMBDA_IDWS 0.25\n"
        "FepEnergy: 10 1 2 3 4 5 6 300 7\n"
        "FepE_back: 10 1 2 3 4 -5 6 300 -7\n"
    )
    result = read_FEPOUT(path)
    assert result["FromLambda"].tolist() == [0.5, 0.5]
    assert result["ToLambda"].tolist() == [0.75, 0.25]
    assert result["dE"].tolist() == [5, -5]
    assert result["up"].tolist() == [True, False]


def test_unk_round_trip_preserves_values_and_index(tmp_path):
    """Given: A multi-indexed energy table with numeric lambda columns.
    When: The table is saved and read back.
    Then: Its index, columns, and values are preserved.
    """
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 1.0)], names=["time", "fep-lambda"]
    )
    frame = pd.DataFrame([[0.0, 1.5], [-1.5, 0.0]], index=index, columns=[0.0, 1.0])
    path = tmp_path / "energies.csv"
    save_UNK(frame, path)
    pd.testing.assert_frame_equal(read_UNK(path), frame)


def test_save_unk_safety_prevents_overwrite(tmp_path):
    """Given: An existing energy cache and a different replacement table.
    When: The replacement is saved with safety enabled.
    Then: The original cache remains unchanged.
    """
    path = tmp_path / "energies.csv"
    path.write_text("original\n")
    save_UNK(pd.DataFrame({"value": [42]}), path)
    assert path.read_text() == "original\n"


def test_read_unk_missing_file_raises(tmp_path):
    """Given: A path to a nonexistent energy cache.
    When: The cache is read.
    Then: The missing-file error reaches the caller.
    """
    with pytest.raises(FileNotFoundError):
        read_UNK(tmp_path / "missing.csv")
