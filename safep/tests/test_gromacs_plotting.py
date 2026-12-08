"""Tests for GROMACS diagnostic figures."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from safep.gromacs_input import GromacsData, GromacsRun
from safep.gromacs_plotting import make_gromacs_figure


def test_make_gromacs_figure_shows_totals_and_multicomponent_counts():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    derivatives = pd.DataFrame({"vdw": [1.0] * 4}, index=index)
    run = GromacsRun(
        GromacsData(derivatives, None, 300.0),
        {"TI": (1.0, 0.1)},
        None,
        "blue",
    )
    figure = make_gromacs_figure({"Replica1": run})
    try:
        assert len(figure.axes) == 2
        assert "Replica1: TI" in [
            label.get_text() for label in figure.axes[0].get_xticklabels()
        ]
        assert len(figure.axes[1].patches) == 2
        assert [bar.get_height() for bar in figure.axes[1].patches] == [2, 2]
        assert [label.get_text() for label in figure.axes[1].get_xticklabels()] == [
            "Replica1: (0, 0)", "Replica1: (0, 1)"
        ]
    finally:
        plt.close(figure)


def test_make_gromacs_figure_rejects_empty_runs():
    with pytest.raises(ValueError, match="No GROMACS replicas"):
        make_gromacs_figure({})


def test_make_gromacs_figure_keeps_header_state_order():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (0.0, 0.5), (0.0, 0.25)],
        names=["time", "vdw-lambda"],
    )
    derivatives = pd.DataFrame({"vdw": [1.0, 2.0, 3.0]}, index=index)
    run = GromacsRun(
        GromacsData(
            derivatives, None, 298.0, ((0.0,), (0.5,), (0.25,))
        ),
        {"TI": (1.0, 0.1)},
        None,
    )
    figure = make_gromacs_figure({"Replica1": run})
    try:
        assert [label.get_text() for label in figure.axes[1].get_xticklabels()] == [
            "Replica1: (0)", "Replica1: (0.5)", "Replica1: (0.25)"
        ]
    finally:
        plt.close(figure)


def test_main_saves_gromacs_figure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safep import AFEP_parse as afep

    run = GromacsRun(GromacsData(None, None, 300.0), {"TI": (1.0, 0.1)}, None)
    args = SimpleNamespace(make_figures=True, dataroot=tmp_path)
    saved = []

    class DummyFigure:
        def savefig(self, path):
            saved.append(path)

    monkeypatch.setattr(afep, "AFEPArgumentParser", lambda: object())
    monkeypatch.setattr(
        afep,
        "AFEPArguments",
        SimpleNamespace(from_AFEPArgumentParser=lambda parser: args),
    )
    monkeypatch.setattr(afep, "process_replicas", lambda args, colors: {"R1": run})
    monkeypatch.setattr(
        afep, "get_summary_statistics", lambda args, runs: ("TI result", [0.6], 0.6, 0.1)
    )
    monkeypatch.setattr(afep, "make_gromacs_figure", lambda runs: DummyFigure())
    monkeypatch.setattr(afep, "make_figures", lambda *args: pytest.fail("NAMD path"))
    monkeypatch.setattr(afep.plt, "show", lambda: None)

    afep.main()
    assert saved == [tmp_path / "GROMACS_estimates.pdf"]
