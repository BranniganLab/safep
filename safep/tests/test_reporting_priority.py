"""Focused checks for reporting and plot data."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from safep.AFEP_parse import get_sterr, get_summary_statistics
from safep.plotting import plot_samples

@pytest.mark.xfail(reason="This tests a potential bug")
def test_summary_converts_replicas_to_kcal_per_mol():
    """Given: Three replica BAR estimates in reduced energy units.
    When: Summary statistics are generated at a specified RT.
    Then: Individual estimates, mean, and standard error use kcal per mole.
    """

    def run(value):
        return SimpleNamespace(
            cumulative=pd.DataFrame(
                {("BAR", "f"): [0.0, value], ("BAR", "errors"): [0.0, 0.2]}
            )
        )

    runs = {"replica1": run(1.0), "replica2": run(2.0), "replica3": run(3.0)}
    text, values, mean, error = get_summary_statistics(
        SimpleNamespace(RT_kcal_per_mol=2.0), runs
    )
    np.testing.assert_allclose(values, [2, 4, 6])
    assert mean == 4
    assert error == 1.2
    assert "kcal/mol" in text


def test_plot_samples_counts_nonempty_rows_by_lambda():
    """Given: Two lambda windows with some missing energy rows.
    When: Sample counts are plotted.
    Then: The plotted counts exclude rows with no available energy.
    """
    index = pd.MultiIndex.from_tuples(
        [(0, 0.0), (1, 0.0), (0, 1.0)], names=["time", "fep-lambda"]
    )
    energies = pd.DataFrame(
        {0.0: [0.0, np.nan, -1.0], 1.0: [1.0, np.nan, 0.0]}, index=index
    )
    fig, ax = plt.subplots()
    try:
        plot_samples(ax, energies, label="samples")
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.0, 1.0])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [1, 1])
    finally:
        plt.close(fig)


def test_single_replica_standard_error_uses_replica_uncertainty():
    """Given: One replica with a known BAR uncertainty.
    When: Its uncertainty is used in the summary.
    Then: The returned uncertainty equals that replica's uncertainty.
    """
    assert np.isclose(get_sterr([2.0], [0.3]), 0.3)
