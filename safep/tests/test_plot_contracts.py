"""Check plot data and option handling without comparing rendered images."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from safep import plotting


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("style,pdf", [("classic", "Histogram"), ("lines", "KDE")])
def test_general_plot_data_and_hysteresis(style, pdf):
    """
    Given cumulative and per-window estimates,
    When a general plot is made with histogram or KDE hysteresis,
    Then the plotted values, axes and annotation reflect the supplied data.
    """
    cumulative = pd.DataFrame(
        {("BAR", "f"): [0.0, 1.0, 3.0, 4.0], ("BAR", "errors"): [0.0, 0.1, 0.2, 0.3]},
        index=[0.0, 0.3, 0.6, 1.0],
    )
    per = pd.DataFrame(
        {
            ("BAR", "df"): [1.0, 2.0, 1.0],
            ("BAR", "ddf"): [0.1, 0.2, 0.1],
            ("EXP", "dG_f"): [1.0, 2.0, 1.0],
            ("EXP", "dG_b"): [-0.9, -1.8, -1.3],
            ("EXP", "difference"): [0.1, 0.2, -0.3],
        },
        index=[0.15, 0.45, 0.8],
    )
    fig, axes = plotting.plot_general(
        cumulative,
        (-1, 10),
        per,
        (-3, 5),
        2,
        hysttype=style,
        pdf_type=pdf,
        errorbars=False,
    )
    np.testing.assert_allclose(
        np.asarray(axes[0].lines[0].get_ydata(), dtype=float), [0, 2, 6, 8]
    )
    np.testing.assert_allclose(
        np.asarray(axes[1].lines[0].get_ydata(), dtype=float), [2, 4, 2]
    )
    assert axes[3].get_xlabel() == pdf
    assert len(axes[3].texts) == 1
    assert len(fig.axes) == 4


def test_convergence_and_discrepancy_plots():
    """
    Given forward and backward convergence and discrepancy values,
    When the plotting helpers are called,
    Then the returned axes show the expected labels and limits.
    """
    fig, ax = plt.subplots()
    plotting.convergence_plot(
        ax,
        np.array([1.0, 2.0]),
        np.array([0.1, 0.2]),
        np.array([1.5, 2.0]),
        np.array([0.3, 0.2]),
        errorbars=False,
    )
    assert ax.get_xlabel() == "Fraction of Simulation Time"
    assert ax.get_ylim() == pytest.approx((1.25, 2.75))
    fig, ax = plt.subplots()
    assert plotting.do_conv_plot(ax, [0, 1], [2, 3], [0.1, 0.2], "red") is ax
    assert (
        plotting.fb_discrepancy_plot(
            [0.2, 0.8], np.array([1, 2]), [-0.5, -1]
        ).get_title()
        == "Fwd-bwd discrepancies by lambda"
    )
    assert (
        plotting.fb_discrepancy_hist(np.array([1, 2]), [-0.5, -1]).get_ylabel()
        == "Count"
    )
