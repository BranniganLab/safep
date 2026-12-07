"""Behavioral checks for plotted data, errors, and labels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from safep import TI, plotting


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def plot_data():
    cumulative = pd.DataFrame(
        {("BAR", "f"): [0.0, 1.0, 3.0, 4.0], ("BAR", "errors"): [0.0, 0.1, 0.2, 0.3]},
        index=[0.0, 0.3, 0.6, 1.0],
    )
    per = pd.DataFrame(
        {
            ("BAR", "df"): [1.0, 2.0, 1.0],
            ("BAR", "ddf"): [0.1, 0.2, 0.3],
            ("EXP", "dG_f"): [1.2, 2.2, 0.9],
            ("EXP", "dG_b"): [-0.9, -1.8, -1.3],
            ("EXP", "difference"): [0.3, 0.4, -0.4],
        },
        index=[0.15, 0.45, 0.8],
    )
    return cumulative, per


def numeric(values):
    return np.asarray(values, dtype=float)


def test_general_plot_reuses_axes_and_plots_window_data(plot_data):
    """
    Given existing axes and cumulative and per-window estimates,
    When a general plot is drawn with custom options,
    Then the existing axes show the expected data, labels, size and limits.
    """
    cumulative, per = plot_data
    fig, axes = plt.subplots(4, 1)
    result, actual_axes = plotting.plot_general(
        cumulative,
        (-2, 9),
        per,
        (-4, 6),
        2,
        fig=fig,
        axes=axes,
        width=7,
        height=2,
        pdf_type="Histogram",
        color="green",
        label="sample",
        hysttype="lines",
        xlim=[-0.8, 0.8],
        fontsize=10,
    )
    assert result is fig and all(a is b for a, b in zip(actual_axes, axes))
    np.testing.assert_allclose(fig.get_size_inches(), [7, 6])
    assert axes[0].get_ylim() == pytest.approx((-2, 9))
    assert axes[1].get_ylim() == pytest.approx((-4, 6))
    assert axes[2].get_ylim() == pytest.approx((-0.8, 0.8))
    assert axes[0].lines[0].get_color() == "green"
    np.testing.assert_allclose(numeric(axes[0].lines[0].get_xdata()), cumulative.index)
    np.testing.assert_allclose(numeric(axes[0].lines[0].get_ydata()), [0, 2, 6, 8])
    np.testing.assert_allclose(numeric(axes[1].lines[0].get_ydata()), [2, 4, 2])
    np.testing.assert_allclose(numeric(axes[1].lines[1].get_ydata()), [2.4, 4.4, 1.8])
    np.testing.assert_allclose(numeric(axes[1].lines[2].get_ydata()), [1.8, 3.6, 2.6])
    assert axes[1].lines[2].get_linestyle() == "--"
    assert [t.get_text() for t in axes[1].get_legend().get_texts()] == [
        "BAR",
        "forward EXP",
        "backward EXP",
    ]
    np.testing.assert_allclose(numeric(axes[2].lines[0].get_ydata()), [0.3, 0.4, -0.4])
    assert axes[3].get_xlabel() == "Histogram"
    assert all(a.yaxis.label.get_fontsize() == 10 for a in axes)


@pytest.mark.parametrize("errorbars", [True, False])
def test_convergence_plot_displays_both_directions(errorbars):
    """
    Given forward and backward estimates with uncertainties,
    When a convergence plot is drawn with error bars enabled or disabled,
    Then both series, colors, legend and uncertainty settings are displayed.
    """
    fig, ax = plt.subplots()
    fs = np.array([1.0, 2.0, 3.0])
    ferr = np.array([0.1, 0.2, 0.3])
    bs = np.array([2.5, 2.8, 3.0])
    berr = np.array([0.4, 0.3, 0.2])
    assert (
        plotting.convergence_plot(
            ax,
            fs,
            ferr,
            bs,
            berr,
            fwd_color="red",
            bwd_color="blue",
            fontsize=11,
            errorbars=errorbars,
        )
        is ax
    )
    np.testing.assert_allclose(
        numeric(ax.lines[0].get_xdata()), [0.1, 1 / 3 + 0.1, 2 / 3 + 0.1]
    )
    np.testing.assert_allclose(numeric(ax.lines[0].get_ydata()), fs)
    np.testing.assert_allclose(numeric(ax.lines[1].get_ydata()), bs)
    assert ax.lines[0].get_color() == "red" and ax.lines[1].get_color() == "blue"
    assert ax.lines[1].get_linestyle() == "--"
    assert ax.get_ylim() == pytest.approx((2.25, 3.75))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "Forward Time Sampling",
        "Backward Time Sampling",
    ]
    assert len(ax.containers) == 2
    assert all(container.has_yerr == errorbars for container in ax.containers)


def test_hysteresis_histogram_and_annotation(plot_data):
    """
    Given per-window discrepancies,
    When classic hysteresis and a histogram are plotted,
    Then the line segments, histogram bins and annotation reflect the input.
    """
    _, per = plot_data
    fig, (hyst, pdf) = plt.subplots(1, 2)
    a, b = plotting.plot_hysteresis(
        (hyst, pdf),
        per,
        "classic",
        color="orange",
        fontsize=9,
        pdf_type="Histogram",
        xlim=[-1, 1],
    )
    assert a is hyst and b is pdf
    segments = hyst.collections[0].get_segments()
    np.testing.assert_allclose([s[1, 1] for s in segments], [0.3, 0.4, -0.4])
    np.testing.assert_allclose([s[0, 0] for s in segments], per.index)
    expected_y, edges = np.histogram(per.EXP["difference"], density=True)
    np.testing.assert_allclose(numeric(pdf.lines[0].get_xdata()), expected_y)
    np.testing.assert_allclose(
        numeric(pdf.lines[0].get_ydata()), (edges[:-1] + edges[1:]) / 2
    )
    assert pdf.get_xlabel() == "Histogram"
    assert len(pdf.texts) == 1
    assert pdf.texts[0].get_position() == (0.15, 0.95)
    assert "0.1" in pdf.texts[0].get_text()


def test_hysteresis_without_text_and_bad_style(plot_data):
    """
    Given per-window discrepancies and plotting options,
    When hysteresis is drawn without a textbox or with an invalid style,
    Then the textbox is omitted and the invalid style is rejected.
    """
    _, per = plot_data
    fig, axes = plt.subplots(1, 2)
    plotting.plot_hysteresis(axes, per, "lines", pdf_type="Histogram", textbox=False)
    assert not axes[1].texts
    with pytest.raises(AssertionError, match="hysttype"):
        plotting.plot_hysteresis(axes, per, "unknown")


def test_harmonic_wall_factory_arguments_and_default_decoupling():
    """
    Given explicit harmonic-wall parameters and different force constants,
    When walls are constructed with default and explicit decoupling,
    Then the settings and inferred decoupling flags are preserved.
    """
    wall = TI.make_harmonicWall(
        FC=3,
        targetFC=4,
        targetFE=2,
        upperWalls=5,
        lowerWalls=-2,
        schedule=[0, 1],
        numSteps=40,
        targetEQ=12,
        name="test",
        lambdaExp=3,
    )
    assert wall == {
        "name": "test",
        "targetForceConstant": 4,
        "lambdaExponent": 2,
        "forceConstant": 3,
        "upperWalls": 5,
        "schedule": [0, 1],
        "targetNumSteps": 40,
        "targetEquilSteps": 12,
        "lowerWalls": -2,
        "lambdaExp": 3,
        "decoupling": False,
    }
    assert TI.make_harmonicWall(FC=3, targetFC=0)["decoupling"] is True
    assert TI.make_harmonicWall(FC=0, targetFC=0)["decoupling"] is False
    assert (
        TI.make_harmonicWall(FC=3, targetFC=0, decoupling=False)["decoupling"] is False
    )


def test_ti_plot_values_dimensions_and_legend():
    """
    Given cumulative and per-window TI estimates,
    When the TI plot is generated with custom dimensions and color,
    Then the lines, labels, legend and figure dimensions match the input.
    """
    cumulative = pd.DataFrame(
        {"dG": [0.0, 2.0, 3.0], "error": [0.0, 0.2, 0.4]}, index=[0.0, 0.5, 1.0]
    )
    per = pd.DataFrame(
        {"dGdL": [1.0, 4.0, 3.0], "error": [0.1, 0.3, 0.2]}, index=[0.0, 0.5, 1.0]
    )
    fig, (cum, each) = TI.plot_TI(
        cumulative, per, width=5, height=2, color="brown", fontsize=14
    )
    np.testing.assert_allclose(fig.get_size_inches(), [5, 6])
    np.testing.assert_allclose(numeric(cum.lines[0].get_xdata()), [0, 0.5, 1])
    np.testing.assert_allclose(numeric(cum.lines[0].get_ydata()), [0, 2, 3])
    np.testing.assert_allclose(numeric(cum.lines[1].get_ydata()), [3, 3])
    np.testing.assert_allclose(numeric(each.lines[0].get_ydata()), [1, 4, 3])
    assert cum.lines[0].get_color() == each.lines[0].get_color() == "brown"
    assert any(
        "Final Value:" in text.get_text() for text in cum.get_legend().get_texts()
    )
    assert cum.yaxis.label.get_fontsize() == 14
    assert each.get_xlabel() == r"$\lambda$"


def test_minimal_convergence_plot_error_intervals():
    """
    Given two convergence values and uncertainties,
    When the minimal convergence plot is drawn,
    Then the points and error intervals have the expected positions and label.
    """
    _, ax = plt.subplots()
    assert (
        plotting.do_conv_plot(
            ax, [0.2, 0.9], [2.0, 4.0], [0.5, 1.0], "purple", label="Replica"
        )
        is ax
    )
    line = ax.lines[0]
    np.testing.assert_allclose(numeric(line.get_xdata()), [0.2, 0.9])
    np.testing.assert_allclose(numeric(line.get_ydata()), [2.0, 4.0])
    assert line.get_color() == "purple"
    container = ax.containers[0]
    assert container.get_label() == "Replica"
    assert container.has_yerr
    segments = container.lines[2][0].get_segments()
    np.testing.assert_allclose(segments[0], [[0.2, 1.5], [0.2, 2.5]])
    np.testing.assert_allclose(segments[1], [[0.9, 3.0], [0.9, 5.0]])


def test_textbox_statistics_and_options():
    """
    Given discrepancy values and a PDF with a known mode,
    When the hysteresis annotation is added with custom placement,
    Then the annotation reports the expected statistics and placement.
    """
    _, ax = plt.subplots()
    assert (
        plotting.add_hyst_textbox(
            [1, 2, 3], [-2, 0, 2], [0.1, 0.6, 0.3], ax, xoffset=0.3, yoffset=0.7, fs=9
        )
        is ax
    )
    annotation = ax.texts[0]
    assert annotation.get_position() == (0.3, 0.7)
    assert annotation.get_fontsize() == 9
    assert "mode=$0" in annotation.get_text()
    assert r"$\mu$=2.0" in annotation.get_text()
    assert r"$\sigma$=0.82" in annotation.get_text()
    assert annotation.get_transform() == ax.transAxes


def test_discrepancy_plot_uses_sum_and_lambda_values():
    """
    Given forward and backward estimates at two lambda midpoints,
    When a discrepancy plot is drawn,
    Then the vertical segments show their sums at the correct positions.
    """
    _, ax = plt.subplots()
    result = plotting.fb_discrepancy_plot(
        [0.25, 0.75], np.array([2.0, 5.0]), [-1.0, -3.0]
    )
    assert result is ax
    segments = ax.collections[0].get_segments()
    np.testing.assert_allclose(segments[0], [[0.25, 0], [0.25, 1]])
    np.testing.assert_allclose(segments[1], [[0.75, 0], [0.75, 2]])
    assert ax.get_xlabel() == "Lambda"
    assert ax.get_ylabel() == "Diff. in delta-G"
