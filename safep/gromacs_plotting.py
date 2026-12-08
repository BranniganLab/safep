"""Diagnostic figures for GROMACS free-energy analysis."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.constants import R, calorie

from .gromacs_input import GromacsRun


def make_gromacs_figure(fepruns: Mapping[str, GromacsRun]) -> Figure:
    """Plot estimator totals and sampled frames for GROMACS replicas."""
    if not fepruns:
        raise ValueError("No GROMACS replicas to plot")
    figure, (totals_ax, counts_ax) = plt.subplots(
        2, 1, figsize=(9, 9), constrained_layout=True
    )
    labels, values, errors, colors = [], [], [], []
    count_labels, counts, count_colors = [], [], []
    for replica, run in fepruns.items():
        rt = R / (1000 * calorie) * run.data.temperature
        for method, (estimate, uncertainty) in run.estimates.items():
            labels.append(f"{replica}: {method}")
            values.append(estimate * rt)
            errors.append(None if uncertainty is None else uncertainty * rt)
            colors.append(run.color)
        frame = run.data.dhdl if run.data.dhdl is not None else run.data.u_nk
        levels = frame.index.names[1:]
        selected_levels = levels[0] if len(levels) == 1 else levels
        groups = {
            state: group
            for state, group in frame.groupby(level=selected_levels, sort=False)
        }
        states = (
            [state if len(state) > 1 else state[0] for state in run.data.state_order]
            if run.data.state_order is not None else groups
        )
        for state in states:
            group = groups[state]
            components = state if isinstance(state, tuple) else (state,)
            state_label = ", ".join(f"{float(value):g}" for value in components)
            count_labels.append(f"{replica}: ({state_label})")
            counts.append(len(group))
            count_colors.append(run.color)
    for position, (value, error, color) in enumerate(zip(values, errors, colors)):
        totals_ax.errorbar(position, value, yerr=error, fmt="o", color=color)
    totals_ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    totals_ax.set_ylabel("ΔG (kcal/mol)")
    counts_ax.bar(range(len(counts)), counts, color=count_colors)
    counts_ax.set_xticks(range(len(counts)), count_labels, rotation=45, ha="right")
    counts_ax.set_ylabel("Samples")
    return figure
