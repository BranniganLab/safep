"""Focused tests for BAR result extraction and estimator composition."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from safep.estimators import do_estimation, get_BAR


def test_get_bar_extracts_adjacent_values_and_propagates_errors():
    """Given: Three BAR states with known differences and errors.
    When: Their results are extracted.
    Then: Differences and propagated errors follow state order.
    """
    states = [0.0, 0.4, 1.0]
    bar = SimpleNamespace(
        states_=states,
        delta_f_=pd.DataFrame(
            [[0, 2, 5], [-2, 0, 3], [-5, -3, 0]], index=states, columns=states
        ),
        d_delta_f_=pd.DataFrame(
            [[0, 3, 99], [3, 0, 4], [99, 4, 0]], index=states, columns=states
        ),
    )

    lambdas, midpoints, cumulative, differences, errors, cumulative_errors = get_BAR(
        bar
    )

    np.testing.assert_allclose(lambdas, states)
    np.testing.assert_allclose(midpoints, [0.2, 0.7])
    np.testing.assert_allclose(cumulative, [0, 2, 5])
    np.testing.assert_allclose(differences, [2, 3])
    np.testing.assert_allclose(errors, [3, 4])
    np.testing.assert_allclose(cumulative_errors, [0, 3, 5])


@pytest.fixture
def constant_offset_energies():
    """Given: Constant state offsets.
    When: States are sampled in reverse order.
    Then: The energies have known free energy differences.
    """
    index = pd.MultiIndex.from_tuples(
        [(time, state) for state in [1.0, 0.5, 0.0] for time in range(8)],
        names=["time", "fep-lambda"],
    )
    offsets = {0.0: 0.0, 0.5: 1.0, 1.0: 3.0}
    energies = pd.DataFrame(
        [[value - offsets[state] for value in offsets.values()] for _, state in index],
        index=index,
        columns=list(offsets),
    )
    energies.attrs = {"temperature": 300.0, "energy_unit": "kT"}
    return energies


@pytest.mark.parametrize("method", ["BAR", "EXP", "both"])
@pytest.mark.xfail(reason="This tests a potential bug")
def test_do_estimation_constant_state_offsets(constant_offset_energies, method):
    """Given: Constant state offsets.
    When: Free energies are estimated in each mode.
    Then: Results match the known differences.

    Whether BAR must support this degenerate but perfectly overlapping input is
    uncertain; the current PyMBAR solver raises a BoundsError for it.
    """
    per_window, cumulative = do_estimation(constant_offset_energies, method=method)

    np.testing.assert_allclose(per_window.index, [0.25, 0.75])
    np.testing.assert_allclose(cumulative.index, [0.0, 0.5, 1.0])
    assert set(per_window.columns.get_level_values(0)) == (
        {"BAR", "EXP"} if method == "both" else {method}
    )
    assert set(cumulative.columns.get_level_values(0)) == (
        {"BAR", "EXP"} if method == "both" else {method}
    )
    if method in ("BAR", "both"):
        np.testing.assert_allclose(per_window[("BAR", "df")], [1, 2], atol=1e-7)
        np.testing.assert_allclose(cumulative[("BAR", "f")], [0, 1, 3], atol=1e-7)
        np.testing.assert_allclose(per_window[("BAR", "ddf")], [0, 0], atol=1e-7)
        np.testing.assert_allclose(cumulative[("BAR", "errors")], [0, 0, 0], atol=1e-7)
    if method in ("EXP", "both"):
        np.testing.assert_allclose(per_window[("EXP", "dG_f")], [1, 2])
        np.testing.assert_allclose(per_window[("EXP", "dG_b")], [-1, -2])
        np.testing.assert_allclose(
            per_window[("EXP", "difference")], [0, 0], atol=1e-14
        )
        np.testing.assert_allclose(cumulative[("EXP", "ff")], [0, 1, 3])
        np.testing.assert_allclose(cumulative[("EXP", "fb")], [0, 1, 3])


def test_do_estimation_bar_output_and_sorting(monkeypatch, constant_offset_energies):
    """Given: A fitted BAR result.
    When: Free energies are estimated.
    Then: Ordered output retains its values and uncertainties.
    """
    states = [0.0, 0.5, 1.0]

    class KnownBAR:
        def fit(self, energies):
            assert energies.index.get_level_values("fep-lambda").is_monotonic_increasing
            self.states_ = states
            self.delta_f_ = pd.DataFrame(
                [[0, 1, 3], [-1, 0, 2], [-3, -2, 0]], index=states, columns=states
            )
            self.d_delta_f_ = pd.DataFrame(
                [[0, 3, 0], [3, 0, 4], [0, 4, 0]], index=states, columns=states
            )
            return self

    monkeypatch.setattr("safep.estimators.BAR", KnownBAR)
    per_window, cumulative = do_estimation(constant_offset_energies, method="BAR")

    np.testing.assert_allclose(per_window.index, [0.25, 0.75])
    np.testing.assert_allclose(cumulative.index, states)
    np.testing.assert_allclose(per_window[("BAR", "df")], [1, 2])
    np.testing.assert_allclose(per_window[("BAR", "ddf")], [3, 4])
    np.testing.assert_allclose(cumulative[("BAR", "f")], [0, 1, 3])
    np.testing.assert_allclose(cumulative[("BAR", "errors")], [0, 3, 5])
