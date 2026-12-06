"""Tests of analysis options and free-energy summaries."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from safep import AFEP_parse, RFEP_analysis, processing


def test_precomputed_gradients_decoupling_and_missing_endpoint():
    restraint = {'name': 'wall', 'lambdaExponent': 2, 'decoupling': True}
    trajectory = {'wall': {'L': [0., .4, 1.], 'dAdL': [2., 3., np.nan]}}
    result = RFEP_analysis.get_precomputed_gradients(restraint, trajectory)
    np.testing.assert_allclose(result.index, [1., .6, 0.])
    np.testing.assert_allclose(result.values, [-2., -3., 0.])
    assert trajectory['wall']['dAdL'][-1] == 0


def test_precomputed_gradients_coupling_preserves_values():
    trajectory = {'bias': {'L': [0., 1.], 'dAdL': [4., 7.]}}
    result = RFEP_analysis.get_precomputed_gradients({'name': 'bias'}, trajectory)
    np.testing.assert_allclose(result.index, [0, 1])
    np.testing.assert_allclose(result.values, [4, 7])


def test_trajectory_filename_selection(tmp_path):
    assert RFEP_analysis.get_colvars_traj_filename({'traj_file': 'custom.traj', 'output_prefix': 'ignored'}, tmp_path) == tmp_path / 'custom.traj'
    assert RFEP_analysis.get_colvars_traj_filename({'output_prefix': 'result'}, tmp_path) == tmp_path / 'result.colvars.traj'


def test_summary_statistics_natural_order_and_error():
    def run(value, error):
        return SimpleNamespace(cumulative=pd.DataFrame({('BAR', 'f'): [0, value], ('BAR', 'errors'): [0, error]}))
    args = SimpleNamespace(RT_kcal_per_mol=2.)
    text, values, mean, error = AFEP_parse.get_summary_statistics(args, {'replica10': run(3, .2), 'replica2': run(1, .15)})
    assert text.index('replica2') < text.index('replica10')
    assert values == [2., 6.]
    assert mean == 4 and error == .5
    assert 'mean: 4.0 kcal/mol' in text


def test_convergence_exp_uses_sample_percentiles(monkeypatch):
    idx = pd.MultiIndex.from_product([range(4), [0., 1.]], names=['time', 'fep-lambda'])
    data = pd.DataFrame({'energy': range(8)}, index=idx)
    calls = []
    def sample(groups, low, high):
        calls.append((low, high))
        return (low, high)
    def estimate(partial):
        low, high = partial
        return [], [], np.array([low + 2]), np.array([high + 4])
    monkeypatch.setattr(processing, 'subsample', sample)
    monkeypatch.setattr(processing, 'get_exponential', estimate)
    forward, ferr, backward, berr = processing.do_convergence(data, num_points=2, estimator='EXP')
    assert calls == [(0, 50), (50, 100), (0, 100), (0, 100)]
    np.testing.assert_allclose(forward, [28, 53])
    np.testing.assert_allclose(ferr, [26, 51])
    np.testing.assert_allclose(backward, [78, 53])
    np.testing.assert_allclose(berr, [26, 51])
    with pytest.raises(AssertionError):
        processing.do_convergence(data, estimator='bad')


def test_convergence_bar_returns_estimate_and_error_for_each_direction(monkeypatch):
    idx = pd.MultiIndex.from_product([range(4), [0., 1.]], names=['time', 'fep-lambda'])
    data = pd.DataFrame({'energy': range(8)}, index=idx)
    monkeypatch.setattr(processing, 'subsample', lambda groups, low, high: (low, high))
    class FakeBAR:
        def fit(self, sample):
            return sample
    monkeypatch.setattr(processing, 'BAR', FakeBAR)
    monkeypatch.setattr(processing, 'get_BAR', lambda sample: (None, None, pd.Series([0, sample[0] + sample[1]]), None, None, [0, sample[1] - sample[0]]))
    forward, ferr, backward, berr = processing.do_convergence(data, num_points=2, estimator='BAR')
    np.testing.assert_allclose(forward, [50, 100])
    np.testing.assert_allclose(ferr, [50, 100])
    np.testing.assert_allclose(backward, [150, 100])
    np.testing.assert_allclose(berr, [50, 100])


def test_missing_initialization_and_empty_log():
    from safep.fileIO import initialize_global_conf
    with pytest.raises(ValueError, match='empty'):
        initialize_global_conf([])
    result, line = initialize_global_conf(['header\n', 'colvars: Initializing the collective variables module, version 2024.\n', 'other\n'])
    assert result == {'version': '2024'}
    assert line == 1
