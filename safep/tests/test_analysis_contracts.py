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


def test_fepout_guess_lambda_and_both_directions(tmp_path, capsys):
    from safep.fileIO import read_FEPOUT, read_Files
    path = tmp_path / 'window75.fepout'
    path.write_text('# LAMBDA2 0.90 LAMBDA_IDWS 0.50\nFepEnergy: 10 1 2 3 5 6 7 300 8\nFepE_back: 20 2 3 4 7 -1 -2 301 -3\n')
    result = read_FEPOUT(str(path))
    assert 'lambda is not defined' in capsys.readouterr().out
    assert list(result.columns) == ['step', 'Elec_l', 'Elec_ldl', 'vdW_l', 'vdW_ldl', 'dE', 'dE_avg', 'Temp', 'dG', 'FromLambda', 'ToLambda', 'window', 'up']
    np.testing.assert_allclose(result.step, [10, 20])
    np.testing.assert_allclose(result.FromLambda, [.75, .75])
    np.testing.assert_allclose(result.ToLambda, [.9, .5])
    np.testing.assert_allclose(result.window, [.825, .625])
    assert result.up.tolist() == [True, False]
    np.testing.assert_allclose(result.dE, [6, -1])
    combined = read_Files([str(path)])
    np.testing.assert_allclose(combined.index, [.825, .625])
    np.testing.assert_allclose(combined.dVdW, [2, 3])


def test_fepout_unexpected_record_is_reported(tmp_path, capsys):
    from safep.fileIO import read_FEPOUT
    path = tmp_path / 'window50.fepout'
    path.write_text('not_an_energy_record 1 2\n')
    assert read_FEPOUT(str(path)) == 0
    assert 'Unexpected line start: not_an_energy_record' in capsys.readouterr().out


def test_pdf_ml_grid_histogram_and_fit():
    from scipy.stats import norm
    forward = np.array([1., 4., 0., 3., 2.])
    backward = np.array([.5, -1., 0., .5, -2.])
    ordered, empirical, centers, hist, params, grid, density, expected = processing.get_PDF(forward, backward, DiscrepancyFitting='ML', dx=.25, binNum=3)
    differences = forward + backward
    np.testing.assert_allclose(ordered, np.sort(differences))
    np.testing.assert_allclose(empirical, [0, .2, .4, .6, .8])
    np.testing.assert_allclose(params, [np.mean(differences), np.std(differences)])
    counts, edges = np.histogram(differences, bins=3, density=True)
    np.testing.assert_allclose(hist, counts)
    np.testing.assert_allclose(centers, (edges[:-1]+edges[1:])/2)
    np.testing.assert_allclose(grid, np.arange(min(differences), max(differences), .25))
    np.testing.assert_allclose(density, norm.pdf(grid, *params))
    np.testing.assert_allclose(expected, norm.pdf(centers, *params))
