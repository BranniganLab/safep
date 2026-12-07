"""Behavior checks for previously untested analysis entry points."""
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.constants import R, calorie

from safep import AFEP_parse, plotting, processing


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def plot_data():
    cumulative = pd.DataFrame({('BAR', 'f'): [0., 1., 3., 4.], ('BAR', 'errors'): [0., .1, .2, .3]}, index=[0., .3, .6, 1.])
    per = pd.DataFrame({('BAR', 'df'): [1., 2., 1.], ('BAR', 'ddf'): [.1, .2, .3], ('EXP', 'dG_f'): [1.2, 2.2, .9], ('EXP', 'dG_b'): [-.9, -1.8, -1.3], ('EXP', 'difference'): [.3, .4, -.4]}, index=[.15, .45, .8])
    return cumulative, per


def test_parser_defaults_and_flags():
    """
    Given the AFEP command-line parser,
    When required and optional arguments are supplied,
    Then their defaults, types and flags are parsed correctly.
    """
    parser = AFEP_parse.AFEPArgumentParser()
    args = parser.parse_args(['--replicare', 'Rep*'])
    assert (args.path, args.fepoutre, args.replicare) == ('.', '*.fep*', 'Rep*')
    assert args.temperature == 303.15 and args.max_size == 1
    assert not args.detect_equilibrium and not args.make_figures and args.fittingMethod == 'LS'
    args = parser.parse_args(['--replicare', 'R?', '--path', '/tmp/example', '--fepoutre', '*.out', '--temperature', '310', '--max_size', '2.5', '--fittingMethod', 'ML', '--detect_equilibrium', '--make_figures'])
    assert (args.path, args.replicare, args.fepoutre) == ('/tmp/example', 'R?', '*.out')
    assert args.temperature == 310 and args.max_size == 2.5 and args.fittingMethod == 'ML'
    assert args.detect_equilibrium and args.make_figures
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_arguments_convert_cli_and_sort_replicas(tmp_path, monkeypatch):
    """
    Given a data directory with naturally numbered replicas and CLI arguments,
    When AFEP arguments are constructed from the parser,
    Then the paths, flags, replica order and thermal energy are correct.
    """
    for name in ['Replica10', 'Replica2']:
        (tmp_path / name).mkdir()
    parser = AFEP_parse.AFEPArgumentParser()
    monkeypatch.setattr('sys.argv', ['safep', '--path', str(tmp_path), '--replicare', 'Replica*', '--temperature', '300', '--detect_equilibrium', '--make_figures'])
    args = AFEP_parse.AFEPArguments.from_AFEPArgumentParser(parser)
    assert args.dataroot == tmp_path
    assert args.replicas == ['Replica2', 'Replica10']
    assert args.filename_pattern == '*.fep*'
    assert args.detect_equilibrium and args.make_figures
    assert args.RT_kcal_per_mol == pytest.approx(R * 300 / (1000 * calorie))


def test_aggregate_data_statistics():
    """
    Given two plotted discrepancy series,
    When their aggregate statistics are added to a second axis,
    Then the annotation contains their combined mean and standard deviation.
    """
    _, (source, destination) = plt.subplots(1, 2)
    source.plot([0, 1], [-.5, .5])
    source.plot([0, 1], [0, 1])
    assert AFEP_parse.do_agg_data(source, destination) is destination
    annotation = destination.texts[0]
    assert annotation.get_position() == (.175, .95)
    assert r'$\mu$=0.25' in annotation.get_text()
    assert r'$\sigma$=0.56' in annotation.get_text()
    assert annotation.get_fontsize() == 14


def test_plot_samples_counts_and_labels():
    """
    Given two lambda windows with one missing sample,
    When their sample counts are plotted,
    Then the points, logarithmic scale and labels describe the observed samples.
    """
    idx = pd.MultiIndex.from_tuples([(0, 0.), (1, 0.), (0, 1.)], names=['time', 'fep-lambda'])
    data = pd.DataFrame({0.: [1., np.nan, 2.]}, index=idx)
    _, ax = plt.subplots()
    assert plotting.plot_samples(ax, data, color='red', label='data') is ax
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 1])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1, 1])
    assert ax.get_yscale() == 'log'
    assert ax.get_ylabel() == 'Number of Samples'
    assert ax.get_xlabel() == r'$\lambda$'
    assert ax.get_legend().get_texts()[0].get_text() == 'data'


def test_shared_convergence_plot_scales_values_and_combines_legend():
    """
    Given two replicas with convergence estimates and uncertainties,
    When a shared convergence plot is constructed,
    Then each series is scaled by RT and the plot uses a shared legend and limits.
    """
    runs = {
        'a': SimpleNamespace(forward=np.array([1., 2.]), forward_error=np.array([.1, .2]), backward=np.array([3., 2.]), backward_error=np.array([.2, .1]), color='red'),
        'b': SimpleNamespace(forward=np.array([2., 3.]), forward_error=np.array([.2, .3]), backward=np.array([4., 3.]), backward_error=np.array([.3, .2]), color='blue'),
    }
    fig, ax = AFEP_parse.do_shared_convergence_plot(SimpleNamespace(RT_kcal_per_mol=2), runs, [2., 6.])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [2., 4.])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [6., 4.])
    assert ax.get_ylim() == pytest.approx((1, 7))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Forward Time Sampling', 'Backward Time Sampling']
    assert fig.axes == [ax]


def test_shared_per_lambda_plot_aggregates_replicas(plot_data):
    """
    Given two replicas with per-window discrepancies,
    When the shared per-lambda plot is made,
    Then both replica lines and the aggregate summary are shown.
    """
    _, per = plot_data
    other = per.copy()
    other[('EXP', 'difference')] = [-.2, .1, .5]
    runs = {'a': SimpleNamespace(per_window=per, color='red'), 'b': SimpleNamespace(per_window=other, color='blue')}
    fig, (hyst, pdf) = AFEP_parse.do_per_lambda_convergence_shared_axes(runs, 2.3456, .2)
    assert len(fig.axes) == 2
    assert len(hyst.lines) == 2
    np.testing.assert_allclose(hyst.lines[0].get_ydata(), [.3, .4, -.4])
    np.testing.assert_allclose(hyst.lines[1].get_ydata(), [-.2, .1, .5])
    assert hyst.get_title() == r'2.346$\pm$0.2 kcal/mol'
    assert len(pdf.texts) == 3


def test_equilibrium_detection_uses_each_sorted_unique_window(monkeypatch):
    """
    Given unsorted energy windows including a duplicate and missing columns,
    When equilibrium detection is applied,
    Then each window uses its appropriate available energy series and unique sorted rows.
    """
    idx = pd.MultiIndex.from_tuples([(2, 0.), (1, 0.), (1, 0.), (2, 1.), (1, 1.)], names=['time', 'fep-lambda'])
    data = pd.DataFrame({0.: [0, 0, 0, 5, 4], .5: [1, 2, 8, np.nan, np.nan], 1.: [3, 4, 9, 0, 0]}, index=idx)
    calls = []
    def detect(group, series):
        calls.append((group.copy(), series.copy()))
        return group.iloc[:1]
    monkeypatch.setattr(processing.subsampling, 'equilibrium_detection', detect)
    result = processing.detect_equilibrium_u_nk(data)
    assert len(calls) == 2 and len(result) == 2
    assert calls[0][0].index.get_level_values('time').tolist() == [1, 2]
    assert calls[0][1].name == 1.
    assert calls[1][0].index.get_level_values('time').tolist() == [1, 2]
    assert calls[1][1].name == 0.


def test_alternative_convergence_uses_equal_percentile_blocks(monkeypatch):
    """
    Given several samples in each lambda window,
    When alternative convergence uses two blocks,
    Then BAR receives each percentile block and returns its estimate and error.
    """
    idx = pd.MultiIndex.from_product([range(4), [0., 1.]], names=['time', 'fep-lambda'])
    data = pd.DataFrame({'energy': range(8)}, index=idx)
    calls = []
    monkeypatch.setattr(processing, 'subsample', lambda groups, low, high: calls.append((low, high)) or (low, high))
    class FakeBAR:
        def fit(self, subset):
            return subset
    monkeypatch.setattr(processing, 'BAR', FakeBAR)
    monkeypatch.setattr(processing, 'get_BAR', lambda result: (None, None, pd.Series([0., result[1]]), None, None, [0., result[0]+1]))
    values, errors = processing.alt_convergence(data, 2)
    assert calls == [(0., 50.), (50., 100.)]
    np.testing.assert_allclose(values, [50, 100])
    np.testing.assert_allclose(errors, [1, 51])


def test_general_figure_wrappers_pass_replica_data(monkeypatch, plot_data):
    """
    Given a replica and an existing general figure,
    When the initial figure is created and another replica is added,
    Then both calls pass the replica data, color, label and thermal scale.
    """
    cumulative, per = plot_data
    run = SimpleNamespace(cumulative=cumulative, per_window=per, color='green')
    fig = object()
    axes = object()
    calls = []
    def draw(*args, **kwargs):
        calls.append((args, kwargs))
        return fig, axes
    monkeypatch.setattr(AFEP_parse.safep, 'plot_general', draw)
    assert AFEP_parse.initialize_general_figure(2, 'a', run) == (fig, axes)
    assert calls[0][0] == (cumulative, None, per, None, 2)
    assert calls[0][1] == {'hysttype': 'lines', 'label': 'a', 'color': 'green'}
    assert AFEP_parse.add_to_general_figure(fig, axes, SimpleNamespace(RT_kcal_per_mol=3), 'b', run) == (fig, axes)
    assert calls[1][0] == (cumulative, None, per, None, 3)
    assert calls[1][1] == {'fig': fig, 'axes': axes, 'hysttype': 'lines', 'label': 'b', 'color': 'green'}


def test_make_figures_writes_three_named_outputs(tmp_path, monkeypatch):
    """
    Given replica results and a destination directory,
    When the figure workflow runs,
    Then general, time convergence and per-lambda figures are saved with their expected names.
    """
    saved = []
    class Figure:
        def savefig(self, path):
            saved.append(path)
    calls = []
    monkeypatch.setattr(AFEP_parse, 'do_general_figures_plot', lambda args, runs, mean, err: calls.append(('general', mean, err)) or (Figure(), None))
    monkeypatch.setattr(AFEP_parse, 'do_shared_convergence_plot', lambda args, runs, dgs: calls.append(('time', dgs)) or (Figure(), None))
    monkeypatch.setattr(AFEP_parse, 'do_per_lambda_convergence_shared_axes', lambda runs, mean, err: calls.append(('lambda', mean, err)) or (Figure(), None))
    AFEP_parse.make_figures(SimpleNamespace(dataroot=tmp_path), {'r': 'run'}, [1, 2], 1.5, .2)
    assert calls == [('general', 1.5, .2), ('time', [1, 2]), ('lambda', 1.5, .2)]
    assert saved == [tmp_path / 'FEP_general_figures.pdf', tmp_path / 'FEP_convergence.pdf', tmp_path / 'FEP_perLambda_convergence.pdf']


@pytest.mark.parametrize('detect', [False, True])
def test_read_and_decorrelate_sorts_plots_and_saves(tmp_path, monkeypatch, detect):
    """
    Given unsorted extracted FEP samples and an equilibrium-detection option,
    When a replica is read,
    Then samples are sorted and plotted, and detected samples are saved only when requested.
    """
    from safep import fepruns
    idx = pd.MultiIndex.from_tuples([(1, 1.), (0, 0.), (0, 1.)], names=['time', 'fep-lambda'])
    data = pd.DataFrame({1.: [1, 2, 3], 0.: [4, 5, 6]}, index=idx)
    events = []
    monkeypatch.setattr(fepruns.namd, 'extract_u_nk', lambda files, temp: events.append(('extract', files, temp)) or data)
    monkeypatch.setattr(fepruns.safep, 'plot_samples', lambda ax, frame, color, label: events.append(('plot', color, label)) or ax)
    monkeypatch.setattr(fepruns.safep, 'detect_equilibrium_u_nk', lambda frame: events.append(('detect',)) or frame.iloc[:1])
    monkeypatch.setattr(fepruns.safep, 'save_UNK', lambda frame, path: events.append(('save', path, len(frame))))
    args = SimpleNamespace(temperature=300, detect_equilibrium=detect, dataroot=tmp_path)
    result = fepruns.read_and_decorrelate(args, 'replica1', tmp_path / 'data.csv', ['input.fepout'])
    assert events[:2] == [('extract', ['input.fepout'], 300), ('plot', 'blue', 'Raw Data')]
    assert list(result.columns) == [0., 1.]
    assert len(result) == (1 if detect else 3)
    if detect:
        assert events[2:] == [('detect',), ('plot', 'orange', 'Equilibrium-Detected'), ('save', tmp_path / 'data.csv', 1)]
    else:
        assert len(events) == 2
    assert (tmp_path / 'replica1_FEP_number_of_samples.pdf').is_file()


def test_general_figures_combine_replicas_and_summary(monkeypatch):
    """
    Given two replica results and summary statistics,
    When the general figure workflow runs,
    Then the first replica initializes the figure, the second is added, and a summary is applied.
    """
    fig, axes = plt.subplots(4, 1)
    events = []
    monkeypatch.setattr(AFEP_parse, 'initialize_general_figure', lambda rt, key, run: events.append(('init', rt, key, run)) or (fig, axes))
    monkeypatch.setattr(AFEP_parse, 'add_to_general_figure', lambda f, a, args, key, run: events.append(('add', key, run)) or (f, a))
    monkeypatch.setattr(AFEP_parse, 'add_summary_stats', lambda mean, err, a: events.append(('summary', mean, err)) or a)
    output_fig, output_axes = AFEP_parse.do_general_figures_plot(SimpleNamespace(RT_kcal_per_mol=2), {'a': 'first', 'b': 'second'}, 3., .4)
    assert output_fig is fig and output_axes is axes
    assert events == [('init', 2, 'a', 'first'), ('add', 'b', 'second'), ('summary', 3., .4)]


def test_add_summary_stats_sets_title_and_legend():
    """
    Given a general figure containing discrepancy lines and a labeled estimate,
    When summary statistics are added,
    Then the figure displays the aggregate annotation, rounded title and legend.
    """
    _, axes = plt.subplots(4, 1)
    axes[0].plot([0, 1], [0, 1], label='replica')
    axes[2].plot([0, .5, 1], [-.5, 0, .5])
    result = AFEP_parse.add_summary_stats(2.3456, .2, axes)
    assert result is axes
    assert axes[0].get_title() == r'2.346$\pm$0.2 kcal/mol'
    assert axes[0].get_legend().get_texts()[0].get_text() == 'replica'
    assert len(axes[3].texts) == 1


def test_batch_process_combines_replicas_and_window_values(monkeypatch):
    """
    Given two replica directories and deterministic estimator outputs,
    When batch processing is performed,
    Then results contain both replicas, window estimates and the processing affix.
    """
    idx = pd.MultiIndex.from_tuples([(0, 0.), (0, 1.)], names=['time', 'fep-lambda'])
    data = pd.DataFrame([[0., 1.], [-1., 0.]], index=idx, columns=[0., 1.])
    calls = []
    monkeypatch.setattr(processing, 'glob', lambda pattern: [pattern.replace('*', '1')])
    monkeypatch.setattr(processing, 'read_and_process', lambda files, temp, decor, detect: calls.append((files, temp, decor, detect)) or (data, 'processed'))
    class FakeBAR:
        def fit(self, frame):
            return self
    monkeypatch.setattr(processing, 'BAR', FakeBAR)
    monkeypatch.setattr(processing, 'get_BAR', lambda bar: ([0, 1], [.5], [0, 2], [2], [.2], [0, .2]))
    monkeypatch.setattr(processing, 'get_exponential', lambda frame: ([0, 1], [.5], [3], [-2]))
    energies, cumulative, per, affix = processing.batch_process(['/root/a/', '/root/b/'], 1., True, '*.fepout', 300, False)
    assert list(energies) == ['a', 'b']
    assert len(calls) == 2 and calls[0][1:] == (300, True, False)
    np.testing.assert_allclose(cumulative[('a', 'f')], [0, 2])
    np.testing.assert_allclose(cumulative[('b', 'errors')], [0, .2])
    np.testing.assert_allclose(per[('a', 'df')], [2])
    np.testing.assert_allclose(per[('b', 'dG_f')], [3])
    np.testing.assert_allclose(per[('b', 'dG_b')], [-2])
    np.testing.assert_allclose(per.index, [.5])
    assert affix == 'processed'


@pytest.mark.parametrize('make_figures', [False, True])
def test_main_prints_summary_and_optionally_makes_figures(monkeypatch, capsys, make_figures):
    """
    Given parsed AFEP arguments and replica analysis results,
    When the command-line entry point runs,
    Then it prints the summary and creates figures only when requested.
    """
    args = SimpleNamespace(make_figures=make_figures)
    parser = object()
    runs = {'replica': 'data'}
    calls = []
    monkeypatch.setattr(AFEP_parse, 'AFEPArgumentParser', lambda: parser)
    monkeypatch.setattr(AFEP_parse.AFEPArguments, 'from_AFEPArgumentParser', lambda p: args if p is parser else None)
    def process(received_args, colors):
        calls.append(('replicas', received_args, next(colors)))
        return runs
    monkeypatch.setattr(AFEP_parse, 'process_replicas', process)
    monkeypatch.setattr(AFEP_parse, 'get_summary_statistics', lambda received_args, received_runs: ('summary text', [1., 2.], 1.5, .2))
    monkeypatch.setattr(AFEP_parse, 'make_figures', lambda *items: calls.append(('figures', items)))
    monkeypatch.setattr(AFEP_parse.plt, 'show', lambda: calls.append(('show',)))
    AFEP_parse.main()
    assert capsys.readouterr().out.strip() == 'summary text'
    assert calls[0] == ('replicas', args, AFEP_parse.COLORS[0])
    if make_figures:
        assert calls[1:] == [('figures', (args, runs, [1., 2.], 1.5, .2)), ('show',)]
    else:
        assert len(calls) == 1


def test_convergence_plot_errorbars_and_final_band():
    """
    Given forward and backward free-energy estimates with distinct uncertainties,
    When the convergence plot is drawn,
    Then its error bars, final uncertainty band and direction styles represent those values.
    """
    _, ax = plt.subplots()
    plotting.convergence_plot(ax, np.array([1., 2., 4.]), np.array([.1, .2, .5]), np.array([6., 5., 4.]), np.array([.4, .3, .2]), fwd_color='red', bwd_color='blue', fontsize=13)
    for container, y, err in zip(ax.containers, ([1, 2, 4], [6, 5, 4]), ([.1, .2, .5], [.4, .3, .2])):
        segments = container.lines[2][0].get_segments()
        np.testing.assert_allclose([s[0, 1] for s in segments], np.array(y) - err)
        np.testing.assert_allclose([s[1, 1] for s in segments], np.array(y) + err)
    assert ax.lines[0].get_marker() == 'o' and ax.lines[1].get_linestyle() == '--'
    assert ax.lines[0].get_markerfacecolor() == 'white'
    band = ax.collections[0].get_paths()[0].vertices
    assert np.min(band[:, 1]) == pytest.approx(3.5)
    assert np.max(band[:, 1]) == pytest.approx(4.5)
    np.testing.assert_allclose(ax.get_xticks(), [0, .2, .4, .6, .8, 1])
    assert ax.get_xlabel() == 'Fraction of Simulation Time'
    assert ax.xaxis.label.get_fontsize() == 13


def test_kde_hysteresis_density_and_limits(plot_data):
    """
    Given three per-window discrepancies and a specified plotting range,
    When the KDE hysteresis plot is drawn,
    Then the density curve and line data match the discrepancies and range.
    """
    from scipy.stats import gaussian_kde
    _, per = plot_data
    _, (hyst, pdf) = plt.subplots(1, 2)
    plotting.plot_hysteresis((hyst, pdf), per, 'lines', color='green', fontsize=11, pdf_type='KDE', xlim=[-.7, .9], textbox=False)
    np.testing.assert_allclose(hyst.lines[0].get_xdata(), [.15, .45, .8])
    np.testing.assert_allclose(hyst.lines[0].get_ydata(), [.3, .4, -.4])
    assert hyst.lines[0].get_color() == 'green'
    assert hyst.get_ylim() == pytest.approx((-.7, .9))
    grid = np.linspace(-.7, .9, 1000)
    np.testing.assert_allclose(pdf.lines[0].get_ydata(), grid)
    np.testing.assert_allclose(pdf.lines[0].get_xdata(), gaussian_kde([.3, .4, -.4])(grid))
    assert pdf.lines[0].get_color() == 'green'
    assert pdf.get_xlabel() == 'KDE'
    assert not pdf.texts


def test_general_plot_errorbars_and_direction_labels(plot_data):
    """
    Given cumulative and per-window estimates with distinct uncertainties,
    When a general plot with error bars is drawn,
    Then the BAR intervals, exponential series and legend match the input.
    """
    cumulative, per = plot_data
    fig, (cum, each, hyst, pdf) = plotting.plot_general(cumulative, (-2, 9), per, (-4, 6), 2, pdf_type='Histogram', color='orange', label='replica')
    for container, values, errors in [(cum.containers[0], [0, 2, 6, 8], [0, .1, .2, .3]), (each.containers[0], [2, 4, 2], [.1, .2, .3])]:
        segments = container.lines[2][0].get_segments()
        np.testing.assert_allclose([s[0, 1] for s in segments], np.array(values)-errors)
        np.testing.assert_allclose([s[1, 1] for s in segments], np.array(values)+errors)
    assert cum.containers[0].get_label() == 'replica'
    assert each.lines[0].get_color() == 'orange'
    assert each.lines[2].get_linestyle() == '--'
    assert [t.get_text() for t in each.get_legend().get_texts()] == ['BAR', 'forward EXP', 'backward EXP']
    assert len(fig.axes) == 4


@pytest.mark.parametrize('option', ['--temperature', '--max_size'])
def test_parser_rejects_nonnumeric_quantities(option, capsys):
    """
    Given a nonnumeric temperature or maximum file size,
    When the command-line arguments are parsed,
    Then the parser rejects the input and reports the invalid option.
    """
    parser = AFEP_parse.AFEPArgumentParser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(['--replicare', 'Replica*', option, 'not-a-number'])
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


def test_parser_help_describes_all_public_options():
    """
    Given the AFEP command-line parser,
    When its help text is formatted,
    Then it describes the input paths, processing options, and figure flag.
    """
    help_text = AFEP_parse.AFEPArgumentParser().format_help()
    for option in ('--path', '--fepoutre', '--replicare', '--temperature', '--detect_equilibrium', '--fittingMethod', '--max_size', '--make_figures'):
        assert option in help_text
    assert 'equilibrium' in help_text
    assert 'temperature' in help_text.lower() or 'FEP was run' in help_text


def test_fepout_parses_all_energy_fields(tmp_path):
    """
    Given a forward and reverse FEP record with distinct numeric columns,
    When the records are parsed with a filename-derived initial lambda,
    Then each energy, temperature, free energy and lambda field is preserved.
    """
    from safep.fileIO import read_FEPOUT
    path = tmp_path / 'window50.fepout'
    path.write_text('# LAMBDA2 0.75 LAMBDA_IDWS 0.25\nFepEnergy: 10 11 12 13 14 15 16 300 17\nFepE_back: 20 21 22 23 24 25 26 310 27\n')
    result = read_FEPOUT(str(path))
    np.testing.assert_allclose(result.loc[0, ['step', 'Elec_l', 'Elec_ldl', 'vdW_l', 'vdW_ldl', 'dE', 'dE_avg', 'Temp', 'dG', 'FromLambda', 'ToLambda']].astype(float), [10, 11, 12, 13, 14, 15, 16, 300, 17, .5, .75])
    np.testing.assert_allclose(result.loc[1, ['step', 'Elec_l', 'Elec_ldl', 'vdW_l', 'vdW_ldl', 'dE', 'dE_avg', 'Temp', 'dG', 'FromLambda', 'ToLambda']].astype(float), [20, 21, 22, 23, 24, 25, 26, 310, 27, .5, .25])
    np.testing.assert_allclose(result.window, [.625, .375])
    assert result.up.tolist() == [True, False]


def test_aggregate_annotation_uses_all_replica_points():
    """
    Given two discrepancy lines with different values,
    When their aggregate annotation is computed,
    Then the reported mode, mean and standard deviation reflect all points.
    """
    from scipy.stats import gaussian_kde
    _, (source, destination) = plt.subplots(1, 2)
    first = [-.8, -.2, .1]
    second = [.2, .4, .9]
    source.plot([0, .5, 1], first)
    source.plot([0, .5, 1], second)
    AFEP_parse.do_agg_data(source, destination)
    values = np.array(first + second)
    grid = np.linspace(-1, 1, 1000)
    mode = grid[np.argmax(gaussian_kde(values)(grid))]
    annotation = destination.texts[0]
    assert f'{np.round(mode, 2)}' in annotation.get_text()
    assert f'{np.round(values.mean(), 2)}' in annotation.get_text()
    assert f'{np.round(values.std(), 2)}' in annotation.get_text()
    assert annotation.get_transform() == destination.transAxes
    assert annotation.get_verticalalignment() == 'top'


def test_shared_convergence_retains_replica_colors_and_series():
    """
    Given two replicas with different time-convergence traces,
    When a shared convergence figure is generated,
    Then both forward and reverse traces preserve their values and replica colors.
    """
    runs = {'one': SimpleNamespace(forward=np.array([1., 2.]), forward_error=np.array([.1, .2]), backward=np.array([4., 3.]), backward_error=np.array([.3, .4]), color='red'), 'two': SimpleNamespace(forward=np.array([5., 6.]), forward_error=np.array([.3, .4]), backward=np.array([8., 7.]), backward_error=np.array([.5, .6]), color='blue')}
    _, ax = AFEP_parse.do_shared_convergence_plot(SimpleNamespace(RT_kcal_per_mol=.5), runs, [-1, 4])
    series = [line for line in ax.lines if len(line.get_ydata()) == 2 and len(line.get_xdata()) == 2 and list(line.get_xdata()) == [.1, .6]]
    assert len(series) == 4
    for line, expected, color in zip(series, [[.5, 1], [2, 1.5], [2.5, 3], [4, 3.5]], ['red', 'red', 'blue', 'blue']):
        np.testing.assert_allclose(line.get_ydata(), expected)
        assert line.get_color() == color
    assert ax.get_ylim() == pytest.approx((-2, 5))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Forward Time Sampling', 'Backward Time Sampling']
