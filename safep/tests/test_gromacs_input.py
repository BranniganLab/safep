"""Unit tests for free-energy input selection."""

from pathlib import Path

import pytest
import pandas as pd

from safep.AFEP_parse import AFEPArgumentParser, AFEPArguments, get_summary_statistics
from safep.gromacs_input import (
    GromacsData,
    GromacsRun,
    detect_input_format,
    estimate_exponential_multistate,
    estimate_gromacs_data,
    estimate_ti_multistate,
    is_gromacs_analysis_output,
    load_gromacs_data,
    preprocess_gromacs_data,
    read_xvg_metadata,
    validate_gromacs_state_coverage,
)


def test_detect_input_format_identifies_gromacs_and_namd(tmp_path):
    xvg = tmp_path / "dhdl.xvg"
    xvg.write_text("@ title \"dH/dl\"\n0 1\n", encoding="utf-8")
    fepout = tmp_path / "window.fepout"
    fepout.write_text("# NEW FEP WINDOW\n", encoding="utf-8")

    assert detect_input_format([xvg]) == "gromacs"
    assert detect_input_format([fepout]) == "namd"
    with pytest.raises(ValueError, match="Mixed NAMD and GROMACS"):
        detect_input_format([xvg, fepout])


def test_detect_input_format_rejects_missing_or_unknown_files(tmp_path):
    with pytest.raises(ValueError, match="No free-energy"):
        detect_input_format([])
    with pytest.raises(FileNotFoundError, match="missing.xvg"):
        detect_input_format([tmp_path / "missing.xvg"])
    unknown = tmp_path / "notes.txt"
    unknown.write_text("not free-energy data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        detect_input_format([unknown])


def test_load_gromacs_data_preserves_available_data_types(tmp_path, monkeypatch):
    import sys
    import types

    xvg = tmp_path / "dhdl.xvg"
    xvg.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 300 (K)"\n0 1\n', encoding="utf-8"
    )
    gradients = pd.DataFrame({"fep": [1.0]})
    energies = pd.DataFrame({0.0: [0.0], 1.0: [1.0]})
    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=lambda path, T, filter: gradients,
        extract_u_nk=lambda path, T, filter: energies,
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    result = load_gromacs_data([xvg], 300.0)
    pd.testing.assert_frame_equal(result.dhdl, gradients)
    pd.testing.assert_frame_equal(result.u_nk, energies)
    assert result.temperature == 300.0


def test_load_gromacs_data_rejects_invalid_temperature(tmp_path):
    xvg = tmp_path / "dhdl.xvg"
    xvg.write_text("@ title \"dH/dl\"\n0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positive Kelvin"):
        load_gromacs_data([xvg], 0.0)


def test_load_gromacs_data_reports_malformed_file_path(tmp_path, monkeypatch):
    import sys
    import types

    xvg = tmp_path / "bad_dhdl.xvg"
    xvg.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 300 (K)"\n0 1\n', encoding="utf-8"
    )

    def reject(*args, **kwargs):
        raise ValueError("missing legend")

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=reject, extract_u_nk=reject
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    with pytest.raises(ValueError, match="bad_dhdl.xvg: missing legend"):
        load_gromacs_data([xvg], 300.0)


def test_load_gromacs_data_uses_header_temperature_and_state_order(
    tmp_path, monkeypatch
):
    import sys
    import types

    first = tmp_path / "later_name.xvg"
    second = tmp_path / "earlier_name.xvg"
    first.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 298 (K) state 0: (vdw-lambda) = (0.0000)"\n'
        '0 1\n', encoding="utf-8"
    )
    second.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 298 (K) state 1: (vdw-lambda) = (0.0500)"\n'
        '0 1\n', encoding="utf-8"
    )
    seen = []

    def derivatives(path, T, filter):
        seen.append(Path(path).name)
        return pd.DataFrame({"vdw": [1.0]})

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=derivatives,
        extract_u_nk=lambda path, T, filter: pd.DataFrame(),
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    result = load_gromacs_data([second, first])
    assert result.temperature == 298.0
    assert result.state_order == ((0.0,), (0.05,))
    assert seen == ["later_name.xvg", "earlier_name.xvg"]


def test_load_gromacs_data_orders_scalar_energy_columns(tmp_path, monkeypatch):
    import sys
    import types

    files = []
    for index, state in enumerate((0.0, 0.5, 0.25)):
        path = tmp_path / f"md{index}.xvg"
        path.write_text(
            '@ yaxis label "dH/dl (kJ/mol)"\n'
            f'@ subtitle "T = 298 (K) state {index}: '
            f'(vdw-lambda) = ({state:.4f})"\n0 1\n',
            encoding="utf-8",
        )
        files.append(path)

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=lambda path, T, filter: pd.DataFrame(),
        extract_u_nk=lambda path, T, filter: pd.DataFrame(
            {0.0: [0.0], 0.25: [1.0], 0.5: [2.0]}
        ),
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    result = load_gromacs_data(files[::-1])
    assert result.u_nk.columns.tolist() == [0.0, 0.5, 0.25]


def test_load_gromacs_data_accepts_tuple_columns_in_plain_index(
    tmp_path, monkeypatch
):
    import sys
    import types

    files = []
    states = ((0.0, 0.0), (0.5, 0.0))
    for index, state in enumerate(states):
        path = tmp_path / f"md{index}.xvg"
        path.write_text(
            '@ yaxis label "dH/dl (kJ/mol)"\n'
            f'@ subtitle "T = 298 (K) state {index}: '
            f'(coul-lambda, vdw-lambda) = ({state[0]:.4f}, {state[1]:.4f})"\n'
            '0 1\n',
            encoding="utf-8",
        )
        files.append(path)

    def energies(path, T, filter):
        frame = pd.DataFrame({state: [float(index)] for index, state in enumerate(states)})
        frame.columns = pd.Index(frame.columns, dtype=object)
        return frame

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=lambda path, T, filter: pd.DataFrame(),
        extract_u_nk=energies,
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    result = load_gromacs_data(files)
    assert result.u_nk.columns.tolist() == list(states)


def test_load_gromacs_data_filters_incomplete_rows(tmp_path, monkeypatch):
    import sys
    import types

    xvg = tmp_path / "md0.xvg"
    xvg.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 298 (K)"\n'
        '0.0 1.0\n0.2 1.', encoding="utf-8"
    )
    filters = []

    def extract(path, temperature, filter):
        filters.append(filter)
        return pd.DataFrame({"vdw": [1.0]})

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_parsing = types.ModuleType("alchemlyb.parsing")
    fake_parsing.gmx = types.SimpleNamespace(
        extract_dHdl=extract,
        extract_u_nk=lambda path, temperature, filter: (
            filters.append(filter) or pd.DataFrame()
        ),
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.parsing", fake_parsing)

    load_gromacs_data([xvg])
    assert filters == [True, True]


def test_read_xvg_metadata_parses_temperature_state_and_units(tmp_path):
    xvg = tmp_path / "md0.xvg"
    xvg.write_text(
        '@ yaxis label "dH/dl (kJ/mol)"\n'
        '@ subtitle "T = 298 (K) state 2: (vdw-lambda) = (0.0500)"\n'
        '0.0 1.0\n',
        encoding="utf-8",
    )
    metadata = read_xvg_metadata(xvg)
    assert metadata.temperature == 298.0
    assert metadata.state_index == 2
    assert metadata.state == (0.05,)
    assert metadata.units == "kJ/mol"


def test_read_xvg_metadata_rejects_missing_units(tmp_path):
    xvg = tmp_path / "bad.xvg"
    xvg.write_text('@ subtitle "T = 298 (K)"\n0.0 1.0\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing XVG energy units"):
        read_xvg_metadata(xvg)


def test_is_gromacs_analysis_output_distinguishes_bar_from_windows(tmp_path):
    analysis = tmp_path / "bar.xvg"
    analysis.write_text(
        '# Command line:\n@ title "Free energy differences"\n0 1 0.1\n',
        encoding="utf-8",
    )
    window = tmp_path / "md0.xvg"
    window.write_text(
        '# Command line: gmx mdrun -deffnm md0\n'
        '@ title "dH/dl and Delta H"\n0 1\n', encoding="utf-8"
    )
    assert is_gromacs_analysis_output(analysis)
    assert not is_gromacs_analysis_output(window)


def test_afep_parser_exposes_gromacs_glob_and_explicit_temperature():
    parser = AFEPArgumentParser()
    assert parser.get_default("gromacsre") == "*.xvg"
    assert parser.get_default("fepoutre") == "*.fep*"
    assert parser.get_default("temperature") is None


def test_afep_arguments_preserve_namd_default_and_track_temperature(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["safep", "--replicare", ""])
    implicit = AFEPArguments.from_AFEPArgumentParser(AFEPArgumentParser())
    assert implicit.temperature == 303.15
    assert implicit.temperature_explicit is False
    assert implicit.gromacs_pattern == "*.xvg"

    monkeypatch.setattr(
        sys, "argv", ["safep", "--replicare", "", "--temperature", "310"]
    )
    explicit = AFEPArguments.from_AFEPArgumentParser(AFEPArgumentParser())
    assert explicit.temperature == 310.0
    assert explicit.temperature_explicit is True


def test_estimate_exponential_multistate_uses_each_sampled_state():
    states = [(0.0, 0.0), (0.0, 1.0)]
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    columns = pd.MultiIndex.from_tuples(states)
    u_nk = pd.DataFrame(
        [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        index=index,
        columns=columns,
    )
    result = estimate_exponential_multistate(u_nk, states)
    assert result["forward"].iloc[0] == pytest.approx(1.0)
    assert result["backward"].iloc[0] == pytest.approx(1.0)


def test_estimate_gromacs_data_routes_both_data_types(monkeypatch):
    import sys
    import types

    states = [(0.0, 0.0), (0.0, 1.0)]
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    u_nk = pd.DataFrame(
        [[0.0, 1.0]] * 4,
        index=index,
        columns=pd.MultiIndex.from_tuples(states),
    )
    dhdl = pd.DataFrame({"vdw": [1.0] * 4}, index=index)

    class FakeEstimator:
        states_ = states
        delta_f_ = pd.DataFrame([[0.0, 1.0], [-1.0, 0.0]])
        d_delta_f_ = pd.DataFrame([[0.0, 0.1], [0.1, 0.0]])

        def fit(self, data):
            return self

    fake_estimators = types.ModuleType("alchemlyb.estimators")
    fake_estimators.BAR = FakeEstimator
    fake_estimators.TI = FakeEstimator
    monkeypatch.setitem(sys.modules, "alchemlyb.estimators", fake_estimators)

    result = estimate_gromacs_data(GromacsData(dhdl, u_nk, 300.0))
    assert result.estimates["BAR"] == (1.0, 0.1)
    assert result.estimates["TI"] == (1.0, 0.1)
    assert result.estimates["EXP_forward"][0] == pytest.approx(1.0)
    assert result.estimates["EXP_backward"][0] == pytest.approx(1.0)


def test_estimate_gromacs_data_combines_neighbor_bar_errors(monkeypatch):
    import sys
    import types

    states = [0.0, 0.5, 1.0]
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5),
         (0.0, 1.0), (1.0, 1.0)],
        names=["time", "fep-lambda"],
    )
    u_nk = pd.DataFrame(
        [[0.0, 1.0, 2.0]] * 6, index=index, columns=states
    )

    class FakeBAR:
        states_ = states
        delta_f_ = pd.DataFrame(
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]]
        )
        d_delta_f_ = pd.DataFrame(
            [[0.0, 0.3, float("nan")],
             [0.3, 0.0, 0.4],
             [float("nan"), 0.4, 0.0]]
        )

        def fit(self, data):
            return self

    fake_estimators = types.ModuleType("alchemlyb.estimators")
    fake_estimators.BAR = FakeBAR
    fake_estimators.TI = FakeBAR
    monkeypatch.setitem(sys.modules, "alchemlyb.estimators", fake_estimators)

    result = estimate_gromacs_data(GromacsData(None, u_nk, 300.0))
    assert result.estimates["BAR"] == pytest.approx((2.0, 0.5))


def test_estimate_gromacs_data_rejects_nonfinite_uncertainty(monkeypatch):
    import sys
    import types

    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
        names=["time", "fep-lambda"],
    )
    u_nk = pd.DataFrame([[0.0, 1.0]] * 4, index=index, columns=[0.0, 1.0])

    class FakeBAR:
        states_ = [0.0, 1.0]
        delta_f_ = pd.DataFrame([[0.0, 1.0], [-1.0, 0.0]])
        d_delta_f_ = pd.DataFrame(
            [[0.0, float("nan")], [float("nan"), 0.0]]
        )

        def fit(self, data):
            return self

    fake_estimators = types.ModuleType("alchemlyb.estimators")
    fake_estimators.BAR = FakeBAR
    fake_estimators.TI = FakeBAR
    monkeypatch.setitem(sys.modules, "alchemlyb.estimators", fake_estimators)

    with pytest.raises(ValueError, match="non-finite estimate or uncertainty"):
        estimate_gromacs_data(GromacsData(None, u_nk, 300.0))


def test_validate_gromacs_state_coverage_rejects_missing_window():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5)],
        names=["time", "fep-lambda"],
    )
    u_nk = pd.DataFrame(
        [[0.0, 1.0, 2.0]] * 4,
        index=index,
        columns=[0.0, 0.5, 1.0],
    )
    with pytest.raises(ValueError, match="missing samples for \\{1.0\\}"):
        validate_gromacs_state_coverage(GromacsData(None, u_nk, 300.0))


def test_validate_gromacs_state_coverage_accepts_multicomponent_states():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    columns = pd.MultiIndex.from_tuples([(0.0, 0.0), (0.0, 1.0)])
    u_nk = pd.DataFrame([[0.0, 1.0]] * 4, index=index, columns=columns)
    dhdl = pd.DataFrame({"vdw": [1.0] * 4}, index=index)
    validate_gromacs_state_coverage(GromacsData(dhdl, u_nk, 300.0))


def test_estimate_ti_multistate_preserves_nonmonotonic_path():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 0.0),
         (0.0, 0.5), (1.0, 0.5),
         (0.0, 0.25), (1.0, 0.25)],
        names=["time", "vdw-lambda"],
    )
    dhdl = pd.DataFrame({"vdw": [1.0, 3.0, 3.0, 5.0, 5.0, 7.0]}, index=index)
    value, error = estimate_ti_multistate(
        dhdl, ((0.0,), (0.5,), (0.25,))
    )
    assert value == pytest.approx(0.25)
    assert error == pytest.approx((0.09375) ** 0.5)


def test_estimate_ti_multistate_integrates_each_lambda_component():
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
         (0.0, 1.0, 1.0), (1.0, 1.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    dhdl = pd.DataFrame(
        {"coul": [2.0] * 6, "vdw": [3.0] * 6}, index=index
    )
    value, error = estimate_ti_multistate(
        dhdl, ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    )
    assert value == pytest.approx(5.0)
    assert error == pytest.approx(0.0)


def test_estimate_gromacs_data_uses_header_state_order(monkeypatch):
    import sys
    import types

    path = ((0.0,), (0.5,), (0.25,))
    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0), (1.0, 0.0),
         (0.0, 0.5), (1.0, 0.5),
         (0.0, 0.25), (1.0, 0.25)],
        names=["time", "vdw-lambda"],
    )
    dhdl = pd.DataFrame({"vdw": [1.0, 3.0, 3.0, 5.0, 5.0, 7.0]}, index=index)
    u_nk = pd.DataFrame(
        {0.0: [0.0] * 6, 0.25: [1.0] * 6, 0.5: [2.0] * 6}, index=index
    )
    seen = []

    class FakeBAR:
        delta_f_ = pd.DataFrame(
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]]
        )
        d_delta_f_ = pd.DataFrame(
            [[0.0, 0.1, float("nan")],
             [0.1, 0.0, 0.1],
             [float("nan"), 0.1, 0.0]]
        )

        def fit(self, frame):
            self.states_ = frame.columns.tolist()
            seen.extend(self.states_)
            return self

    fake_estimators = types.ModuleType("alchemlyb.estimators")
    fake_estimators.BAR = FakeBAR
    fake_estimators.TI = FakeBAR
    monkeypatch.setitem(sys.modules, "alchemlyb.estimators", fake_estimators)

    result = estimate_gromacs_data(GromacsData(dhdl, u_nk, 298.0, path))
    assert seen == [0.0, 0.5, 0.25]
    assert result.estimates["TI"][0] == pytest.approx(0.25)


def test_process_replicas_routes_gromacs_before_namd_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safep import fepruns

    (tmp_path / "dhdl.xvg").write_text("@ title \"dH/dl\"\n0 1\n", encoding="utf-8")
    (tmp_path / "decorrelated.csv").write_text("stale NAMD cache", encoding="utf-8")
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["."], filename_pattern="*.fep*",
        gromacs_pattern="*.xvg", temperature=300.0, temperature_explicit=True,
        detect_equilibrium=False,
    )
    monkeypatch.setattr(fepruns, "load_gromacs_data", lambda files, T: "parsed")
    monkeypatch.setattr(
        fepruns, "preprocess_gromacs_data", lambda data, flag: data
    )
    monkeypatch.setattr(
        fepruns, "estimate_gromacs_data", lambda data, color: (data, color)
    )
    assert fepruns.process_replicas(args, iter(["blue"])) == {".": ("parsed", "blue")}


def test_process_replicas_rejects_mixed_engine_replicas(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safep import fepruns

    gromacs_replica = tmp_path / "Replica1"
    namd_replica = tmp_path / "Replica2"
    gromacs_replica.mkdir()
    namd_replica.mkdir()
    (gromacs_replica / "dhdl.xvg").write_text("@ title \"dH/dl\"\n0 1\n")
    (namd_replica / "window.fepout").write_text("# FEP\n")
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["Replica1", "Replica2"],
        filename_pattern="*.fep*", gromacs_pattern="*.xvg",
        temperature=300.0, temperature_explicit=True,
        detect_equilibrium=False,
    )
    monkeypatch.setattr(fepruns, "load_gromacs_data", lambda files, T: "parsed")
    monkeypatch.setattr(
        fepruns, "preprocess_gromacs_data", lambda data, flag: data
    )
    monkeypatch.setattr(
        fepruns, "estimate_gromacs_data", lambda data, color: (data, color)
    )
    with pytest.raises(ValueError, match="Cannot aggregate NAMD and GROMACS"):
        fepruns.process_replicas(args, iter(["blue"]))


def test_process_replicas_skips_bar_xvg_outputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safep import fepruns

    (tmp_path / "md0.xvg").write_text(
        '# Command line: gmx mdrun -deffnm md0\n@ title "dH/dl"\n0 1\n'
    )
    (tmp_path / "bar.xvg").write_text(
        '# Command line: gmx bar -f md0.xvg\n@ title "Free energy differences"\n0 1\n'
    )
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["."], filename_pattern="*.fep*",
        gromacs_pattern="*.xvg", temperature=298.0,
        temperature_explicit=True, detect_equilibrium=False,
    )
    seen = []
    monkeypatch.setattr(
        fepruns, "load_gromacs_data",
        lambda files, T: seen.extend(files) or "parsed",
    )
    monkeypatch.setattr(fepruns, "preprocess_gromacs_data", lambda data, flag: data)
    monkeypatch.setattr(
        fepruns, "estimate_gromacs_data", lambda data, color: (data, color)
    )
    result = fepruns.process_replicas(args, iter(["blue"]))
    assert result == {".": ("parsed", "blue")}
    assert [path.name for path in seen] == ["md0.xvg"]


def test_process_replicas_uses_xvg_header_temperature_when_flag_omitted(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from safep import fepruns

    (tmp_path / "md0.xvg").write_text(
        '# Command line: gmx mdrun -deffnm md0\n@ title "dH/dl"\n0 1\n'
    )
    args = SimpleNamespace(
        dataroot=tmp_path, replicas=["."], filename_pattern="*.fep*",
        gromacs_pattern="*.xvg", temperature=303.15,
        temperature_explicit=False, detect_equilibrium=False,
    )
    seen = []
    monkeypatch.setattr(
        fepruns, "load_gromacs_data", lambda files, T: seen.append(T) or "parsed"
    )
    monkeypatch.setattr(fepruns, "preprocess_gromacs_data", lambda data, flag: data)
    monkeypatch.setattr(
        fepruns, "estimate_gromacs_data", lambda data, color: (data, color)
    )
    fepruns.process_replicas(args, iter(["blue"]))
    assert seen == [None]


def test_summary_statistics_reports_gromacs_ti_units():
    from types import SimpleNamespace

    run = GromacsRun(
        data=GromacsData(None, None, 300.0),
        estimates={"TI": (1.0, 0.1)},
        exp_windows=None,
    )
    args = SimpleNamespace(RT_kcal_per_mol=1.0)
    summary, values, mean, sterr = get_summary_statistics(args, {"Replica1": run})
    assert "TI ΔG = 0.596±0.06 kcal/mol" in summary
    assert values == [pytest.approx(0.596)]
    assert mean == pytest.approx(0.596)


def test_summary_statistics_keeps_small_gromacs_uncertainty():
    from types import SimpleNamespace

    run = GromacsRun(
        data=GromacsData(None, None, 298.0),
        estimates={"BAR": (59.17, 0.05477)},
        exp_windows=None,
    )
    summary, _, _, _ = get_summary_statistics(
        SimpleNamespace(RT_kcal_per_mol=1.0), {"Replica1": run}
    )
    assert "±0.032 kcal/mol" in summary


def test_preprocess_gromacs_data_groups_full_lambda_tuples(monkeypatch):
    import sys
    import types

    index = pd.MultiIndex.from_tuples(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)],
        names=["time", "coul-lambda", "vdw-lambda"],
    )
    dhdl = pd.DataFrame({"vdw": [1.0] * 4}, index=index)
    u_nk = pd.DataFrame({0.0: [0.0] * 4}, index=index)
    seen = []

    def record_dhdl(group, remove_burnin):
        seen.append(("dhdl", tuple(group.index[0][1:])))
        return group

    def record_u_nk(group, method, remove_burnin):
        seen.append(("u_nk", tuple(group.index[0][1:])))
        return group

    fake_alchemlyb = types.ModuleType("alchemlyb")
    fake_alchemlyb.concat = pd.concat
    fake_preprocessing = types.ModuleType("alchemlyb.preprocessing")
    fake_preprocessing.subsampling = types.SimpleNamespace(
        decorrelate_dhdl=record_dhdl,
        decorrelate_u_nk=record_u_nk,
    )
    monkeypatch.setitem(sys.modules, "alchemlyb", fake_alchemlyb)
    monkeypatch.setitem(sys.modules, "alchemlyb.preprocessing", fake_preprocessing)

    result = preprocess_gromacs_data(GromacsData(dhdl, u_nk, 300.0), True)
    assert result.dhdl.shape == dhdl.shape
    assert result.u_nk.shape == u_nk.shape
    assert seen == [
        ("dhdl", (0.0, 0.0)), ("dhdl", (0.0, 1.0)),
        ("u_nk", (0.0, 0.0)), ("u_nk", (0.0, 1.0)),
    ]
