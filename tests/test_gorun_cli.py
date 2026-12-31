# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.gorun.gorun (CLI argument handling)."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import create_autospec, patch

import pytest

import matrifflow.gorun.gorun as gorun
from matrifflow.gorun.adapters.base import SoftwareAdapter


def _run_gorun_and_capture_args(args: list[str] | argparse.Namespace) -> argparse.Namespace:
    """Run one job up to the submission pipeline and return its arguments."""
    # Capture the namespace without preparing files or submitting a job.
    with patch.object(gorun, 'dispatch_run', autospec = True, return_value = 0) as dispatch:
        assert gorun.run(args) == 0
    dispatch.assert_called_once()
    return dispatch.call_args.args[0]


## Command-line arguments


def test_parse_args_detects_vasp_subcommand() -> None:
    """The vasp subcommand sets software and its flag defaults."""
    ns = _run_gorun_and_capture_args(["vasp"])
    assert ns.software == "vasp"
    assert ns.vasp == "ncl"
    assert ns.number_of_nodes is None
    assert ns.time_limit is None


def test_parse_args_detects_mace_finetune_subcommand() -> None:
    """The mace-finetune subcommand is detected and SUPPRESS defaults absent."""
    # Parsing defaults should not require the MACE constructor to read or write INCAR.toml.
    with patch.object(gorun, 'MaceMultiheadFinetuneAdapter', autospec = True):
        ns = _run_gorun_and_capture_args(['mace-finetune'])
    assert ns.software == "mace-finetune"
    assert ns.time_limit is None
    assert not hasattr(ns, "model_path")


def test_parse_args_plain_gorun_falls_back_to_vasp() -> None:
    """A bare invocation is treated as ``gorun vasp`` for backward compat."""
    ns = _run_gorun_and_capture_args([])
    assert ns.software == "vasp"


def test_parse_args_plain_flags_route_to_vasp() -> None:
    """Nodes/time flags without a subcommand parse as vasp args."""
    ns = _run_gorun_and_capture_args(["--nodes", "2", "--time-limit", "01:00:00"])
    assert ns.software == "vasp"
    assert ns.number_of_nodes == "2"
    assert ns.time_limit == "01:00:00"


def test_parse_args_plain_positionals_rejected() -> None:
    """Positional nodes/time are no longer accepted (breaking change)."""
    # Never submit a job if the parser unexpectedly accepts positional arguments.
    with patch.object(gorun, 'dispatch_run', autospec = True), pytest.raises(SystemExit) as exc:
        gorun.main(["2", "01:00:00"])
    assert exc.value.code == 2


def test_parse_args_vasp_nodes_time_flags() -> None:
    """The vasp subcommand accepts --nodes and --time-limit as flags."""
    ns = _run_gorun_and_capture_args(["vasp", "--nodes", "4", "--time-limit", "48:00:00"])
    assert ns.number_of_nodes == "4"
    assert ns.time_limit == "48:00:00"


def test_parse_args_time_limit_human_readable() -> None:
    """--time-limit accepts 1h/1d/30m/1h30m and normalizes to HH:MM:SS."""
    assert _run_gorun_and_capture_args(["vasp", "--time-limit", "1h"]).time_limit == "01:00:00"
    assert _run_gorun_and_capture_args(["vasp", "--time-limit", "1d"]).time_limit == "24:00:00"
    assert _run_gorun_and_capture_args(["vasp", "--time-limit", "30m"]).time_limit == "00:30:00"
    assert _run_gorun_and_capture_args(["vasp", "--time-limit", "1h30m"]).time_limit == "01:30:00"


def test_parse_args_time_limit_human_readable_fractional() -> None:
    """Fractional units accumulate and round to whole seconds."""
    assert _run_gorun_and_capture_args(["vasp", "--time-limit", "1.5h"]).time_limit == "01:30:00"


def test_parse_args_time_alias() -> None:
    """--time is an alias for --time-limit."""
    assert _run_gorun_and_capture_args(["vasp", "--time", "2h"]).time_limit == "02:00:00"


def test_parse_args_time_limit_invalid_human_readable() -> None:
    """A malformed duration containing unit letters is rejected at parse time."""
    # Never submit a job if the parser unexpectedly accepts the malformed duration.
    with patch.object(gorun, 'dispatch_run', autospec = True), pytest.raises(SystemExit) as exc:
        gorun.main(["vasp", "--time-limit", "1h30"])
    assert exc.value.code == 2


def test_parse_args_help_without_subcommand_shows_top_level() -> None:
    """``--help`` without a subcommand exits 0 instead of vasp help."""
    # Keep a regression in help handling from launching a default VASP job.
    with patch.object(gorun, 'dispatch_run', autospec = True), pytest.raises(SystemExit) as exc:
        gorun.main(["--help"])
    assert exc.value.code == 0


def test_parse_args_vasp_incar_flag() -> None:
    """The vasp --incar flag captures KEY:VAL items verbatim."""
    ns = _run_gorun_and_capture_args(["vasp", "--incar", "ALGO:Normal", "NELM:200"])
    assert ns.incar == ["ALGO:Normal", "NELM:200"]


@pytest.fixture
def job_dirs(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> tuple[Path, Path]:
    """Enter a temporary directory containing two job directories."""
    monkeypatch.chdir(tmp_path)
    first, second = tmp_path / 'a', tmp_path / 'b'
    first.mkdir()
    second.mkdir()
    return first.resolve(), second.resolve()


def test_parse_args_dir_nargs_plus(job_dirs: tuple[Path, Path]) -> None:
    """--dir collects one or more directories from a single flag."""
    first, second = job_dirs
    # Count dispatches without running jobs in the empty test directories.
    with patch.object(gorun, 'dispatch_run', autospec = True, return_value = 0) as dispatch:
        assert gorun.main(['vasp', '--dir', first.name, second.name]) == 0
    assert dispatch.call_count == 2
    ns = dispatch.call_args.args[0]
    assert ns.dir == ["a", "b"]


def test_parse_args_dir_default_none() -> None:
    """--dir defaults to None when not provided."""
    ns = _run_gorun_and_capture_args(["vasp"])
    assert ns.dir is None


def test_parse_args_debug_flag() -> None:
    """--debug is accepted and defaults to False."""
    assert _run_gorun_and_capture_args(["vasp"]).debug is False
    assert _run_gorun_and_capture_args(["vasp", "--debug"]).debug is True


def test_parse_args_example_config_stdout_default() -> None:
    """--example-config without a path defaults to stdout ('-')."""
    ns = gorun._parse_args(["--example-config"])
    assert ns.example_config == "-"
    assert ns.software is None


def test_parse_args_example_config_path() -> None:
    """--example-config PATH captures the destination path."""
    ns = gorun._parse_args(["--example-config", "out.toml"])
    assert ns.example_config == "out.toml"


## Example configuration


def test_write_example_config_stdout(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """Writing to '-' emits the bundled content to stdout verbatim."""
    monkeypatch.setattr(gorun, "read_example_config", lambda: "[cluster.names]\n")
    assert gorun.main(['--example-config', '-']) == 0
    assert capsys.readouterr().out == "[cluster.names]\n"


def test_write_example_config_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Writing to a path stores the bundled content in that file."""
    monkeypatch.setattr(gorun, "read_example_config", lambda: "[cluster.names]\n")
    dest = tmp_path / "gorun.toml"
    assert gorun.main(['--example-config', str(dest)]) == 0
    assert dest.read_text() == "[cluster.names]\n"


## VASP options


def test_make_vasp_adapter_incar_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """--incar KEY:VAL pairs are parsed into an incar_mods dict."""
    # Record the constructor arguments to check exactly which overrides the CLI passes.
    adapter = create_autospec(gorun.VaspAdapter, return_value="adapter")
    monkeypatch.setattr(gorun, "VaspAdapter", adapter)
    _run_gorun_and_capture_args(["vasp", "--incar", "ALGO:Normal", "NELM:200"])
    adapter.assert_called_once()
    assert adapter.call_args.kwargs["incar_mods"] == {"ALGO": "Normal", "NELM": "200"}


def test_make_vasp_adapter_legacy_keep_flags() -> None:
    """--keep-potcar / --keep-poscar map to the --keep list."""
    ns = _run_gorun_and_capture_args(["vasp", "--keep-potcar", "--keep-poscar"])
    assert set(ns.keep) == {"POTCAR", "POSCAR"}


def test_make_vasp_adapter_keep_merges_with_legacy() -> None:
    """An explicit --keep coexists with the legacy keep flags."""
    ns = _run_gorun_and_capture_args(["vasp", "--keep", "WAVECAR", "--keep-potcar"])
    assert set(ns.keep) == {"WAVECAR", "POTCAR"}


def test_make_vasp_adapter_invalid_incar_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A --incar item without a colon exits with code 1."""
    # Only the CLI should raise SystemExit. If it accepts the input, do not submit a job.
    monkeypatch.setattr(gorun, "VaspAdapter", create_autospec(gorun.VaspAdapter, return_value="adapter"))
    with patch.object(gorun, 'dispatch_run', autospec = True), pytest.raises(SystemExit) as exc:
        gorun.main(['vasp', '--debug', '--incar', 'NO_COLON'])
    assert exc.value.code == 1


## MACE options


def test_make_mace_adapter_section_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """SECTION.KEY:VAL routes to a section; bare KEY:VAL routes to None."""
    # Inspect section routing before the MACE constructor merges overrides into INCAR.toml.
    adapter = create_autospec(gorun.MaceMultiheadFinetuneAdapter, return_value="adapter")
    monkeypatch.setattr(gorun, "MaceMultiheadFinetuneAdapter", adapter)
    _run_gorun_and_capture_args(
        ["mace-finetune", "--incar", "run_train.lr:0.001", "batch_size:12"]
    )
    adapter.assert_called_once()
    assert adapter.call_args.kwargs["incar_overrides"] == {
        "run_train": {"lr": "0.001"},
        None: {"batch_size": "12"},
    }


def test_make_mace_adapter_invalid_incar_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mace --incar item without a colon exits with code 1."""
    # If validation misses the error, do not let MACE modify INCAR.toml or submit a job.
    monkeypatch.setattr(
        gorun, "MaceMultiheadFinetuneAdapter",
        create_autospec(gorun.MaceMultiheadFinetuneAdapter, return_value="adapter"),
    )
    with patch.object(gorun, 'dispatch_run', autospec = True), pytest.raises(SystemExit) as exc:
        gorun.main(['mace-finetune', '--debug', '--incar', 'NO_COLON'])
    assert exc.value.code == 1


## Namespace defaults


def test_fill_namespace_defaults_vasp_when_absent() -> None:
    """Fill missing VASP defaults without overwriting the caller's mark flag."""
    ns = argparse.Namespace(mark=True)
    _run_gorun_and_capture_args(ns)
    assert ns.software == "vasp"
    assert ns.mark is True
    assert hasattr(ns, "vasp")


def test_fill_namespace_defaults_unknown_software_falls_back_to_vasp() -> None:
    """An unknown software value is coerced to vasp."""
    ns = argparse.Namespace(software="bogus")
    _run_gorun_and_capture_args(ns)
    assert ns.software == "vasp"


def test_fill_namespace_defaults_respects_gpu_software() -> None:
    """A gpu namespace keeps its subcommand and gains gpu defaults."""
    ns = argparse.Namespace(software="gpu")
    _run_gorun_and_capture_args(ns)
    assert ns.software == "gpu"
    assert ns.time_limit is None
    assert hasattr(ns, "script_name")


def test_fill_namespace_defaults_maps_kpoints_placeholder() -> None:
    """maps gets an empty kpoints placeholder so the subcommand parses."""
    ns = argparse.Namespace(software="maps")
    _run_gorun_and_capture_args(ns)
    assert ns.kpoints == ""


def test_fill_namespace_defaults_atat_local_kpoints_placeholder() -> None:
    """atat-local gets an empty kpoints placeholder."""
    ns = argparse.Namespace(software="atat-local")
    _run_gorun_and_capture_args(ns)
    assert ns.kpoints == ""


## Directory dispatch


def _run_directories(
        ns: argparse.Namespace,
        *,
        fail_first: bool=False) -> tuple[int, list[tuple[argparse.Namespace, Path]]]:
    """Return the status and ordered pipeline arguments and working directories.

    Args:
        fail_first: Raise ValueError after recording the first job.
    """
    calls: list[tuple[argparse.Namespace, Path]] = []

    def record(args: argparse.Namespace, adapter: SoftwareAdapter) -> int:
        """Optionally fail the first job after recording its arguments and path."""
        calls.append((args, Path.cwd()))
        if fail_first and len(calls) == 1:
            raise ValueError('boom')
        return 0

    with patch.object(gorun, 'dispatch_run', autospec = True, side_effect = record):
        return gorun.run(ns), calls


def test_dispatch_namespace_multiple_dirs(job_dirs: tuple[Path, Path]) -> None:
    """--dir dispatches once per directory, resolving relative paths."""
    ns = argparse.Namespace(software = 'vasp', dir = ['a', 'b'])
    status, calls = _run_directories(ns)
    assert status == 0
    assert calls == [(ns, job_dirs[0]), (ns, job_dirs[1])]


def test_dispatch_namespace_missing_dir_skips(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> None:
    """A non-existent --dir is skipped with a warning, not an error."""
    monkeypatch.chdir(tmp_path)
    ns = argparse.Namespace(software = 'vasp', dir = ['missing'])
    status, calls = _run_directories(ns)
    assert status == 0
    assert calls == []


def test_dispatch_namespace_continues_on_error(job_dirs: tuple[Path, Path]) -> None:
    """A failed job sets a nonzero status without stopping the loop."""
    ns = argparse.Namespace(software = 'vasp', dir = ['a', 'b'])
    status, calls = _run_directories(ns, fail_first = True)
    assert status == 1
    assert calls == [(ns, job_dirs[0]), (ns, job_dirs[1])]


def test_dispatch_namespace_single_dir_default(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> None:
    """Without --dir, dispatch runs once in the current directory."""
    monkeypatch.chdir(tmp_path)
    ns = argparse.Namespace(software = 'vasp')
    status, calls = _run_directories(ns)
    assert status == 0
    assert calls == [(ns, tmp_path.resolve())]


def test_run_directory_debug_reraises() -> None:
    """--debug lets the underlying exception propagate with its traceback."""
    with (
        patch.object(gorun, 'dispatch_run', autospec = True, side_effect = ValueError('boom')),
        pytest.raises(ValueError, match = 'boom'),
    ):
        gorun.main(['vasp', '--debug'])


def test_run_directory_swallows_by_default() -> None:
    """Without --debug an exception is reported and converted to exit code 1."""
    with patch.object(gorun, 'dispatch_run', autospec = True, side_effect = ValueError('boom')):
        assert gorun.main(['vasp']) == 1


# --- run() ------------------------------------------------------------------


def test_run_namespace_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Namespace is filled and passed to _dispatch_namespace."""
    # Inspect the caller's namespace at dispatch without starting the VASP workflow.
    dispatch = create_autospec(gorun._dispatch_namespace, return_value=0)
    monkeypatch.setattr(gorun, "_dispatch_namespace", dispatch)
    assert gorun.run(argparse.Namespace(software="vasp")) == 0
    dispatch.assert_called_once()
    assert dispatch.call_args.args[0].software == "vasp"


def test_run_none_delegates_as_empty_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    """run() with no argument behaves as an empty Namespace."""
    # Capture the defaults chosen by run() without launching the default VASP job.
    dispatch = create_autospec(gorun._dispatch_namespace, return_value=0)
    monkeypatch.setattr(gorun, "_dispatch_namespace", dispatch)
    assert gorun.run() == 0
    dispatch.assert_called_once()
    assert dispatch.call_args.args[0].software == "vasp"


def test_run_list_delegates_to_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """A list argument is delegated to main() as argv."""
    # Check argv forwarding without executing the CLI or submitting a job.
    main = create_autospec(gorun.main, return_value=0)
    monkeypatch.setattr(gorun, "main", main)
    assert gorun.run(["vasp"]) == 0
    main.assert_called_once_with(["vasp"])
