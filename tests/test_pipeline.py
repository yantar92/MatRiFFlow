# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.gorun.core.pipeline."""

from __future__ import annotations

import argparse
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

import matrifflow.gorun.core.pipeline as pipeline_mod

from matrifflow.gorun.core.pipeline import (
    _backup_current_dir,
    _last_run_number,
    _next_run_folder,
    _rsync_exclude_args,
    dispatch_run,
)


def _args(
        *,
        force: bool = False,
        local: bool = False,
        mark: bool = False,
        max_slurm_jobs: int = 0) -> argparse.Namespace:
    """Build a dispatch args Namespace with all attributes present."""
    return argparse.Namespace(
        force=force,
        local=local,
        mark=mark,
        max_slurm_jobs=max_slurm_jobs,
        keep=None,
        queue=None,
        number_of_nodes=None,
        time_limit=None,
        config=None,
    )


# Server names mapped to their submission settings and adapter sections.
type _ServerConfig = dict[str, dict[str, object]]


class _ConfigDefault(Enum):
    """Distinguish omitted config from an explicit missing config."""

    USE_DEFAULT = auto()


def _setup_pipeline(
        monkeypatch: pytest.MonkeyPatch,
        config: _ServerConfig | None | _ConfigDefault=_ConfigDefault.USE_DEFAULT,
        server: str | None='testserver',
        *,
        queued: bool=False) -> None:
    """Mock dispatch boundaries.

    Args:
        config: Omit to use a configured test server. Pass None for a missing file.
    """
    if config is _ConfigDefault.USE_DEFAULT:
        config = {
            "testserver": {
                "shebang": "#!/usr/bin/env bash",
                "queues": ["cpu"],
                "stub": {},
            }
        }
    monkeypatch.setattr(
        pipeline_mod, "load_config", create_autospec(pipeline_mod.load_config, return_value=config)
    )
    monkeypatch.setattr(
        pipeline_mod, "resolve_server",
        create_autospec(pipeline_mod.resolve_server, return_value=server),
    )
    monkeypatch.setattr(
        pipeline_mod, "directory_queued_p",
        create_autospec(pipeline_mod.directory_queued_p, return_value=queued),
    )
    monkeypatch.setattr(
        pipeline_mod, "user_job_count", create_autospec(pipeline_mod.user_job_count, return_value=0)
    )
    monkeypatch.setattr(
        pipeline_mod, "clear_slurm_logs",
        create_autospec(pipeline_mod.clear_slurm_logs, return_value=None),
    )
    monkeypatch.setattr(
        pipeline_mod, "get_sbatch_args",
        create_autospec(pipeline_mod.get_sbatch_args, return_value={"partition": "cpu"}),
    )
    monkeypatch.setattr(
        pipeline_mod, "get_best_script",
        create_autospec(pipeline_mod.get_best_script, return_value="FULL_SCRIPT"),
    )


# --- _rsync_exclude_args ----------------------------------------------------


def test_rsync_exclude_args_default() -> None:
    """With no adapter excludes, only gorun_* is excluded."""
    assert _rsync_exclude_args([]) == "--exclude 'gorun_*'"


def test_rsync_exclude_args_with_adapter() -> None:
    """Adapter-specific excludes are appended after gorun_*."""
    assert (
        _rsync_exclude_args(["WAVECAR"])
        == "--exclude 'gorun_*' --exclude 'WAVECAR'"
    )


# --- _last_run_number / _next_run_folder ------------------------------------


def test_last_run_number_empty(tmp_path: Path) -> None:
    """No gorun_N folders yields None."""
    assert _last_run_number(tmp_path) is None


def test_last_run_number_max(tmp_path: Path) -> None:
    """The highest numbered folder is returned."""
    (tmp_path / "gorun_1").mkdir()
    (tmp_path / "gorun_3").mkdir()
    assert _last_run_number(tmp_path) == 3


def test_last_run_number_counts_tarball(tmp_path: Path) -> None:
    """A gorun_N.tar.gz also contributes its number."""
    (tmp_path / "gorun_2.tar.gz").touch()
    assert _last_run_number(tmp_path) == 2


def test_next_run_folder_empty(tmp_path: Path) -> None:
    """The first folder is gorun_1."""
    assert _next_run_folder(tmp_path) == "gorun_1"


def test_next_run_folder_after_existing(tmp_path: Path) -> None:
    """The next folder after gorun_3 is gorun_4."""
    (tmp_path / "gorun_3").mkdir()
    assert _next_run_folder(tmp_path) == "gorun_4"


# --- _backup_current_dir ----------------------------------------------------


def test_backup_current_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Backup compresses the previous dir, drops gorun_ready, and rsyncs."""
    (tmp_path / "gorun_1").mkdir()
    (tmp_path / "gorun_2").mkdir()
    (tmp_path / "gorun_ready").touch()

    run = create_autospec(pipeline_mod.subprocess.check_call, return_value=0)
    monkeypatch.setattr(
        pipeline_mod, "barf_if_no_cmd",
        create_autospec(pipeline_mod.barf_if_no_cmd, return_value=None),
    )
    monkeypatch.setattr(pipeline_mod.subprocess, "check_call", run)

    _backup_current_dir(tmp_path, excludes=["WAVECAR"])

    run.assert_called_once()
    command = run.call_args.args[0]
    assert "--exclude 'gorun_*' --exclude 'WAVECAR'" in command
    assert "gorun_3" in command
    assert not (tmp_path / "gorun_ready").exists()
    assert (tmp_path / "gorun_2.tar.gz").exists()
    assert not (tmp_path / "gorun_2").exists()


def test_backup_current_dir_does_not_compress_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """gorun_1 (the first backup) is never compressed to a tarball."""
    (tmp_path / "gorun_1").mkdir()
    monkeypatch.setattr(
        pipeline_mod, "barf_if_no_cmd",
        create_autospec(pipeline_mod.barf_if_no_cmd, return_value=None),
    )
    monkeypatch.setattr(
        pipeline_mod.subprocess, "check_call",
        create_autospec(pipeline_mod.subprocess.check_call, return_value = 0),
    )

    _backup_current_dir(tmp_path, excludes=[])

    assert (tmp_path / "gorun_1").is_dir()
    assert not (tmp_path / "gorun_1.tar.gz").exists()


# --- dispatch_run guards ----------------------------------------------------


def test_dispatch_run_running_guard(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """A RUNNING file exits 0 before any other work."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    (tmp_path / "RUNNING").touch()
    assert dispatch_run(_args(), stub_adapter) == 0


def test_dispatch_run_queued_guard(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """A queued directory exits 0."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch, queued=True)
    assert dispatch_run(_args(), stub_adapter) == 0


def test_dispatch_run_gorun_ready_guard(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """A gorun_ready file exits 0."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    (tmp_path / "gorun_ready").touch()
    assert dispatch_run(_args(), stub_adapter) == 0


def test_dispatch_run_no_valid_input(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """No valid input exits 1."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    stub_adapter.is_valid_input.return_value = False
    assert dispatch_run(_args(), stub_adapter) == 1


def test_dispatch_run_converged_guard(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """A converged run exits 1 when not forced."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    stub_adapter.is_converged.return_value = True
    assert dispatch_run(_args(), stub_adapter) == 1


def test_dispatch_run_unknown_server(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """An unknown server exits 1."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch, server=None)
    assert dispatch_run(_args(), stub_adapter) == 1


def test_dispatch_run_no_config_exits(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """Missing config and not --local exits 1 before resolving a server."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch, config=None)
    assert dispatch_run(_args(), stub_adapter) == 1


def test_dispatch_run_no_queues(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """A server with no queues configured exits 1."""
    monkeypatch.chdir(tmp_path)
    config: _ServerConfig = {
        "testserver": {"shebang": "#!/usr/bin/env bash", "stub": {}}
    }
    _setup_pipeline(monkeypatch, config=config)
    assert dispatch_run(_args(), stub_adapter) == 1


# --- dispatch_run mark path -------------------------------------------------


def test_dispatch_run_mark_path(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """The --mark path writes sub and creates gorun_ready."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    assert dispatch_run(_args(mark=True), stub_adapter) == 0
    assert (tmp_path / "sub").read_text() == "FULL_SCRIPT"
    assert (tmp_path / "gorun_ready").exists()


def test_dispatch_run_throttle_loop(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """max_slurm_jobs throttles until the running job count drops below it."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    counts = iter([3, 0])
    monkeypatch.setattr(pipeline_mod, "user_job_count", lambda: next(counts))
    slept: list[int] = []
    monkeypatch.setattr(pipeline_mod.time, "sleep", slept.append)

    assert dispatch_run(_args(max_slurm_jobs=2, mark=True), stub_adapter) == 0
    assert slept == [10]


def test_dispatch_run_skip_setup_env(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """GORUN_SKIP_SETUP=1 skips the adapter setup_commands call."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    monkeypatch.setenv("GORUN_SKIP_SETUP", "1")

    assert dispatch_run(_args(mark=True), stub_adapter) == 0
    stub_adapter.setup_commands.assert_not_called()


def test_dispatch_run_sbatch_submit_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """The non-mark, non-local path submits via sbatch and returns 0."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    monkeypatch.setattr(
        pipeline_mod.subprocess,
        "run",
        create_autospec(pipeline_mod.subprocess.run, return_value=SimpleNamespace(returncode=0)),
    )

    assert dispatch_run(_args(), stub_adapter) == 0
    assert (tmp_path / "sub").read_text() == "FULL_SCRIPT"


def test_dispatch_run_sbatch_submit_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """A non-zero sbatch exit status is reported and returns 1."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    monkeypatch.setattr(
        pipeline_mod.subprocess,
        "run",
        create_autospec(pipeline_mod.subprocess.run, return_value=SimpleNamespace(returncode=1)),
    )

    assert dispatch_run(_args(), stub_adapter) == 1


def test_dispatch_run_force_bypasses_running(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """--force bypasses the RUNNING guard and reaches the mark path."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    (tmp_path / "RUNNING").touch()
    assert dispatch_run(_args(force=True, mark=True), stub_adapter) == 0
    assert (tmp_path / "gorun_ready").exists()


# --- dispatch_run local (config-free fallback) ------------------------------


def test_dispatch_run_local_no_config_falls_back(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stub_adapter: Mock) -> None:
    """--local with no config file runs without resolving a server."""
    monkeypatch.chdir(tmp_path)
    load_config = create_autospec(pipeline_mod.load_config, return_value=None)
    resolve_server = create_autospec(pipeline_mod.resolve_server, return_value="testserver")
    _setup_pipeline(monkeypatch, config=None)
    monkeypatch.setattr(pipeline_mod, "load_config", load_config)
    monkeypatch.setattr(pipeline_mod, "resolve_server", resolve_server)

    assert dispatch_run(_args(local=True, mark=True), stub_adapter) == 0
    # Config is read, but with no result the server is never resolved.
    load_config.assert_called_once()
    resolve_server.assert_not_called()
    assert (tmp_path / "gorun_ready").exists()
    sub = (tmp_path / "sub").read_text()
    # No sbatch headers for a local run.
    assert "#SBATCH" not in sub
    assert "#!/usr/bin/env bash" in sub


def test_dispatch_run_local_honors_matching_server_section(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """--local with a resolvable config uses its server section."""
    monkeypatch.chdir(tmp_path)
    config: _ServerConfig = {
        "testserver": {"shebang": "#!/bin/bash -l", "mpiexec": "srun", "stub": {}}
    }
    _setup_pipeline(monkeypatch, config=config, server="testserver")
    assert dispatch_run(_args(local=True, mark=True), stub_adapter) == 0
    stub_adapter.setup_commands.assert_called_once_with(config["testserver"])


def test_dispatch_run_local_unmatched_server_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """--local with an unmatched host falls back to an empty section."""
    monkeypatch.chdir(tmp_path)
    config: _ServerConfig = {
        "some_other_server": {"shebang": "#!/bin/bash -l"}
    }
    _setup_pipeline(monkeypatch, config=config, server=None)

    assert dispatch_run(_args(local=True, mark=True), stub_adapter) == 0
    stub_adapter.setup_commands.assert_called_once_with({})


def test_dispatch_run_unknown_server_exits_without_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """An unresolvable server exits 1 when --local is not passed."""
    monkeypatch.chdir(tmp_path)
    config: _ServerConfig = {
        "some_other_server": {"shebang": "#!/bin/bash -l"}
    }
    _setup_pipeline(monkeypatch, config=config, server=None)

    assert dispatch_run(_args(local=False, mark=True), stub_adapter) == 1


def test_dispatch_run_local_script_propagates_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """The local run script exits with the computation's status, not 0."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    assert dispatch_run(_args(local=True, mark=True), stub_adapter) == 0
    sub = (tmp_path / "sub").read_text()
    assert "_gorun_status=$?" in sub
    assert "exit $_gorun_status" in sub


def test_dispatch_run_local_script_traps_signals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stub_adapter: Mock
) -> None:
    """The run script traps USR1/TERM and awaits a backgrounded body."""
    monkeypatch.chdir(tmp_path)
    _setup_pipeline(monkeypatch)
    assert dispatch_run(_args(local=True, mark=True), stub_adapter) == 0
    sub = (tmp_path / "sub").read_text()
    assert "trap '_signal_exit 138' USR1" in sub
    assert "trap '_signal_exit 143' TERM" in sub
    assert "} &" in sub
    assert "wait $_gorun_pid" in sub
