# MIT License
#
# Copyright (c) 2024-2026 Inverse Materials Design Group
#
# Author: Ihor Radchenko <yantar92@posteo.net>
#
# This file is a part of MatRiFFlow package
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""Tests for ATAT-local's CLI wrapper and local VASP launches."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

import matrifflow.gorun.gorun as gorun
import matrifflow.gorun.gorun_atat_local as gorun_atat_local
from matrifflow.gorun.adapters.atat_local import AtatLocalAdapter


def test_main_prepends_atat_local_subcommand(monkeypatch) -> None:
    """Explicit argv is forwarded as ``gorun atat-local --local <argv>``."""
    main = create_autospec(gorun.main, return_value=0)
    monkeypatch.setattr(gorun, "main", main)
    assert gorun_atat_local.main(["-d"]) == 0
    main.assert_called_once_with(["atat-local", "--local", "-d"])


def test_main_no_args_uses_sys_argv(monkeypatch) -> None:
    """Without argv, the process argv is read and forwarded."""
    main = create_autospec(gorun.main, return_value=0)
    monkeypatch.setattr(gorun, "main", main)
    monkeypatch.setattr(sys, "argv", ["gorun-atat-local", "foo"])
    assert gorun_atat_local.main() == 0
    main.assert_called_once_with(["atat-local", "--local", "foo"])


def test_main_propagates_return_code(monkeypatch) -> None:
    """The gorun exit code is returned unchanged."""
    monkeypatch.setattr(gorun, "main", lambda argv: 3)
    assert gorun_atat_local.main([]) == 3


def test_vasp_launch_log_policy(monkeypatch, tmp_path: Path) -> None:
    """Opt-in augments only the built-in VASP argv, without changing later runs."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ATAT").mkdir()
    monkeypatch.setattr(gorun_atat_local, "MRFVaspDir",
                        lambda _: SimpleNamespace(converged=False))
    launch = create_autospec(
        subprocess.run, return_value=subprocess.CompletedProcess(args=[], returncode=1),
    )
    monkeypatch.setattr(gorun_atat_local.subprocess, "run", launch)

    for options in ({"no_clean": True}, {}):
        script = AtatLocalAdapter(kpoints="4x4x4", **options).generate_run_commands(tmp_path)
        python_body = "\n".join(script.splitlines()[1:-1])
        with pytest.raises(SystemExit) as result:
            exec(python_body, {})
        assert result.value.code == 1

    custom_command = ["custom-vasp", "--keep-existing-option"]
    assert gorun_atat_local.run_atat_structure(
        kpoints="4x4x4", no_clean=True, vasp_command=custom_command,
    ) == 1

    assert [call.args[0] for call in launch.call_args_list] == [
        ["gorun", "vasp", "--local", "--no-clean"],
        ["gorun", "vasp", "--local"],
        ["custom-vasp", "--keep-existing-option"],
    ]
    assert custom_command == ["custom-vasp", "--keep-existing-option"]
