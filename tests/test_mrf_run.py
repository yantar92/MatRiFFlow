# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.pymatgen.cli.mrf_run."""

from __future__ import annotations

import argparse
from unittest.mock import create_autospec

import pytest

import matrifflow.pymatgen.cli.mrf_run as mrf_run


## add_args


def test_add_args_registers_remainder() -> None:
    """add_args registers a single REMAINDER positional named argv."""
    parser = argparse.ArgumentParser()
    mrf_run.add_args(parser)
    ns = parser.parse_args(['vasp', 'some', 'tail'])
    assert ns.argv == ['vasp', 'some', 'tail']


def test_add_args_empty_tail() -> None:
    """With no trailing tokens, argv defaults to an empty list."""
    parser = argparse.ArgumentParser()
    mrf_run.add_args(parser)
    assert parser.parse_args([]).argv == []


## run


def test_run_forwards_argv_and_prog(monkeypatch: pytest.MonkeyPatch) -> None:
    """run() forwards args.argv to gorun_main with a fixed prog."""
    main = create_autospec(mrf_run.gorun_main, return_value=3)
    monkeypatch.setattr(mrf_run, 'gorun_main', main)
    assert mrf_run.run(
        argparse.Namespace(argv=['vasp', '--dir', 'x'])) == 3
    main.assert_called_once_with(['vasp', '--dir', 'x'], prog='mrf run')


def test_run_defaults_to_empty_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    """run() falls back to an empty argv list when the attribute is absent."""
    main = create_autospec(mrf_run.gorun_main, return_value=0)
    monkeypatch.setattr(mrf_run, 'gorun_main', main)
    mrf_run.run(argparse.Namespace())
    main.assert_called_once_with([], prog='mrf run')
