# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.gorun.gorun_maps (backward-compat wrapper)."""

from __future__ import annotations

import sys
from unittest.mock import create_autospec

import pytest

import matrifflow.gorun.gorun as gorun
import matrifflow.gorun.gorun_maps as gorun_maps


def test_main_prepends_maps_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit argv is forwarded as ``gorun maps <argv>``."""
    main = create_autospec(gorun.main, return_value=0)
    monkeypatch.setattr(gorun, "main", main)
    assert gorun_maps.main(["-d", "--verbose"]) == 0
    main.assert_called_once_with(["maps", "-d", "--verbose"])


def test_main_no_args_uses_sys_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without argv, the process argv is read and forwarded."""
    main = create_autospec(gorun.main, return_value=0)
    monkeypatch.setattr(gorun, "main", main)
    monkeypatch.setattr(sys, "argv", ["gorun-maps", "foo"])
    assert gorun_maps.main() == 0
    main.assert_called_once_with(["maps", "foo"])


def test_main_propagates_return_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gorun exit code is returned unchanged."""
    monkeypatch.setattr(gorun, "main", create_autospec(gorun.main, return_value=3))
    assert gorun_maps.main([]) == 3
