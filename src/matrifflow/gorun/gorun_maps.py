# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>

"""Run maps cluster expansion in current directory (backward-compat wrapper).

Delegates to ``gorun.main(["maps"] + argv)``.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Forward to the ``maps`` adapter via ``gorun.main``."""
    from matrifflow.gorun.gorun import main as gorun_main
    if argv is None:
        argv = sys.argv[1:]
    return gorun_main(["maps"] + argv)
