# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""mrf sub-command to submit/run jobs through the gorun layer."""
from __future__ import annotations

import argparse

from matrifflow.gorun.gorun import main as gorun_main


def add_args(parser: argparse.ArgumentParser) -> None:
    """Register subcommand arguments.

    The single positional argument captures everything after ``run`` and
    forwards it to gorun.  In practice ``mrf.main`` intercepts ``mrf
    run ...`` before argparse (so ``--help`` and all gorun flags are
    handled by gorun's own parser); this registration exists so that
    ``mrf --help`` lists the subcommand and so that programmatic
    ``parse_args([...])`` calls still dispatch correctly.

    Args:
        parser: Sub-parser from argparse.
    """
    parser.add_argument(
        "argv",
        nargs=argparse.REMAINDER,
        help="arguments passed through to gorun (try: mrf run --help)",
    )


def run(args: argparse.Namespace) -> int:
    """Forward to gorun's entry point.

    Reached only when ``run`` is dispatched through argparse rather than
    the early intercept in ``mrf.main``.

    Args:
        args: Parsed arguments; ``args.argv`` holds the gorun tail.

    Returns:
        int: gorun exit code.
    """
    argv = getattr(args, "argv", None)
    return gorun_main(argv if argv is not None else [], prog="mrf run")
