# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.

"""Type ASE's writer and preserve the other ase.io exports."""

from collections.abc import Sequence
from pathlib import PurePath
from typing import IO

from ase.atoms import Atoms
from ase.io.bundletrajectory import BundleTrajectory as BundleTrajectory
from ase.io.formats import iread as iread, read as read
from ase.io.netcdftrajectory import NetCDFTrajectory as NetCDFTrajectory
from ase.io.trajectory import PickleTrajectory as PickleTrajectory, Trajectory as Trajectory
from ase.utils import string2index as string2index


class ParseError(Exception):
    """ASE could not parse an input file."""


def write(
        filename: str | PurePath | IO[str] | IO[bytes],
        images: Atoms | Sequence[Atoms],
        format: str | None=None,
        parallel: bool=True,
        append: bool=False,
        **kwargs: object) -> None:
    """Write one or more structures to a path or stream."""
    ...
