# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.pymatgen.cli.mrf_create."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal
from unittest.mock import create_autospec, patch

import pymatgen.core as pmg
import pytest
from pymatgen.core.structure import Structure
from pymatgen.ext.matproj import MPRestError
from pymatgen.util.testing import MatSciTest

import matrifflow.pymatgen.cli.mrf_create as mrf_create


POSCAR = """Si
1.0
5.431 0.0 0.0
0.0 5.431 0.0
0.0 0.0 5.431
Si
1
Direct
0.0 0.0 0.0
"""


def _write_poscar(path: Path) -> None:
    """Write a single-atom Si POSCAR to *path*."""
    path.write_text(POSCAR)


## add_args


def test_add_args_registers_positional_and_output() -> None:
    """The subparser registers the positional ``what`` and ``--output``."""
    parser = argparse.ArgumentParser()
    mrf_create.add_args(parser)
    args = parser.parse_args(["mp-1234", "--output", "out"])
    assert args.what == "mp-1234"
    assert args.output == "out"


## create_from_file


def test_create_from_file_reads_structure(tmp_path: Path) -> None:
    """A POSCAR on disk is parsed into a Structure."""
    path = tmp_path / 'POSCAR'
    _write_poscar(path)
    structure = mrf_create.create_from_file(str(path))
    assert structure[0].species_string == 'Si'
    assert len(structure) == 1


## create_from_atom_name


def test_create_from_atom_name_boxes_single_atom() -> None:
    """A single atom is placed in the centre of the requested box."""
    structure = mrf_create.create_from_atom_name('Li', [5.0, 6.0, 7.0])
    assert len(structure) == 1
    assert structure[0].species_string == 'Li'
    assert structure.lattice.a == pytest.approx(5.0)
    assert structure.lattice.b == pytest.approx(6.0)
    assert structure.lattice.c == pytest.approx(7.0)
    assert structure[0].frac_coords == pytest.approx([0.5, 0.5, 0.5])


## create_from_mpid


def test_create_from_mpid_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid-length PMG_MAPI_KEY is rejected before any network call."""
    monkeypatch.setattr(pmg, 'SETTINGS', {'PMG_MAPI_KEY': 'short'})
    with pytest.raises(ValueError, match='API key'):
        mrf_create.create_from_mpid('mp-1234')


def test_create_from_mpid_401_maps_to_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An HTTP 401 rejection is reported as a user-facing ValueError."""
    monkeypatch.setattr(pmg, 'SETTINGS', {'PMG_MAPI_KEY': 'x' * 32})

    error = MPRestError('status code 401 rejected')
    with (
        patch.object(Structure, 'from_id', autospec = True, side_effect = error),
        pytest.raises(ValueError, match = 'API key was rejected'),
    ):
        mrf_create.create_from_mpid('mp-1234')


def test_create_from_mpid_non_401_reraised(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-401 MPRestError is re-raised unchanged."""
    monkeypatch.setattr(pmg, 'SETTINGS', {'PMG_MAPI_KEY': 'x' * 32})

    error = MPRestError('some other API failure')
    with (
        patch.object(Structure, 'from_id', autospec = True, side_effect = error),
        pytest.raises(MPRestError, match = 'some other API failure'),
    ):
        mrf_create.create_from_mpid('mp-1234')


def test_create_from_mpid_standardises_non_primitive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-primitive fetched structure is reduced to its standard cell."""
    monkeypatch.setattr(pmg, 'SETTINGS', {'PMG_MAPI_KEY': 'x' * 32})
    primitive = MatSciTest().get_structure('CsCl')

    # A supercell is non-primitive, so standardisation changes the lattice.
    supercell = primitive * (2, 1, 1)
    with patch.object(Structure, 'from_id', autospec = True, return_value = supercell):
        structure = mrf_create.create_from_mpid('mp-1234')
    assert structure.properties['mpid'] == 'mp-1234'
    assert len(structure) == len(primitive)


def test_create_from_mpid_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fetched structure is standardised and tagged with its mpid."""
    monkeypatch.setattr(pmg, 'SETTINGS', {'PMG_MAPI_KEY': 'x' * 32})

    fetched = MatSciTest().get_structure('CsCl')
    with patch.object(Structure, 'from_id', autospec = True, return_value = fetched):
        structure = mrf_create.create_from_mpid('mp-1234')
    assert structure.properties['mpid'] == 'mp-1234'
    assert structure.composition.reduced_formula == 'CsCl'


## create


# Distinguish the three dispatch paths without constructing a real structure.
type _StructureSentinel = Literal['FROM_FILE', 'FROM_ATOM', 'FROM_MPID']


class _FakeInputSet:
    """Capture the dispatched structure sentinel, settings and write destination."""

    def __init__(
            self,
            structure: _StructureSentinel | None,
            kwargs: dict[str, dict[str, str | int]]) -> None:
        """Store the arguments passed to the input-set replacement."""
        self.structure = structure
        self.kwargs = kwargs
        self.incar = {'SYSTEM': 'TestSystem'}
        self.written: str | None = None

    def write_input(self, output_dir: str | None = None) -> None:
        """Record where the input set would be written."""
        self.written = output_dir


def _patch_inputset(monkeypatch: pytest.MonkeyPatch) -> list[_FakeInputSet]:
    """Replace MRFStandardVaspInputSet and collect the resulting input sets."""
    records: list[_FakeInputSet] = []

    def make_inputset(
            structure: _StructureSentinel | None = None,
            **kwargs: dict[str, str | int]) -> _FakeInputSet:
        """Create and record a fake input set."""
        inputset = _FakeInputSet(structure, kwargs)
        records.append(inputset)
        return inputset

    monkeypatch.setattr(mrf_create, 'MRFStandardVaspInputSet', make_inputset)
    return records


def test_create_dispatch_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A file path routes through create_from_file."""
    path = tmp_path / 'POSCAR'
    _write_poscar(path)
    records = _patch_inputset(monkeypatch)
    monkeypatch.setattr(
        mrf_create, 'create_from_file',
        create_autospec(mrf_create.create_from_file, return_value='FROM_FILE'))

    args = argparse.Namespace(what=str(path), output=None)
    assert mrf_create.create(args) == 0

    assert len(records) == 1
    assert records[0].structure == 'FROM_FILE'
    assert records[0].written == 'TestSystem'


def test_create_dispatch_atom_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """An atom+cell string routes through create_from_atom_name."""
    records = _patch_inputset(monkeypatch)
    create = create_autospec(mrf_create.create_from_atom_name, return_value='FROM_ATOM')
    monkeypatch.setattr(mrf_create, 'create_from_atom_name', create)

    args = argparse.Namespace(what='Li 2x3x4', output=None)
    assert mrf_create.create(args) == 0

    create.assert_called_once_with('Li', [2.0, 3.0, 4.0])
    assert len(records) == 1
    assert records[0].structure == 'FROM_ATOM'
    assert records[0].kwargs['user_incar_settings'] == {
        'SYSTEM': 'Li.boxed', 'NCORE': 1}
    assert records[0].kwargs['user_kpoints_settings'] == {'length': 1}


def test_create_dispatch_mpid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Anything else is treated as a Materials Project id."""
    records = _patch_inputset(monkeypatch)
    create = create_autospec(mrf_create.create_from_mpid, return_value='FROM_MPID')
    monkeypatch.setattr(mrf_create, 'create_from_mpid', create)

    args = argparse.Namespace(what='mp-1234', output=None)
    assert mrf_create.create(args) == 0

    create.assert_called_once_with('mp-1234')
    assert len(records) == 1
    assert records[0].structure == 'FROM_MPID'


def test_create_empty_output_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """--output "" is rejected with a clear error."""
    _patch_inputset(monkeypatch)
    monkeypatch.setattr(
        mrf_create, 'create_from_mpid',
        create_autospec(mrf_create.create_from_mpid, return_value='FROM_MPID'))

    args = argparse.Namespace(what='mp-1234', output='')
    with pytest.raises(ValueError, match='--output cannot be empty'):
        mrf_create.create(args)
