# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.pymatgen.cli.mrf_analyze."""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Never

import pandas as pd
import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from rich.console import Console

import matrifflow.pymatgen.cli.mrf_analyze as mrf_analyze
from matrifflow.common import configure_progress_output
from matrifflow.pymatgen.cli.mrf_analyze import (
    _read_field_1,
    _render_table,
    _require_structure,
    add_args,
    analyze,
    read_field,
)
from matrifflow.pymatgen.core.structure import FRAMEWORK_SYMPREC
from matrifflow.pymatgen.io.vasp.inputs import Incar
from matrifflow.pymatgen.io.vasp.vaspdir import MRFVaspDir


@pytest.fixture(autouse=True)
def _redirect_progress() -> None:
    """Keep alive_progress output off stdout so format assertions hold."""
    configure_progress_output()


class _VaspdirStub(MRFVaspDir):
    """Supply calculation data to the field reader without parsing VASP files."""

    def __init__(
            self,
            *,
            path: str = '.',
            final_energy: float = float('nan'),
            final_energy_reliable: float | str = 'unconverged',
            final_structure: Structure | None = None,
            initial_structure: Structure | None = None,
            total_magnetization: float | None = None,
            max_force: float | None = None) -> None:
        """Set the calculation data returned by the field accessors."""
        super().__init__(path)
        self._final_energy = final_energy
        self._final_energy_reliable = final_energy_reliable
        self._final_structure = final_structure
        self._initial_structure = initial_structure
        self._total_magnetization = total_magnetization
        self._max_force = max_force

    @property
    def final_energy(self) -> float:
        """Return the raw energy supplied by the test."""
        return self._final_energy

    @property
    def final_energy_reliable(self) -> float | str:
        """Return the supplied energy or its reliability marker."""
        return self._final_energy_reliable

    @property
    def final_structure(self) -> Structure | None:
        """Return the supplied relaxed structure, if any."""
        return self._final_structure

    @property
    def initial_structure(self) -> Structure | None:
        """Return the supplied starting structure, if any."""
        return self._initial_structure

    @property
    def total_magnetization(self) -> float | None:
        """Return the supplied total magnetization, if any."""
        return self._total_magnetization

    def max_force(self, include_constrained: bool = False) -> float | None:
        """Return the supplied maximum force, if any."""
        return self._max_force


class _AnalyzeVaspdir:
    """Fake MRFVaspDir for exercising :func:`analyze` control flow.

    Supports just enough of the MRFVaspDir surface for the fields
    ``analyze`` reads: ``path``, ``__getitem__('INCAR')``, and the
    ``final_energy`` / ``final_energy_reliable`` properties.  Every
    other field degrades to ``N/A`` through :func:`read_field`.
    """

    def __init__(
            self,
            path: Path,
            *,
            energy: float | None = None,
            incar: Incar | None = None) -> None:
        self.path = str(path)
        self._energy = energy
        self._incar = incar

    def __getitem__(self, item: str) -> Incar | None:
        if item == 'INCAR':
            return self._incar
        return None

    @property
    def final_energy(self) -> float | None:
        return self._energy

    @property
    def final_energy_reliable(self) -> float | None:
        return self._energy


# The report formats exercised by the analyze tests.
_AnalyzeFormat = Literal['table', 'csv', 'json', 'orgtbl']


def _make_args(
        *,
        dir: list[str] | None = None,
        exclude: str | None = None,
        fields: list[str] | None = None,
        format: _AnalyzeFormat = 'table',
        exclude_fields: list[str] | None = None,
        nogroup: bool = False) -> argparse.Namespace:
    """Build command-line arguments for :func:`analyze`."""
    return argparse.Namespace(
        dir=['.'] if dir is None else dir,
        exclude=exclude,
        fields=fields,
        format=format,
        exclude_fields=[] if exclude_fields is None else exclude_fields,
        nogroup=nogroup,
    )


class _BoomVaspdir(_VaspdirStub):
    """Raise a supplied exception when the reliability-checked energy is read."""

    def __init__(self, exc: Exception) -> None:
        """Keep the exception to raise on energy access."""
        super().__init__()
        self._exc = exc

    @property
    def final_energy_reliable(self) -> Never:
        """Simulate a data-access failure."""
        raise self._exc


## _require_structure


def _single_atom_structure() -> Structure:
    """A one-atom Li structure used as a real Structure fixture."""
    return Structure(
        lattice=Lattice.cubic(4.0),
        species=['Li'],
        coords=[[0.0, 0.0, 0.0]],
    )


def test_require_structure_none_raises() -> None:
    """A missing structure raises TypeError (caught by read_field)."""
    with pytest.raises(TypeError):
        _require_structure(None)


def test_require_structure_returns_structure() -> None:
    """A non-None Structure is returned unchanged."""
    structure = _single_atom_structure()
    assert _require_structure(structure) is structure


## read_field


@pytest.mark.parametrize(
    'exc',
    [FileNotFoundError(), TypeError(), AttributeError()],
)
def test_read_field_swallows_data_errors(exc: Exception) -> None:
    """Data-access failures are reported as N/A, not propagated."""
    assert read_field('energy', _BoomVaspdir(exc)) == 'N/A'


def test_read_field_missing_attribute_is_n_a(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A vaspdir lacking the field attribute degrades to N/A."""
    vaspdir = MRFVaspDir(tmp_path)
    monkeypatch.delattr(MRFVaspDir, 'final_energy_reliable')
    assert read_field('energy', vaspdir) == 'N/A'


def test_read_field_missing_structure_is_n_a() -> None:
    """A field needing a structure reports N/A when the structure is None."""
    assert read_field('space_group', _VaspdirStub()) == 'N/A'


def test_read_field_framework_space_group(carbon_lithium: Structure) -> None:
    """Framework space group ignores the intercalated species."""
    structure = carbon_lithium
    framework = Structure(
        lattice=Lattice.cubic(4.0),
        species=['C', 'C'],
        coords=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    expected = framework.get_space_group_info(symprec=FRAMEWORK_SYMPREC)[0]
    assert _read_field_1(
        'framework_space_group',
        _VaspdirStub(final_structure=structure),
    ) == expected


def test_read_field_framework_space_group_uses_shared_symprec() -> None:
    """framework_space_group uses FRAMEWORK_SYMPREC, not pymatgen's 0.01.

    The relaxed graphite framework in this fixture is only approximately
    symmetric.  At pymatgen's default symprec (0.01 A) it collapses to
    P-1; at the shared FRAMEWORK_SYMPREC (0.1 A) it is C2/m.  This must
    agree with ``MRFVaspDir.check_framework_symmetry``, which flags the
    P6_3/mmc -> C2/m change for the same structure (see
    ``tests/test_vaspdir.py``).
    """
    contcar = Structure.from_file(
        Path(__file__).parent / "fixtures" / "graphite_li_intercalation" / "CONTCAR")
    assert _read_field_1(
        'framework_space_group',
        _VaspdirStub(final_structure=contcar),
    ) == 'C2/m'


## _read_field_1


def test_read_field_dir_is_relative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The dir field reports the path relative to the working directory."""
    monkeypatch.chdir(tmp_path)
    sub = tmp_path / 'sub'
    sub.mkdir()
    assert _read_field_1('dir', _VaspdirStub(path=str(sub))) == 'sub'


def test_read_field_energy_formats_float() -> None:
    """A reliable (float) energy is formatted to five decimals."""
    assert _read_field_1(
        'energy',
        _VaspdirStub(final_energy=-123.456789,
                     final_energy_reliable=-123.456789),
    ) == '-123.45679'


def test_read_field_energy_unreliable_shows_marker() -> None:
    """An unreliable energy is shown with its reliability marker.

    The raw value is still printed for human inspection, but the marker
    flags it as unreliable for programmatic consumers.
    """
    assert _read_field_1(
        'energy',
        _VaspdirStub(final_energy=-123.456789,
                     final_energy_reliable='unconverged'),
    ) == '-123.45679 (unconverged)'


## _render_table


def test_render_table_smoke() -> None:
    """A DataFrame renders with mapped headers and cell values."""
    df = pd.DataFrame({'dir': ['a'], 'energy': ['-1.23']})
    console = Console(record=True, width=200)
    _render_table(df, console=console)
    text = console.export_text()
    assert 'Directory' in text  # ALL_FIELDS['dir']
    assert 'Energy' in text      # ALL_FIELDS['energy']
    assert 'a' in text
    assert '-1.23' in text


def test_render_table_default_console(capsys: pytest.CaptureFixture[str]) -> None:
    """Without an explicit console, output goes to stdout."""
    df = pd.DataFrame({'dir': ['a']})
    _render_table(df)
    out = capsys.readouterr().out
    assert 'Directory' in out
    assert 'a' in out


def test_render_table_incar_group_column() -> None:
    """The incar_group column maps to the INCAR-type header."""
    df = pd.DataFrame({'dir': ['a'], 'incar_group': [0]})
    console = Console(record=True, width=200)
    _render_table(df, console=console)
    text = console.export_text()
    assert 'INCAR type' in text
    assert '0' in text


## add_args


def test_add_args_parses_defaults() -> None:
    """add_args registers the subcommand with its documented defaults."""
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args(['some/dir'])
    assert args.dir == ['some/dir']
    assert args.exclude is None
    assert args.fields is None
    assert args.format == 'table'
    assert args.exclude_fields == []
    assert args.nogroup is False


def test_add_args_parses_full() -> None:
    """add_args accepts every optional flag together."""
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args([
        'a', 'b', '--exclude', 'tmp', '--fields', 'energy', 'e_per_atom',
        '--format', 'json', '--exclude-fields', 'energy', '--nogroup'])
    assert args.dir == ['a', 'b']
    assert args.exclude == 'tmp'
    assert args.fields == ['energy', 'e_per_atom']
    assert args.format == 'json'
    assert args.exclude_fields == ['energy']
    assert args.nogroup is True


## _read_field_1 -- remaining fields


def test_read_field_e_per_atom(carbon_lithium: Structure) -> None:
    """Energy per atom divides by the final structure atom count."""
    structure = carbon_lithium  # 3 atoms
    vd = _VaspdirStub(
        final_energy=-12.3,
        final_energy_reliable=-12.3,
        final_structure=structure,
    )
    assert _read_field_1('e_per_atom', vd) == f"{-12.3 / 3:.5f}"


def test_read_field_e_per_atom_unreliable_shows_marker(carbon_lithium: Structure) -> None:
    """An unreliable per-atom energy keeps the raw value plus marker."""
    structure = carbon_lithium  # 3 atoms
    vd = _VaspdirStub(
        final_energy=-12.3,
        final_energy_reliable='unreliable',
        final_structure=structure,
    )
    assert _read_field_1('e_per_atom', vd) == f"{-12.3 / 3:.5f} (unreliable)"


def test_read_field_total_mag_none() -> None:
    """A missing magnetization is reported as the string None."""
    assert _read_field_1('total_mag', _VaspdirStub()) == 'None'


def test_read_field_total_mag_value() -> None:
    """A numeric magnetization is returned unchanged."""
    assert _read_field_1(
        'total_mag', _VaspdirStub(total_magnetization=3.0)) == 3.0


def test_read_field_max_force_none() -> None:
    """When vaspdir.max_force() is None the field is reported as None."""
    assert _read_field_1('max_force', _VaspdirStub()) == 'None'


def test_read_field_max_force() -> None:
    """Max force is formatted from vaspdir.max_force()."""
    vd = _VaspdirStub(max_force=4.0)
    assert _read_field_1('max_force', vd) == '4.0000'


def test_read_field_vol_change() -> None:
    """%vol is the relative volume change formatted to two decimals."""
    init = _single_atom_structure()  # cubic 4.0 -> volume 64
    final = Structure(
        lattice=Lattice.cubic(4.4),
        species=['Li'], coords=[[0.0, 0.0, 0.0]],
    )
    vd = _VaspdirStub(initial_structure=init, final_structure=final)
    expected = f"{(final.volume / init.volume - 1) * 100:.2f}"
    assert _read_field_1('%vol', vd) == expected


def test_read_field_displacement() -> None:
    """Zero displacement between identical structures formats as 0.00."""
    init = _single_atom_structure()
    vd = _VaspdirStub(initial_structure=init, final_structure=init.copy())
    assert _read_field_1('displ', vd) == '0.00'


def test_read_field_displacement_fallback() -> None:
    """When match_first fails (species differ), the raw path is used."""
    init = Structure(
        lattice=Lattice.cubic(4.0),
        species=['C', 'C'], coords=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    final = Structure(
        lattice=Lattice.cubic(4.0),
        species=['Li', 'Li'], coords=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    vd = _VaspdirStub(initial_structure=init, final_structure=final)
    assert _read_field_1('displ', vd) == '0.00'


def test_read_field_space_group() -> None:
    """Space group comes from the final structure."""
    structure = _single_atom_structure()
    expected = structure.get_space_group_info()[0]
    assert _read_field_1(
        'space_group', _VaspdirStub(final_structure=structure)) == expected


def test_read_field_unknown_field_returns_none() -> None:
    """An unrecognized field falls through every elif and returns None."""
    assert _read_field_1('nonexistent', _VaspdirStub()) is None


def _lattice_structure(
        a: float,
        b: float,
        c: float,
        alpha: float,
        beta: float,
        gamma: float) -> Structure:
    """A one-atom structure with explicit lattice parameters."""
    return Structure(
        lattice=Lattice.from_parameters(
            a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma),
        species=['Li'],
        coords=[[0.25, 0.25, 0.25]],
    )


def test_read_field_lattice_parameters() -> None:
    """Raw and percent lattice parameters read from final vs initial."""
    init = _lattice_structure(4.0, 5.0, 6.0, 90.0, 90.0, 90.0)
    final = _lattice_structure(4.4, 5.5, 6.6, 99.0, 100.0, 101.0)
    vd = _VaspdirStub(initial_structure=init, final_structure=final)

    for field, attr in [
        ('a', 'a'), ('b', 'b'), ('c', 'c'),
        ('alpha', 'alpha'), ('beta', 'beta'), ('gamma', 'gamma'),
    ]:
        assert _read_field_1(field, vd) == getattr(final.lattice, attr)

    for field, attr in [
        ('%a', 'a'), ('%b', 'b'), ('%c', 'c'),
        ('%alpha', 'alpha'), ('%beta', 'beta'), ('%gamma', 'gamma'),
    ]:
        i = getattr(init.lattice, attr)
        f = getattr(final.lattice, attr)
        expected = f"{(f / i - 1) * 100:.2f}"
        assert _read_field_1(field, vd) == expected


## analyze


def _patch_read_vaspdirs(
        monkeypatch: pytest.MonkeyPatch, vaspdirs: Iterable[_AnalyzeVaspdir]) -> None:
    """Replace the VASP scan with fixture directories that match the path filter."""
    def fake_read_vaspdirs(
            dirs: Path | str | list[Path | str],
            path_filter: Callable[[Path], bool] | None = None) -> dict[str, _AnalyzeVaspdir]:
        """Return a fresh mapping of the matching fixture directories."""
        return {
            vd.path: vd
            for vd in vaspdirs
            if path_filter is None or path_filter(Path(vd.path))
        }

    monkeypatch.setattr(
        mrf_analyze, 'MRFVaspDir',
        SimpleNamespace(read_vaspdirs=fake_read_vaspdirs))


def test_analyze_groups_by_incar(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """Two INCAR groups split into distinct incar_group values."""
    monkeypatch.chdir(tmp_path)
    dirs = [
        _AnalyzeVaspdir(tmp_path / 'a', energy=-1.0,
                        incar=Incar({'ENCUT': 400})),
        _AnalyzeVaspdir(tmp_path / 'b', energy=-2.0,
                        incar=Incar({'ENCUT': 500})),
    ]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(fields=['energy'], format='table')
    assert analyze(args) == 0
    out = capsys.readouterr().out
    assert 'Energy' in out
    assert '-1.00000' in out
    assert '-2.00000' in out


def test_analyze_single_group_incar_group_zero(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """A single INCAR group collapses every row to incar_group 0."""
    monkeypatch.chdir(tmp_path)
    dirs = [
        _AnalyzeVaspdir(tmp_path / 'a', energy=-1.0),
        _AnalyzeVaspdir(tmp_path / 'b', energy=-2.0),
    ]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(fields=['energy'], format='json')
    assert analyze(args) == 0
    records = json.loads(capsys.readouterr().out)
    assert [r['dir'] for r in records] == ['a', 'b']
    assert all(r['incar_group'] == 0 for r in records)


def test_analyze_nogroup(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """--nogroup drops the incar_group column and sorts by dir only."""
    monkeypatch.chdir(tmp_path)
    dirs = [
        _AnalyzeVaspdir(tmp_path / 'b', energy=-2.0),
        _AnalyzeVaspdir(tmp_path / 'a', energy=-1.0),
    ]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(fields=['energy'], format='json', nogroup=True)
    assert analyze(args) == 0
    records = json.loads(capsys.readouterr().out)
    assert [r['dir'] for r in records] == ['a', 'b']
    assert 'incar_group' not in records[0]


def test_analyze_default_fields_table(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """A table with no --fields reports the short DEFAULT_FIELDS set."""
    monkeypatch.chdir(tmp_path)
    # rich defaults to 80 columns when stdout is not a TTY, which
    # truncates the DEFAULT_FIELDS headers ("Energy, eV" -> "Energ...").
    # Widen the detected width so the full headers are asserted.
    monkeypatch.setenv("COLUMNS", "300")
    dirs = [_AnalyzeVaspdir(tmp_path / 'a', energy=-1.0)]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(format='table')
    assert analyze(args) == 0
    out = capsys.readouterr().out
    assert 'Energy' in out  # energy is in DEFAULT_FIELDS
    assert 'N/A' in out     # missing-structure fields degrade


def test_analyze_default_fields_machine_format(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """A machine format with no --fields reports every field."""
    monkeypatch.chdir(tmp_path)
    dirs = [_AnalyzeVaspdir(tmp_path / 'a', energy=-1.0)]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(format='csv')
    assert analyze(args) == 0
    df = pd.read_csv(io.StringIO(capsys.readouterr().out))
    for field in mrf_analyze.ALL_FIELDS:
        if field in ('dir', 'incar_group'):
            continue
        assert field in df.columns


def test_analyze_fields_all(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """--fields ALL selects the full field set."""
    monkeypatch.chdir(tmp_path)
    dirs = [_AnalyzeVaspdir(tmp_path / 'a', energy=-1.0)]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(fields=['ALL'], format='json')
    assert analyze(args) == 0
    records = json.loads(capsys.readouterr().out)
    for field in mrf_analyze.ALL_FIELDS:
        if field in ('dir', 'incar_group'):
            continue
        assert field in records[0]


def test_analyze_exclude_fields(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """--exclude-fields removes a field from the report."""
    monkeypatch.chdir(tmp_path)
    dirs = [_AnalyzeVaspdir(tmp_path / 'a', energy=-1.0)]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(
        fields=['energy', 'max_force'],
        exclude_fields=['max_force'], format='csv')
    assert analyze(args) == 0
    df = pd.read_csv(io.StringIO(capsys.readouterr().out))
    assert 'energy' in df.columns
    assert 'max_force' not in df.columns


@pytest.mark.parametrize('fmt', ['csv', 'json', 'orgtbl'])
def test_analyze_machine_formats(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        fmt: _AnalyzeFormat) -> None:
    """csv/json/orgtbl each bypass the rich table renderer."""
    monkeypatch.chdir(tmp_path)
    dirs = [_AnalyzeVaspdir(tmp_path / 'a', energy=-1.0)]
    _patch_read_vaspdirs(monkeypatch, dirs)
    args = _make_args(fields=['energy'], format=fmt)
    assert analyze(args) == 0
    out = capsys.readouterr().out
    if fmt == 'csv':
        df = pd.read_csv(io.StringIO(out), dtype=str)
        assert df['energy'].tolist() == ['-1.00000']
    elif fmt == 'json':
        records = json.loads(out)
        assert records[0]['energy'] == '-1.00000'
    else:  # orgtbl
        assert '|' in out
        assert 'energy' in out


def test_analyze_exclude_pattern(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """--exclude filters directories before any field is read."""
    monkeypatch.chdir(tmp_path)
    keep = _AnalyzeVaspdir(tmp_path / 'keep', energy=-1.0)
    skip = _AnalyzeVaspdir(tmp_path / 'skip_me', energy=-2.0)
    _patch_read_vaspdirs(monkeypatch, [keep, skip])
    args = _make_args(fields=['energy'], format='json', exclude='skip_me')
    assert analyze(args) == 0
    records = json.loads(capsys.readouterr().out)
    assert [r['dir'] for r in records] == ['keep']


def test_analyze_empty(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """No VASP directories produce no output and exit 0."""
    monkeypatch.chdir(tmp_path)
    _patch_read_vaspdirs(monkeypatch, [])
    args = _make_args(fields=['energy'], format='table')
    assert analyze(args) == 0
    assert capsys.readouterr().out == ''
