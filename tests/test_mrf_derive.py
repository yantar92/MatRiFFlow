# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.pymatgen.cli.mrf_derive."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from unittest.mock import create_autospec

import pytest
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import Kpoints

import matrifflow.pymatgen.cli.mrf_derive as mrf_derive
from matrifflow.common import require_type


def _make_structure() -> Structure:
    """A small Na/C structure with a known cubic lattice (a=4.0)."""
    return Structure(
        Lattice.cubic(4.0),
        ["Na", "Na", "C", "C"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )


## _str_to_bool


@pytest.mark.parametrize("value", ["true", "1", "yes", "True", "YES"])
def test_str_to_bool_true(value: str) -> None:
    """Recognised truthy strings convert to True."""
    assert mrf_derive._str_to_bool(value) is True


@pytest.mark.parametrize("value", ["false", "0", "no", "False", "NO"])
def test_str_to_bool_false(value: str) -> None:
    """Recognised falsey strings convert to False."""
    assert mrf_derive._str_to_bool(value) is False


def test_str_to_bool_invalid() -> None:
    """An unrecognised string raises an argparse type error."""
    with pytest.raises(argparse.ArgumentTypeError, match="Invalid boolean"):
        mrf_derive._str_to_bool("maybe")


## _validate_potcar_pair


def test_validate_potcar_pair_element_only() -> None:
    """A bare element symbol (e.g. C:C) is a valid potential name."""
    mrf_derive._validate_potcar_pair("C", "C")


def test_validate_potcar_pair_suffix() -> None:
    """An element with a _suffix (Li_sv) is valid."""
    mrf_derive._validate_potcar_pair("Li", "Li_sv")


def test_validate_potcar_pair_wrong_element() -> None:
    """A symbol that does not start with the element is rejected."""
    with pytest.raises(ValueError, match="does not start with"):
        mrf_derive._validate_potcar_pair("Li", "Na_sv")


def test_validate_potcar_pair_missing_underscore() -> None:
    """A suffix without the _ separator is rejected."""
    with pytest.raises(ValueError, match="not a valid potential name"):
        mrf_derive._validate_potcar_pair("Li", "LiPBE")


## Recording fake for MRFDerivedInputSet


@dataclass(eq = False)
class _FakeInputSet:
    """Keep the original constructor arguments and mutable subcommand state.

    Attributes:
        structure (Structure | None): Source structure, if the handler needs one.
        kwargs (dict[str, object]): Explicit options, without constructor defaults.
        name (str): Output directory suffix assigned by the handler.
        prev_kpoints (Kpoints | None): Explicit mesh, if supplied.
    """

    structure: Structure | None
    kwargs: dict[str, object]
    name: str = ''
    prev_kpoints: Kpoints | None = None

    @property
    def incar_overrides(self) -> dict[str, object]:
        """Return the INCAR settings explicitly passed by the subcommand."""
        return require_type(self.kwargs['user_incar_settings'], dict[str, object])


def _patch_inputset(
        monkeypatch: pytest.MonkeyPatch,
        structure: Structure | None=None) -> list[_FakeInputSet]:
    """Patch the constructor with an autospec and return its live list of fake instances."""
    records: list[_FakeInputSet] = []

    def make_inputset(**kwargs: object) -> _FakeInputSet:
        """Record one input set per constructor call, excluding dataclass copies."""
        inputset = _FakeInputSet(structure, kwargs)
        records.append(inputset)
        return inputset

    constructor = create_autospec(mrf_derive.MRFDerivedInputSet, side_effect = make_inputset)
    monkeypatch.setattr(mrf_derive, 'MRFDerivedInputSet', constructor)
    return records


def _ns(**kwargs: object) -> argparse.Namespace:
    """Build a Namespace with the common derive args pre-filled."""
    defaults: dict[str, object] = {"input_directory": ".", "inherit_prev_incarpy": False}
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


## add_args


def test_add_args_registers_subcommands() -> None:
    """Every subcommand is registered with its func_derive default."""
    parser = argparse.ArgumentParser()
    mrf_derive.add_args(parser)

    cases = [
        ([".", "fix", "{'Na': [True, True, True]}"], mrf_derive.fix),
        ([".", "incar", "ENCUT:520"], mrf_derive.incar),
        ([".", "potcar", "Li:Li_sv"], mrf_derive.potcar),
        ([".", "supercell", "2x2x2"], mrf_derive.supercell),
        ([".", "functional", "PBE"], mrf_derive.functional),
        ([".", "relax", "RELAX_POS"], mrf_derive.relax),
        ([".", "kpoints", "--grid", "1x1x5"], mrf_derive.kpoints),
        ([".", "strain"], mrf_derive.strain),
        ([".", "perturb"], mrf_derive.perturb),
        ([".", "scf"], mrf_derive.scf),
        ([".", "insert", "Li"], mrf_derive.insert),
        ([".", "ins", "Li"], mrf_derive.insert),
        ([".", "del", "Na"], mrf_derive.delete),
        ([".", "fill", "--uniq_sites", "a", "b"], mrf_derive.fill),
        ([".", "neb", "target_dir"], mrf_derive.neb),
        ([".", "neb_diffusion", "--diffusion_points", "a", "b"], mrf_derive.neb_diffusion),
        ([".", "atat", "str.out", "--kpoints", "1000"], mrf_derive.atat),
    ]
    for argv, func in cases:
        args = parser.parse_args(argv)
        assert args.func_derive is func, argv


def test_add_args_input_directory_positional() -> None:
    """The input_directory positional precedes the subcommand."""
    parser = argparse.ArgumentParser()
    mrf_derive.add_args(parser)
    args = parser.parse_args(["some_dir", "scf"])
    assert args.input_directory == "some_dir"
    assert args.func_derive is mrf_derive.scf


## perturb


def test_perturb_calls_structure_perturb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Perturb forwards distance/frac_tol and names the output dir."""
    records = _patch_inputset(monkeypatch, structure=_make_structure())
    perturb = create_autospec(mrf_derive.structure_perturb, return_value=None)
    monkeypatch.setattr(mrf_derive, "structure_perturb", perturb)

    args = _ns(distance=0.2, frac_tol=0.4)
    result = mrf_derive.perturb(args)

    perturb.assert_called_once_with(
        structure=records[0].structure, distance=0.2, frac_tol=0.4, min_distance=None
    )
    assert records[0].name == "PERTURB.0.2"
    assert result["inputsets"] == [records[0]]


## functional


def test_functional_sets_name_and_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Functional passes the choice through and names the output dir."""
    records = _patch_inputset(monkeypatch)
    result = mrf_derive.functional(_ns(functional_type="optB88-vdW"))
    assert records[0].kwargs.get("functional") == "optB88-vdW"
    assert records[0].name == "optB88-vdW"
    assert result["inputsets"] == [records[0]]


## supercell


def test_supercell_scales_and_rescales(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supercell scales the structure and sets the k-point density."""
    records = _patch_inputset(monkeypatch, structure=_make_structure())
    args = _ns(supercell_size="2x1x1", kpoint_density=8000)
    result = mrf_derive.supercell(args)

    assert records[0].kwargs.get("user_kpoints_settings") == {"grid_density": 8000}
    assert records[0].structure is not None
    assert len(records[0].structure) == 8  # 4 * 2 * 1 * 1
    assert records[0].name == "2x1x1"
    assert result["inputsets"] == [records[0]]


## kpoints


def test_kpoints_grid_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """--grid builds an explicit Kpoints from the grid string."""
    records = _patch_inputset(monkeypatch)
    args = _ns(grid="1x1x5", density=10000)
    result = mrf_derive.kpoints(args)

    assert "user_kpoints_settings" not in records[0].kwargs
    assert records[0].prev_kpoints == Kpoints(kpts=[(1, 1, 5)])
    assert records[0].name == "KPOINTS.1x1x5"
    assert result["inputsets"] == [records[0]]


def test_kpoints_density_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without --grid, the density is passed to the inputset."""
    records = _patch_inputset(monkeypatch)
    args = _ns(grid=None, density=8000)
    result = mrf_derive.kpoints(args)

    assert records[0].kwargs.get("user_kpoints_settings") == {"grid_density": 8000}
    assert records[0].name == "KPOINTS.8000"
    assert result["inputsets"] == [records[0]]


## scf


def test_scf_sets_static_incar(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCF sets the static-calculation INCAR overrides."""
    records = _patch_inputset(monkeypatch)
    result = mrf_derive.scf(_ns())

    assert records[0].kwargs.get("user_incar_settings") == {
        "NSW": 0, "IBRION": -1, "ISMEAR": -5,
        "IMAGES": None, "SPRING": None,
    }
    assert records[0].name == "SCF"
    assert result["inputsets"] == [records[0]]


## relax


def test_relax_position_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Position-only relaxation maps ISIF and sets the relax overrides."""
    records = _patch_inputset(monkeypatch)
    args = _ns(isif="RELAX_POS", auto_encut=False)
    result = mrf_derive.relax(args)

    overrides = records[0].incar_overrides
    assert overrides["ISTART"] == 0
    assert overrides["NSW"] == 500
    assert overrides["IBRION"] == 2
    assert overrides["ISIF"] == 2
    assert overrides["EDIFF"] == pytest.approx(1e-6)
    assert overrides["EDIFFG"] == pytest.approx(-0.01)
    assert "ENCUT" not in overrides
    assert records[0].name == "relax.RELAX_POS"
    assert result["inputsets"] == [records[0]]


def test_relax_auto_encut_shape_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shape/volume relaxation bumps ENCUT to 550 and warns."""
    records = _patch_inputset(monkeypatch)
    args = _ns(isif="RELAX_POS_SHAPE_VOL", auto_encut=True)
    with pytest.warns(UserWarning, match="Shape/volume relaxation"):
        mrf_derive.relax(args)

    overrides = records[0].incar_overrides
    assert overrides["ENCUT"] == 550.0


def test_relax_auto_encut_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed shape/volume relaxation sets ENCUT to 500 and warns."""
    records = _patch_inputset(monkeypatch)
    args = _ns(isif="RELAX_POS", auto_encut=True)
    with pytest.warns(UserWarning, match="Shape and volume are fixed"):
        mrf_derive.relax(args)

    overrides = records[0].incar_overrides
    assert overrides["ENCUT"] == 500.0


## incar


def test_incar_sets_and_unsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """PARAM:VALUE pairs become overrides; VALUE=None removes a tag."""
    records = _patch_inputset(monkeypatch)
    args = _ns(parameters=["ENCUT:520", "ISMEAR:None"])
    result = mrf_derive.incar(args)

    assert records[0].kwargs.get("user_incar_settings") == {
        "ENCUT": "520", "ISMEAR": None,
    }
    assert records[0].name == "ENCUT.520,ISMEAR.None"
    assert result["inputsets"] == [records[0]]


def test_incar_no_parameters_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A None parameters value warns and produces a copy."""
    records = _patch_inputset(monkeypatch)
    args = _ns(parameters=None)
    with pytest.warns(UserWarning, match="No INCAR settings"):
        mrf_derive.incar(args)
    assert records[0].kwargs.get("user_incar_settings") == {}


## potcar


@pytest.mark.parametrize(('parameters', 'symbols', 'name'), [
    (['Na:Na_sv', 'C:C'], ['Na_sv', 'C'], 'POTCAR.Na.Na_sv,C.C'),
    (['Na:Na_sv'], ['Na_sv', 'C_h'], 'POTCAR.Na.Na_sv'),
])
def test_potcar_sets_config(
        tmp_path: Path,
        parameters: list[str],
        symbols: list[str],
        name: str) -> None:
    """Explicit POTCAR choices replace only the requested inherited symbols."""
    _make_structure().to(filename=tmp_path / 'POSCAR')
    (tmp_path / 'INCAR.toml').write_text('[POTCAR]\nNa = "Na"\nC = "C_h"\n')
    args = _ns(input_directory=str(tmp_path), parameters=parameters)

    with pytest.warns(UserWarning, match='without VASP output'):
        inputset, = mrf_derive.potcar(args)['inputsets']

    assert inputset.potcar_symbols == symbols
    assert inputset.name == name


def test_potcar_empty_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """No POTCAR settings warns and uses the bare POTCAR suffix."""
    records = _patch_inputset(monkeypatch)
    args = _ns(parameters=[])
    with pytest.warns(UserWarning, match="No POTCAR settings"):
        mrf_derive.potcar(args)
    assert records[0].name == "POTCAR"


def test_potcar_missing_colon_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An override without a colon is rejected."""
    _patch_inputset(monkeypatch)
    with pytest.raises(ValueError, match="Invalid POTCAR setting"):
        mrf_derive.potcar(_ns(parameters=["LiLi_sv"]))


def test_potcar_empty_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty POTCAR value is rejected."""
    _patch_inputset(monkeypatch)
    with pytest.raises(ValueError, match="Empty POTCAR value"):
        mrf_derive.potcar(_ns(parameters=["Li:"]))


## fix


def test_fix_applies_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constraints are applied to matching species."""
    structure = _make_structure()
    records = _patch_inputset(monkeypatch, structure=structure)
    args = _ns(
        constraints="{'Na': [True, True, True], 'C': [False, False, False]}",
        discard_previous=False,
    )
    result = mrf_derive.fix(args)

    na_sites = [s for s in structure if s.specie.symbol == "Na"]
    c_sites = [s for s in structure if s.specie.symbol == "C"]
    assert all(
        s.properties["selective_dynamics"] == [True, True, True] for s in na_sites
    )
    assert all(
        s.properties["selective_dynamics"] == [False, False, False] for s in c_sites
    )
    assert records[0].name == "selective_dynamics"
    assert result["inputsets"] == [records[0]]


def test_fix_bad_syntax_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-dict string raises a parse error."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    args = _ns(constraints="not a dict", discard_previous=False)
    with pytest.raises(ValueError, match="Could not parse constraints"):
        mrf_derive.fix(args)


def test_fix_non_dict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A parseable but non-dict literal is rejected."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    args = _ns(constraints="[1, 2, 3]", discard_previous=False)
    with pytest.raises(ValueError, match="Could not parse constraints"):
        mrf_derive.fix(args)


def test_fix_wrong_length_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A constraint list of the wrong length is rejected."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    args = _ns(constraints="{'Na': [True, True]}", discard_previous=False)
    with pytest.raises(ValueError, match="Invalid constraint format for Na"):
        mrf_derive.fix(args)


def test_fix_keeps_existing_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constraints on non-target species are kept (with a warning)."""
    structure = _make_structure()
    # Pre-existing constraint on a C site (index 2), which the new
    # constraints dict does not mention, so it must be kept.
    structure[2].properties["selective_dynamics"] = [False, False, False]
    _patch_inputset(monkeypatch, structure=structure)
    args = _ns(
        constraints="{'Na': [True, True, True]}",
        discard_previous=False,
    )
    with pytest.warns(UserWarning, match="Keeping previous"):
        mrf_derive.fix(args)
    # Na sites pick up the new constraint; the C site's is untouched.
    na_sites = [s for s in structure if s.specie.symbol == "Na"]
    c_sites = [s for s in structure if s.specie.symbol == "C"]
    assert all(
        s.properties["selective_dynamics"] == [True, True, True] for s in na_sites
    )
    assert c_sites[0].properties["selective_dynamics"] == [False, False, False]


def test_fix_discard_previous(monkeypatch: pytest.MonkeyPatch) -> None:
    """--discard_previous clears constraints on non-target species."""
    structure = _make_structure()
    # Same pre-existing constraint as the keep test, but discard_previous
    # must now clear it instead of keeping it.
    structure[2].properties["selective_dynamics"] = [False, False, False]
    _patch_inputset(monkeypatch, structure=structure)
    args = _ns(
        constraints="{'Na': [True, True, True]}",
        discard_previous=True,
    )
    mrf_derive.fix(args)
    na_sites = [s for s in structure if s.specie.symbol == "Na"]
    c_sites = [s for s in structure if s.specie.symbol == "C"]
    assert all(
        s.properties["selective_dynamics"] == [True, True, True] for s in na_sites
    )
    assert c_sites[0].properties["selective_dynamics"] is None


## strain


def _strain_args(**over: str | int | list[bool]) -> argparse.Namespace:
    """Build strain arguments with unchanged default lattice parameters."""
    base: dict[str, str | int | list[bool] | None] = dict(
        input_directory=".",
        inherit_prev_incarpy=False,
        selective_dynamics=None,
        amin="100%", amax="100%", asteps=1,
        bmin="100%", bmax="100%", bsteps=1,
        cmin="100%", cmax="100%", csteps=1,
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_strain_percent_multi_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Percent values are converted to relative strain and enumerated."""
    records = _patch_inputset(monkeypatch, structure=_make_structure())
    args = _strain_args(amin="98%", amax="100%", asteps=2)
    result = mrf_derive.strain(args)

    outputs = result["inputsets"]
    assert [o.name for o in outputs] == [
        "strain.a.-0.02.c.0.00",
        "strain.c.0.00",
    ]
    assert outputs[0].structure.lattice.a == pytest.approx(3.92)
    assert outputs[1].structure.lattice.a == pytest.approx(4.0)
    # The original inputset structure is not mutated.
    assert records[0].structure is not None
    assert records[0].structure.lattice.a == pytest.approx(4.0)


def test_strain_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    """Absolute values are normalised by the initial lattice parameter."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    args = _strain_args(amin="8.0", amax="8.0", asteps=1)
    result = mrf_derive.strain(args)

    outputs = result["inputsets"]
    assert outputs[0].name == "strain.a.1.00.c.0.00"
    assert outputs[0].structure.lattice.a == pytest.approx(8.0)


def test_strain_selective_dynamics(monkeypatch: pytest.MonkeyPatch) -> None:
    """--selective-dynamics is applied to every site before straining."""
    structure = _make_structure()
    _patch_inputset(monkeypatch, structure=structure)
    args = _strain_args(selective_dynamics=[True, False, True])
    mrf_derive.strain(args)

    for site in structure:
        assert site.properties["selective_dynamics"] == [True, False, True]


## delete


def test_delete_removes_species(monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching species are removed and the output dir is named."""
    structure = _make_structure()
    records = _patch_inputset(monkeypatch, structure=structure)
    args = _ns(what=["Na"])
    result = mrf_derive.delete(args)

    assert len(structure) == 2
    assert all(s.specie.symbol != "Na" for s in structure)
    assert records[0].name == "del.Na"
    assert result["inputsets"] == [records[0]]


def test_delete_missing_species_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deleting a species that is absent warns and keeps the structure."""
    structure = _make_structure()
    records = _patch_inputset(monkeypatch, structure=structure)
    args = _ns(what=["K"])
    with pytest.warns(UserWarning, match="Nothing was deleted"):
        mrf_derive.delete(args)
    assert len(structure) == 4
    assert records[0].name == "del.K"


## insert


# Insert options recorded by the transformer factory.
type _InsertOption = float | bool | list[bool] | None


class _FakeTransformer:
    """Record insert options and supply predetermined insertion results."""

    def __init__(
            self,
            atom: str,
            kwargs: dict[str, _InsertOption],
            structures: list[Structure]) -> None:
        """Store the insert options and the structures to return."""
        self.atom = atom
        self.kwargs = kwargs
        self._structures = structures

    def all_inserts(self, structure: Structure, limit: int | None = None) -> list[Structure]:
        """Return the test structures without performing an insertion search."""
        return self._structures


def _patch_transformer(
        monkeypatch: pytest.MonkeyPatch,
        structures: list[Structure]) -> list[_FakeTransformer]:
    """Replace InsertMoleculeTransformation and collect the fake transformers."""
    instances: list[_FakeTransformer] = []

    def make_transformer(
            atom: str,
            **kwargs: _InsertOption) -> _FakeTransformer:
        """Create and record a fake transformer."""
        transformer = _FakeTransformer(atom, kwargs, structures)
        instances.append(transformer)
        return transformer

    monkeypatch.setattr(mrf_derive, "InsertMoleculeTransformation", make_transformer)
    return instances


def test_insert_write_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Insert writes one inputset per returned structure."""
    host = _make_structure()
    _patch_inputset(monkeypatch, structure=host)
    structures = [_make_structure(), _make_structure()]
    instances = _patch_transformer(monkeypatch, structures)

    args = _ns(atom="Li", limit=5, step=0.5, step_noise=0.1,
               threshold=0.75, no_matcher=False, count=False,
               multithread=False)
    result = mrf_derive.insert(args)

    assert instances[0].atom == "Li"
    assert instances[0].kwargs["step"] == 0.5
    assert instances[0].kwargs["step_noise"] == 0.1
    assert instances[0].kwargs["proximity_threshold"] == 0.75
    assert instances[0].kwargs["selective_dynamics"] == [True, True, True]
    assert "matcher" not in instances[0].kwargs
    assert [i.name for i in result["inputsets"]] == ["ins.Li.0", "ins.Li.1"]


def test_insert_no_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-matcher passes matcher=None to the transformation."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    instances = _patch_transformer(monkeypatch, [_make_structure()])

    args = _ns(atom="Li", limit=None, step=None, step_noise=None,
               threshold=0.75, no_matcher=True, count=False,
               multithread=False)
    mrf_derive.insert(args)

    assert instances[0].kwargs["matcher"] is None


def test_insert_count_prints(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """--count prints the number of structures and writes nothing."""
    _patch_inputset(monkeypatch, structure=_make_structure())
    _patch_transformer(monkeypatch, [_make_structure(), _make_structure()])

    args = _ns(atom="Li", limit=None, step=None, step_noise=None,
               threshold=0.75, no_matcher=False, count=True,
               multithread=False)
    result = mrf_derive.insert(args)

    assert capsys.readouterr().out.strip() == "2"
    assert result["inputsets"] == []


## derive (orchestrator)


class _DeriveInputSet:
    """Minimal inputset stand-in for the derive() orchestrator."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.written: str | None = None

    def write_input(self, output_dir: str | None = None, **kw: object) -> None:
        """Record where the input set would be written."""
        self.written = output_dir


class _DeriveResult(TypedDict):
    """Result supplied to the derive orchestrator.

    Attributes:
        inputsets (list[_DeriveInputSet]): Input sets to write, in dispatch order.
    """

    inputsets: list[_DeriveInputSet]


def _derive_args(
        input_dir: Path,
        *,
        func_derive: Callable[[argparse.Namespace], _DeriveResult]=lambda _: {'inputsets': []},
        **over: bool | str | None) -> argparse.Namespace:
    """Build derive arguments with an injectable subcommand callback."""
    base = argparse.Namespace(
        input_directory=str(input_dir),
        force_running=False,
        output=None,
        output_prefix=None,
        subdir=None,
        overwrite_output="True",
        func_derive = func_derive,
    )
    for key, value in over.items():
        setattr(base, key, value)
    return base


def test_derive_missing_input_dir(tmp_path: Path) -> None:
    """A non-existent input directory is rejected."""
    args = _derive_args(tmp_path / "nope")
    with pytest.raises(ValueError, match="Input path does not exist"):
        mrf_derive.derive(args)


def test_derive_refuses_running(tmp_path: Path) -> None:
    """A RUNNING file blocks the run unless forced."""
    (tmp_path / "RUNNING").write_text("")
    args = _derive_args(tmp_path)
    with pytest.raises(IOError, match="RUNNING"):
        mrf_derive.derive(args)


def test_derive_force_running(tmp_path: Path) -> None:
    """--force_running bypasses the RUNNING check."""
    (tmp_path / "RUNNING").write_text("")
    ins = _DeriveInputSet("SCF")
    args = _derive_args(tmp_path, force_running=True,
                        func_derive=lambda a: {"inputsets": [ins]})
    assert mrf_derive.derive(args) == 0
    assert ins.written is not None


def test_derive_empty_output(tmp_path: Path) -> None:
    """An empty --output is rejected."""
    ins = _DeriveInputSet("SCF")
    args = _derive_args(tmp_path, output="",
                        func_derive=lambda a: {"inputsets": [ins]})
    with pytest.raises(ValueError, match="--output cannot be empty"):
        mrf_derive.derive(args)


@pytest.mark.parametrize(
    ('overrides', 'expected'),
    [({}, 'run.SCF'),
     ({'output': 'out'}, 'out'),
     ({'output_prefix': 'pre_'}, 'pre_SCF'),
     ({'subdir': 'sub'}, os.path.join('run.SCF', 'sub'))],
    ids=['default', 'explicit-output', 'prefix', 'subdir'],
)
def test_derive_single_output_path(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        overrides: dict[str, str],
        expected: str) -> None:
    """Output options select the destination of a single derived input set."""
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.chdir(tmp_path)
    ins = _DeriveInputSet("SCF")
    args = _derive_args(
        run, func_derive=lambda a: {'inputsets': [ins]}, **overrides)
    assert mrf_derive.derive(args) == 0
    assert ins.written == expected


def test_derive_multiple_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiple inputsets are written under --output/<prefix><name>."""
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.chdir(tmp_path)
    ins1 = _DeriveInputSet("SCF")
    ins2 = _DeriveInputSet("relax.X")
    args = _derive_args(run, output="out",
                        func_derive=lambda a: {"inputsets": [ins1, ins2]})
    assert mrf_derive.derive(args) == 0
    assert ins1.written == os.path.join("out", "run.SCF")
    assert ins2.written == os.path.join("out", "run.relax.X")


@pytest.fixture
def nonempty_derive_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An input run and occupied output directory for overwrite-policy tests."""
    run = tmp_path / "run"
    run.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "file").write_text("x")
    monkeypatch.chdir(tmp_path)
    return run


def test_derive_overwrite(nonempty_derive_output: Path) -> None:
    """A non-empty output dir is overwritten (with a warning) by default."""
    ins = _DeriveInputSet('SCF')
    args = _derive_args(nonempty_derive_output, output='out',
                        func_derive=lambda a: {'inputsets': [ins]})
    with pytest.warns(UserWarning, match="Overwriting"):
        assert mrf_derive.derive(args) == 0
    assert ins.written == "out"


def test_derive_skip_non_empty(nonempty_derive_output: Path) -> None:
    """overwrite_output=False skips a non-empty output dir."""
    ins = _DeriveInputSet("SCF")
    args = _derive_args(nonempty_derive_output, output="out", overwrite_output="False",
                        func_derive=lambda a: {"inputsets": [ins]})
    with pytest.warns(UserWarning, match="Skipping"):
        assert mrf_derive.derive(args) == 0
    assert ins.written is None
