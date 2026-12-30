# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Tests for matrifflow.pymatgen.io.atat."""

from __future__ import annotations

import numpy as np
from pymatgen.core.lattice import Lattice
from pymatgen.core.periodic_table import DummySpecies
from pymatgen.core.structure import Structure

from matrifflow.pymatgen.io.atat import (
    check_sublattice_flip,
    check_volume_distortion,
    fit_sublattice_to_structure,
)


def _sublattice() -> Structure:
    """A two-site Li/X sublattice used across the ATAT tests."""
    return Structure(
        Lattice.cubic(4.0), ["Li", DummySpecies("X")],
        [[0, 0, 0], [0.5, 0, 0]])


# --- check_volume_distortion -------------------------------------------------


def test_check_volume_distortion_accepts_small_strain() -> None:
    """A small lattice distortion is below the default threshold."""
    sublattice = _sublattice()
    deformed = sublattice.apply_strain([0.02, 0, 0], inplace=False)
    assert check_volume_distortion(sublattice, deformed)


def test_check_volume_distortion_rejects_large_strain() -> None:
    """A large lattice distortion exceeds the default threshold."""
    sublattice = _sublattice()
    deformed = sublattice.apply_strain([0.30, 0, 0], inplace=False)
    assert not check_volume_distortion(sublattice, deformed)


def test_check_volume_distortion_threshold_override() -> None:
    """A custom threshold changes the accept/reject decision."""
    sublattice = _sublattice()
    deformed = sublattice.apply_strain([0.30, 0, 0], inplace=False)
    assert check_volume_distortion(sublattice, deformed, threshold=0.5)


# --- check_sublattice_flip ---------------------------------------------------


def test_check_sublattice_flip_preserved() -> None:
    """A slightly relaxed structure keeps its sublattice configuration."""
    sublattice = _sublattice()
    after = Structure(
        sublattice.lattice, ["Li", DummySpecies("X")],
        [[0.02, 0, 0], [0.5, 0.01, 0]])
    assert check_sublattice_flip(sublattice, after, sublattice)


def test_check_sublattice_flip_detected() -> None:
    """Swapping Li and the vacancy is detected as a flip."""
    sublattice = _sublattice()
    after = Structure(
        sublattice.lattice, ["Li", DummySpecies("X")],
        [[0.5, 0, 0], [0.0, 0, 0]])
    assert not check_sublattice_flip(sublattice, after, sublattice)


# --- fit_sublattice_to_structure --------------------------------------------


def test_fit_sublattice_to_structure_reassigns_species() -> None:
    """The fitted sublattice reflects the relaxed species configuration."""
    sublattice = _sublattice()
    flipped = Structure(
        sublattice.lattice, ["Li", DummySpecies("X")],
        [[0.5, 0, 0], [0.0, 0, 0]])
    fitted = fit_sublattice_to_structure(sublattice, flipped)
    assert isinstance(fitted[0].specie, DummySpecies)
    assert np.allclose(fitted[0].frac_coords, [0, 0, 0])
    assert fitted[1].species_string == "Li"
    assert np.allclose(fitted[1].frac_coords, [0.5, 0, 0])


def test_fit_sublattice_fills_missing_sites_with_dummy() -> None:
    """A relaxed structure with a vacancy gets the empty site filled with X."""
    sublattice = Structure(
        Lattice.cubic(4.0),
        ["Li", DummySpecies("X"), DummySpecies("X")],
        [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]])
    # Relaxed structure is missing the (0, 0.5, 0) site entirely.
    structure = Structure(
        Lattice.cubic(4.0), ["Li", DummySpecies("X")],
        [[0, 0, 0], [0.5, 0, 0]])

    fitted = fit_sublattice_to_structure(sublattice, structure)

    assert len(fitted) == 3
    assert fitted[0].species_string == "Li"
    assert np.allclose(fitted[0].frac_coords, [0, 0, 0])
    # The missing site is restored as an X dummy species.
    assert isinstance(fitted[2].specie, DummySpecies)
    assert np.allclose(fitted[2].frac_coords, [0, 0.5, 0])
