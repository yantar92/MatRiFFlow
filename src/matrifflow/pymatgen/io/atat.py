# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""This module implements helper functions to work with ATAT."""

import numpy as np
from pymatgen.core.periodic_table import DummySpecies
from pymatgen.core.structure import Structure
from matrifflow.pymatgen.core.structure import\
    MRFStructure, structure_strain, structure_distance, get_matched_structure


def check_volume_distortion(
        str_before: Structure,
        str_after: Structure,
        # 0.1 is what is done by ATAT in checkcell subroutine
        threshold: float = 0.1) -> bool:
    """Check whether lattice distortion between two structures is acceptable.

    The distortion is the norm of the engineering strain tensor.
    A distortion below ``threshold`` is considered acceptable.
    The default threshold follows ATAT's ``checkcell`` subroutine.

    Args:
        str_before: Initial structure.
        str_after: Deformed structure.
        threshold: Max allowed distortion (default: 0.1).

    Returns:
        bool: True if distortion is below threshold, False otherwise.
    """
    strain = structure_strain(str_before, str_after)
    return bool(np.linalg.norm(strain) < threshold)


def check_sublattice_flip(
        str_before: Structure,
        str_after: Structure,
        sublattice: Structure) -> bool:
    """Check whether the relaxed sublattice configuration is preserved.

    Returns True when ``str_after`` occupies the same sublattice
    configuration as ``str_before``, when compared against the
    reference ``sublattice``.

    Vacancies must be marked with a dummy species (e.g. X) in all
    arguments.  The scanned species (e.g. Li in an ATAT Li,Vac
    system) must keep its real element symbol; otherwise a flipped
    configuration is indistinguishable from the original.

    Args:
        str_before: Structure before relaxation.
        str_after: Structure after relaxation.
        sublattice: Full sublattice with all sites occupied (as in str.in).

    Returns:
        bool: True if the sublattice configuration is preserved.
    """
    # First, scale STR_AFTER lattice to fit STR_BEFORE and SUBLATTICE
    # Assume that STR_BEFORE and SUBLATTICE have the same lattices
    str_after_normalized = str_after.copy()
    str_after_normalized.lattice = str_before.lattice
    dist_relax = structure_distance(str_before, str_after_normalized)

    # Replace all species with X to compare with anonymous sublattice
    dist_sublattice = structure_distance(
        str_after_normalized, sublattice,
        # Compare specie-insensitively
        match_first=True,
        match_species=False)

    if np.isclose(dist_relax, dist_sublattice, rtol=0.001):
        return True
    return False


def fit_sublattice_to_structure(
        sublattice: Structure, structure: Structure) -> MRFStructure:
    """Adjust a reference sublattice to match a relaxed structure.

    Useful for building a new ``str.out`` when the structure has
    flipped away from the initial sublattice guess (see
    :func:`check_sublattice_flip`).  Use ``'X'`` dummy species in place
    of vacancies.

    Args:
        sublattice: Reference sublattice (as from str.in).
        structure: Relaxed structure with possible sublattice flip.

    Returns:
        Structure: Adjusted sublattice matching the relaxed structure.
    """
    structure = structure.copy()
    # Force the lattice to match.  Needed for get_matched_structure.
    structure.lattice = sublattice.lattice
    sublattice2 = get_matched_structure(
        structure, sublattice, match_species=False)
    for idx, site in enumerate(sublattice2):
        if idx < len(structure):
            site.species = structure[idx].species
        else:
            site.species = DummySpecies('X')
    # keep the original site order
    sublattice2 = get_matched_structure(sublattice, sublattice2, match_species=False)
    return sublattice2
