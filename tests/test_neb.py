# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
"""Tests for native NetworkX allocation of NEB diffusion graphs."""

from unittest.mock import patch

import networkx as nx
import pytest
from pymatgen.core.structure import Structure

from matrifflow.pymatgen.diffusion.neb import NEB_Graph


@pytest.mark.parametrize('backend', [None, 'networkx'])
def test_native_backend(backend: str | None) -> None:
    """Native backend selection preserves graph initialization and operations."""
    graph = NEB_Graph(backend=backend)

    assert type(graph) is NEB_Graph
    assert graph.structures == []
    assert graph.jimage_idxs is None
    assert graph.multithread is False
    graph.add_edge(0, 1, distance=1.0)
    assert graph.has_edge(0, 1)


def test_default_backend() -> None:
    """Omitting backend selection preserves positional constructor arguments."""
    structures: list[Structure] = []
    graph = NEB_Graph(structures, [0], True)

    assert graph.structures is structures
    assert graph.jimage_idxs == [0]
    assert graph.multithread is True


@pytest.mark.parametrize('backend', ['cugraph', 'parallel', 'unknown'])
def test_reject_alternative_backend(backend: str) -> None:
    """Alternative backends fail explicitly without requiring backend packages."""
    with pytest.raises(ValueError, match='only the native NetworkX backend'):
        NEB_Graph(backend=backend)


def test_bypass_backend_dispatch() -> None:
    """Allocation never enters the inherited NetworkX backend dispatcher."""
    with patch.object(
            nx.MultiDiGraph, '__new__',
            side_effect=AssertionError('NetworkX backend dispatch must not run')) as dispatch:
        assert type(NEB_Graph()) is NEB_Graph
        assert type(NEB_Graph(backend='networkx')) is NEB_Graph
        dispatch.assert_not_called()
