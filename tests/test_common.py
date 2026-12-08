# MIT License
#
# Copyright (c) 2024-2026 Inverse Materials Design Group
#
# Author: Ihor Radchenko <yantar92@posteo.net>
#
# This file is a part of MatRiFFlow package
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""Tests for matrifflow.common."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from typing import Any, Union, assert_type

import numpy as np
from numpy.typing import NDArray

import pytest

from matrifflow.common import groupby_cmp, require_type, short_path


def test_require_type_preserves_identity() -> None:
    """Narrowing returns the original object without copying it."""
    value: object = [1, 2]
    assert require_type(value, list) is value


def test_require_type_accepts_subclasses() -> None:
    """Runtime type checks accept subclasses of the expected class."""
    assert require_type(True, int) is True


def test_require_type_rejects_wrong_type() -> None:
    """An incorrect type assumption raises when assertions are enabled."""
    with pytest.raises(AssertionError):
        require_type('not an integer', int)


def test_require_type_optimized() -> None:
    """Optimized Python returns the original value without checking its type."""
    result = subprocess.run(
        [sys.executable, '-O', '-c',
         'from matrifflow.common import require_type; '
         + 'value = object(); '
         + 'raise SystemExit(0 if require_type(value, int) is value else 1)'],
        capture_output = True, text = True, check = False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('value', 'expected_type'), [
    ([1, 2], list[int]),
    ([], list[int]),
    ([True], list[int]),
    ((1, 2), tuple[int, ...]),
    ((), tuple[int, ...]),
    ([1, 2], Sequence[int]),
    ((1, 2), Sequence[int]),
    ([[1], []], list[list[int]]),
    ((1, 'two'), tuple[int, str]),
    ((), tuple[()]),
    ([1, 2.5], list[int | float]),
    ([1, 2.5], list[Union[int, float]]),
    ((object(), 2), tuple[Any, int]),
    (np.array([1.0]), NDArray[np.float64]),
    (np.array([1], dtype=np.int32), NDArray[np.integer[Any]]),
    (np.array([], dtype=np.float64), NDArray[np.float64]),
    (np.array(['text']), NDArray[Any]),
    ((np.array([1.0]), [1, 2.5]), tuple[NDArray[np.float64], list[int | float]]),
])
def test_require_type_sequences(value: object, expected_type: type[object]) -> None:
    """Sequence checks preserve identity and accept matching elements."""
    assert require_type(value, expected_type) is value


@pytest.mark.parametrize(('value', 'expected_type'), [
    ((1, 2), list[int]),
    ([1, 2], tuple[int, ...]),
    ([1, 'wrong'], list[int]),
    ((1, 'wrong'), tuple[int, ...]),
    ([1, 'wrong'], Sequence[int]),
    ([[1], ['wrong']], list[list[int]]),
    ((1,), tuple[int, str]),
    ((1, 'two', 3), tuple[int, str]),
    ((1, 2), tuple[int, str]),
    ((1,), tuple[()]),
    ([1, 'wrong'], list[int | float]),
    (np.array([1], dtype=np.int64), NDArray[np.float64]),
    (np.array([1.0], dtype=np.float32), NDArray[np.float64]),
    (np.array([1.0]), NDArray[np.integer[Any]]),
    ([1.0], NDArray[np.float64]),
    ([np.array([1], dtype=np.int64)], list[NDArray[np.float64]]),
])
def test_require_type_bad_sequences(value: object, expected_type: type[object]) -> None:
    """Wrong containers and elements fail the type assumption."""
    with pytest.raises(AssertionError):
        require_type(value, expected_type)


@pytest.mark.parametrize('expected_type', [
    np.ndarray[tuple[int], np.dtype[np.float64]],
])
def test_require_type_unsupported_generics(expected_type: type[object]) -> None:
    """Unsupported generic forms fail explicitly instead of checking only origin."""
    with pytest.raises(TypeError, match='Unsupported NumPy shape annotation'):
        require_type(object(), expected_type)


def test_require_type_checks_every_item() -> None:
    """An invalid last item is always rejected, including inside mappings."""
    values: list[object] = [1] * 99 + ['wrong']
    with pytest.raises(AssertionError, match='item 99'):
        require_type(values, list[int])
    with pytest.raises(AssertionError):
        require_type({'values': values}, dict[str, list[int]])


def test_require_type_mapping_identity() -> None:
    """Typeguard supports mappings without rebuilding them."""
    value: object = {'values': [1, 2]}
    assert require_type(value, dict[str, list[int]]) is value


def test_require_type_sequence_inference() -> None:
    """The expected generic determines the static return type."""
    value: object = [1, 2]
    assert_type(require_type(value, list[int]), list[int])
    assert_type(require_type(value, Sequence[int]), Sequence[int])
    assert_type(require_type((1, 2), tuple[int, ...]), tuple[int, ...])
    assert_type(require_type([[1]], list[list[int]]), list[list[int]])
    assert_type(require_type((1, 'two'), tuple[int, str]), tuple[int, str])
    assert_type(require_type([1, 2.5], list[int | float]), list[int | float])
    assert_type(
        require_type(np.array([1.0]), np.ndarray[tuple[Any, ...], np.dtype[np.float64]]),
        NDArray[np.float64])


def test_require_type_sequence_optimized() -> None:
    """Optimization skips container and element checks entirely."""
    result = subprocess.run(
        [sys.executable, '-O', '-c',
         'from matrifflow.common import require_type; '
         + 'value = object(); '
         + 'from numpy.typing import NDArray; '
         + 'import numpy as np; '
         + 'assertions = [list[int], tuple[int, ...], dict[str, int], '
         + 'tuple[int, str], list[int | float], NDArray[np.float64]]; '
         + 'raise SystemExit(0 if all(require_type(value, t) is value '
         + 'for t in assertions) else 1)'],
        capture_output = True, text = True, check = False)
    assert result.returncode == 0, result.stderr


def test_groupby_cmp_groups_equivalent() -> None:
    """Equivalent items are grouped together regardless of position."""
    assert groupby_cmp([1, 2, 3, 1, 2], lambda a, b: a == b) == \
        [[1, 1], [2, 2], [3]]


def test_groupby_cmp_all_distinct() -> None:
    """Items that never compare equal each get their own group."""
    assert groupby_cmp([1, 2, 3], lambda a, b: a == b) == [[1], [2], [3]]


def test_groupby_cmp_empty() -> None:
    """An empty input yields no groups."""
    assert groupby_cmp([], lambda a, b: a == b) == []


def test_groupby_cmp_custom_equality() -> None:
    """The caller-supplied comparison decides group membership."""
    result = groupby_cmp([1, 2, 3, 4], lambda a, b: a % 2 == b % 2)
    assert result == [[1, 3], [2, 4]]


def test_groupby_cmp_title_function() -> None:
    """title_function is invoked once per item with the item itself."""
    calls: list = []
    groupby_cmp([1, 2], lambda a, b: a == b, title_function=calls.append)
    assert calls == [1, 2]


def test_short_path_returns_basename() -> None:
    """The final path component is returned for compact logging."""
    assert short_path("/net/storage/.../relax.2") == "relax.2"


def test_short_path_empty_name_falls_back() -> None:
    """A path whose final component is empty returns the full path."""
    assert short_path(".") == "."
