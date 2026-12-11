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


"""Common routines used across the sub-libraries."""
import importlib.metadata
import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, TypeVar, cast, get_args, get_origin

import numpy as np
from numpy.typing import DTypeLike, NDArray
from typeguard import (
    CollectionCheckStrategy, TypeCheckError, TypeCheckMemo, TypeCheckerCallable,
    check_type, checker_lookup_functions,
)

logger = logging.getLogger(__name__)

_T = TypeVar('_T')


def require_type(value: object, expected_type: type[_T]) -> _T:
    """Return VALUE narrowed to EXPECTED_TYPE without copying it.

    Typeguard checks nested containers, tuples, unions and mappings, with
    every collection item checked. A registered NumPy checker also checks
    array dtypes using numpy.issubdtype; array shapes are not checked and
    concrete shape annotations are unsupported.

    Type mismatches raise AssertionError. Under Python's optimization
    option (-O), all checks are skipped. This helper expresses type
    assumptions, not external input validation.
    """
    if __debug__:
        try:
            check_type(value, expected_type,
                       collection_check_strategy = CollectionCheckStrategy.ALL_ITEMS)
        except TypeCheckError as error:
            raise AssertionError(str(error)) from error
    return cast(_T, value)


def _numpy_checker_lookup(
        origin_type: object,
        args: tuple[Any, ...],
        extras: tuple[Any, ...]) -> TypeCheckerCallable | None:
    """Select the NumPy dtype checker for arrays and named NDArray aliases."""
    if origin_type is np.ndarray or origin_type is NDArray:
        return _check_numpy_array
    return None


def _check_numpy_array(
        value: object,
        origin_type: object,
        args: tuple[Any, ...],
        memo: TypeCheckMemo) -> None:
    """Check array identity and dtype without scanning or converting elements."""
    if not args:
        scalar_type = Any
    elif origin_type is NDArray and len(args) == 1:
        scalar_type = args[0]
    elif len(args) == 2 and (args[0] is Any or args[0] == tuple[Any, ...]):
        dtype_args = get_args(args[1])
        if get_origin(args[1]) is not np.dtype or len(dtype_args) != 1:
            raise TypeError('Unsupported NumPy dtype annotation')
        scalar_type = dtype_args[0]
    else:
        raise TypeError('Unsupported NumPy shape annotation; use Any or tuple[Any, ...]')

    if not isinstance(value, np.ndarray):
        raise TypeCheckError('is not a NumPy array')
    array = cast(NDArray[Any], value)
    if scalar_type is not Any and not np.issubdtype(
            array.dtype, cast(DTypeLike, get_origin(scalar_type) or scalar_type)):
        raise TypeCheckError(f'has dtype {array.dtype}, expected {scalar_type!r}')


# Typeguard uses a process-wide registry for custom type checkers.
checker_lookup_functions.insert(0, _numpy_checker_lookup)


def short_path(path: str | Path) -> str:
    """Return the final path component for compact log messages.

    gorun working directories live under long cluster mount points
    (e.g. ``/net/storage/.../generations.Li/.../relax.2``).  Repeating
    the full path on every line drowns out the useful information, so
    per-step messages only show the final component.  The working
    directory is announced once at the start of a run.
    """
    name = Path(path).name
    return name if name else str(path)


def package_version() -> str:
    """Return the installed MatRiFFlow distribution version.

    Console scripts are installed with distribution metadata, so the
    normal case returns the version declared in ``pyproject.toml``.  A
    source checkout imported without installation has no metadata; the
    returned ``'unknown'`` keeps ``--version`` usable there.
    """
    try:
        return importlib.metadata.version('MatRiFFlow')
    except importlib.metadata.PackageNotFoundError:
        return 'unknown'


def open_progress_bar(
        total: int | None,
        **options: Any) -> AbstractContextManager[Any]:
    """Open an alive-progress context."""
    import alive_progress

    # FIXME: remove the Any handle and suppression when upstream typing is released.
    # https://github.com/rsalmei/alive-progress/issues/306
    return alive_progress.alive_bar(total, **options)  # pyright: ignore[reportUnknownVariableType]


def configure_progress_output():
    """Send ``alive_progress`` output to stderr.

    ``alive_progress`` writes progress bars and their final receipt to
    stdout by default.  For CLI tools, stdout is reserved for actual
    results, so redirect progress to stderr.  This is a process-wide
    setting; call it once at each CLI entry point.
    """
    import sys
    import alive_progress

    # alive_progress attaches set_global to the config_handler function.
    getattr(cast(object, alive_progress.config_handler), 'set_global')(file=sys.stderr)


def suppress_spglib_warnings():
    """Silence spglib's raw C-level warnings.

    spglib prints internal retry diagnostics directly to stderr when
    symmetry detection needs several attempts (e.g. ``"spglib:
    ssm_get_exact_positions failed."``, ``"spglib: No point group was
    found"``).  They are harmless and duplicate the structured warnings
    surfaced by matrifflow's own diagnostics, but they interleave with
    rich tables and corrupt the display.

    spglib reads ``SPGLIB_WARNING`` on every call (see its
    ``warning_enabled``), so setting it at runtime is enough.  We use
    ``setdefault`` so a user who has already chosen a value keeps
    control; only the absent-key case is forced to ``OFF``.
    """
    import os
    os.environ.setdefault("SPGLIB_WARNING", "OFF")


def groupby_cmp(
        lst: Sequence[Any],
        cmp_eq: Callable[[Any, Any], bool],
        title_function: Callable[[Any], str] | None = None) -> list[list[Any]]:
    """Group elements of a list by pairwise equality.

    Each item is compared only against the first member of every existing
    group, so the number of ``cmp_eq`` calls is O(n * g), where ``g`` is
    the number of groups produced, instead of O(n^2) over group members.

    This is exact when ``cmp_eq`` is an equivalence relation (reflexive,
    symmetric, and transitive).  A non-transitive ``cmp_eq`` still works,
    but it is only compared against the first member of each group, so
    items that would match a later member but not the representative may
    be split into separate groups.

    Args:
        lst: List of elements to group.
        cmp_eq: Function that takes two elements and returns True if they
            should belong to the same group.  Ideally an equivalence
            relation; see above for the behavior when it is not
            transitive.
        title_function: Optional function that takes an element and returns
            a string used in log messages.  When None, "??" is logged.

    Returns:
        list[list]: List of grouped lists.  Each sublist contains elements
        that are pairwise equivalent according to cmp_eq.
    """
    groups: list[list[Any]] = []
    for item in lst:
        title = title_function(item) if title_function is not None else "??"
        for group in groups:
            if cmp_eq(item, group[0]):
                logger.debug('Appending %s to existing group', title)
                group.append(item)
                break
        else:
            logger.debug('Creating a new group for %s', title)
            groups.append([item])
    return groups


def deprecated_aliases(
        module_globals: dict[str, Any],
        **aliases: str) -> Callable[[str], Any]:
    """Return a module-level ``__getattr__`` resolving deprecated names.

    ``aliases`` maps each legacy name to the current name present in
    ``module_globals``.  Accessing a legacy name emits a
    :class:`DeprecationWarning` and returns the current object, so old
    ``IMD*`` / ``IMDG*`` class names keep working after the MatRiFFlow
    rename.

    Usage (at the bottom of a module)::

        __getattr__ = deprecated_aliases(globals(), IMDGVaspDir="MRFVaspDir")
    """
    import warnings

    def __getattr__(name: str) -> Any:
        if name in aliases:
            warnings.warn(
                f"{name} is deprecated; use {aliases[name]} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return module_globals[aliases[name]]
        raise AttributeError(
            f"module {module_globals['__name__']!r} has no attribute {name!r}"
        )

    return __getattr__
