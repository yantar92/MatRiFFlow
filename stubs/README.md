# Local type stubs

Pyright finds these [partial stub packages](https://typing.python.org/en/latest/spec/distributing.html#partial-stub-packages)
through `extraPaths` in [pyproject.toml](../pyproject.toml). They are not part of
MatRiFFlow's runtime packages. Each `py.typed` file contains `partial` so Pyright
uses the installed library for modules without a local stub. A local `.pyi`
replaces the corresponding module for type checking, not just individual names.

## alive-progress

In alive-progress 3.3.0, `create_config()` attaches `set_global` and `reset`
to the function it returns. The root stub describes these methods and the
`disable` and `file` options used by the tests and CLI. It reuses the installed
`alive_bar` and `alive_it` definitions. Remove the stub when upstream types
cover `config_handler.set_global`.

## ASE

ASE 3.29.0 uses bare `IO` in `ase.io.formats.NameOrFile`. The `ase.io`
stub specifies text and binary streams for `write` and keeps the other
exports visible. After upgrading ASE, check the writer signature and
`ase.io` exports. Remove the stub when importing `write` no longer
produces `reportUnknownVariableType` in `tests/test_adapters_mace.py`.

## pymatgen

The `pymatgen` and `pymatgen-core` distributions share a namespace. With
pymatgen 2026.5.4 and pymatgen-core 2026.8.30, the only `py.typed` marker is
at the namespace root. Pyright 1.1.411 resets marker lookup at namespace
boundaries. The declaration-free `__init__.pyi` files at the root and in
`analysis`, `ext` and `io` let Pyright recognize the marker without copying
class definitions. Keep these files even though they declare no names.

FIXME: Work with pymatgen and pymatgen-core upstream to ship `py.typed` in
the packages each distribution owns, below the shared namespace boundaries.
After upgrading, remove `pymatgen-stubs/` temporarily and run `pyright --warnings`
from the repository root. Retire the workaround once Pyright recognizes the
installed annotations without it.

## scikit-learn

The MACE adapter splits a list of ASE atoms objects into training and
validation lists. The local `train_test_split` signature preserves the list
element type. It does not describe NumPy arrays or DataFrames.

When upgrading scikit-learn, compare the stub with the installed
`sklearn.model_selection.train_test_split` signature and check the re-exports
against `sklearn.model_selection.__all__`. The stub must keep the other public
names visible. Remove it when upstream types preserve the list element type.
