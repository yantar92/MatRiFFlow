# MatRiFFlow conventions

## License headers

Use SPDX headers instead of copying the [MIT license](LICENSE) into Python
files, type stubs and shell scripts. Keep the shebang first when present.
For example:

```text
# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
```

Use the file's actual copyright years and holder. Preserve existing author
credits. If the copyright information is unknown, do not invent it.
Keep the full license text in `LICENSE`.

## Structure classes

Use `Structure` for `pymatgen.core.structure.Structure` and `MRFStructure` for
`matrifflow.pymatgen.core.structure.MRFStructure`. Do not alias one to the
other. Use `MRFStructure` when reading ATAT files such as `str.out`.
