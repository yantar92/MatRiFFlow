#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>

# prepare_vasp_fixtures.sh - regenerate a converged VASP fixture
#
# Copies a real, converged VASP run into tests/fixtures/<dest-name>/,
# storing large output files gzip-compressed and excluding files that
# cannot be redistributed (POTCAR, vdw_kernel.bindat) under the VASP
# license.
#
# Usage:
#   scripts/prepare_vasp_fixtures.sh <source-vasp-directory> [dest-name]
#
# dest-name defaults to "vasp_converged".  Run once per fixture; for
# example, generate a converged relaxation fixture with:
#
#   scripts/prepare_vasp_fixtures.sh \
    #       ~/helios/.../00.Na/Na.mp-127...ENCUT.550 \
    #       vasp_converged_relax

set -euo pipefail

SRC="${1:?usage: $0 <source-vasp-directory> [dest-name]}"
DEST_NAME="${2:-vasp_converged}"
if [[ ! -d "$SRC" ]]; then
    echo "error: not a directory: $SRC" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO_ROOT/tests/fixtures/$DEST_NAME"
mkdir -p "$DEST"

# Small text files stored uncompressed (readable in the repo).
for f in INCAR POSCAR KPOINTS CONTCAR OSZICAR; do
    if [[ ! -f "$SRC/$f" ]]; then
        echo "error: missing required file: $SRC/$f" >&2
        exit 1
    fi
    cp "$SRC/$f" "$DEST/$f"
done

# Large output files stored gzip-compressed.  ``-n`` omits the
# filename/timestamp so regenerating from identical sources is
# byte-for-byte reproducible.
for f in OUTCAR vasprun.xml; do
    if [[ ! -f "$SRC/$f" ]]; then
        echo "error: missing required file: $SRC/$f" >&2
        exit 1
    fi
    gzip -n -c "$SRC/$f" > "$DEST/$f.gz"
done

cat <<EOF
Wrote fixture to $DEST

Intentionally excluded (VASP license, must not be committed):
  POTCAR            (pseudopotentials)
  vdw_kernel.bindat (distributed VASP kernel file)

Commit the resulting .gz files:
  git add tests/fixtures/$DEST_NAME
EOF
#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>

# prepare_vasp_fixtures.sh - regenerate a converged VASP fixture
#
# Copies a real, converged VASP run into tests/fixtures/<dest-name>/,
# storing large output files gzip-compressed and excluding files that
# cannot be redistributed (POTCAR, vdw_kernel.bindat) under the VASP
# license.
#
# Usage:
#   scripts/prepare_vasp_fixtures.sh <source-vasp-directory> [dest-name]
#
# dest-name defaults to "vasp_converged".  Run once per fixture; for
# example, generate a converged relaxation fixture with:
#
#   scripts/prepare_vasp_fixtures.sh \
    #       ~/helios/.../00.Na/Na.mp-127...ENCUT.550 \
    #       vasp_converged_relax

set -euo pipefail

SRC="${1:?usage: $0 <source-vasp-directory> [dest-name]}"
DEST_NAME="${2:-vasp_converged}"
if [[ ! -d "$SRC" ]]; then
    echo "error: not a directory: $SRC" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO_ROOT/tests/fixtures/$DEST_NAME"
mkdir -p "$DEST"

# Small text files stored uncompressed (readable in the repo).
for f in INCAR POSCAR KPOINTS CONTCAR OSZICAR; do
    if [[ ! -f "$SRC/$f" ]]; then
        echo "error: missing required file: $SRC/$f" >&2
        exit 1
    fi
    cp "$SRC/$f" "$DEST/$f"
done

# Large output files stored gzip-compressed.  ``-n`` omits the
# filename/timestamp so regenerating from identical sources is
# byte-for-byte reproducible.
for f in OUTCAR vasprun.xml; do
    if [[ ! -f "$SRC/$f" ]]; then
        echo "error: missing required file: $SRC/$f" >&2
        exit 1
    fi
    gzip -n -c "$SRC/$f" > "$DEST/$f.gz"
done

cat <<EOF
Wrote fixture to $DEST

Intentionally excluded (VASP license, must not be committed):
  POTCAR            (pseudopotentials)
  vdw_kernel.bindat (distributed VASP kernel file)

Commit the resulting .gz files:
  git add tests/fixtures/$DEST_NAME
EOF
