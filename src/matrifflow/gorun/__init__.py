# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.
# Author: Ihor Radchenko <yantar92@posteo.net>


"""Slurm job submission helpers tailored for Inverse Materials Design group.

Supports:
    - VASP: ``gorun vasp`` (or plain ``gorun`` for backward compat)
    - MACE fine-tuning: ``gorun mace`` (or ``gorun-mace``)
    - ATAT cluster expansion: ``gorun-maps``, ``gorun-atat-local``

See https://www.oimalyi.org/ and https://yantar92.github.io/MatRiFFlow/
"""
