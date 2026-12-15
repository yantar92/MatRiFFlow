# Features

A VASP calculation can converge to a structure that is physically
implausible or inconsistent with what you intended to simulate.
MatRiFFlow can scan thousands of calculations and flag potential
anomalies for review. It works with existing outputs from your own
scripts or workflow manager.

## Spot anomalies even in converged runs

[`mrf status`](cli.md#mrf-status) reports diagnostic warnings alongside
job status and convergence. These include warnings about large atomic
displacements and changes in symmetry. See
[Monitor](quickstart.md#7-monitor) in the Quickstart.

## Compare results across many calculations

[`mrf analyze`](cli.md#mrf-analyze) summarizes energies, forces, and
structural changes across a VASP directory tree. It groups calculations
by INCAR settings and labels unreliable or unconverged energies instead
of displaying a number. Use [`mrf diff`](cli.md#mrf-diff) to see which
INCAR settings differ or which runs relaxed to the same structure.

## Experiment with existing calculations

Use [`mrf derive`](cli.md#mrf-derive) to try a different setup without
rebuilding the inputs from scratch. The original run stays intact, so
you can use it as a baseline.

[`mrf create`](cli.md#mrf-create) generates VASP inputs from a starting
structure. [`mrf run`](gorun.md) submits VASP jobs to Slurm.
