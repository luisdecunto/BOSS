# Status

## Run again from this repository (22 December 2026)
All benchmarks except those in the next list. The results in `results/` come from these runs.

## Stored results from the earlier work, not yet run again from here
- `thread_anna2001`: the polymer runs (20 to 40 min each). The oil thread was run again.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `osss.py report` was not part of this test.

## Open
- Logo: mesh, crack, gas, heat, in `logo/`; not checked against existing trademarks yet.
- Impact: citation for the elastic constants of steel, copper and tantalum (aluminium and all densities are done).
- Next benchmark: Sedov blast with MFEM's Laghos (exact solution). It has to be compiled.
