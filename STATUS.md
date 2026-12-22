# Status

## Run again from this repository (22 December 2026)
All benchmarks, including the long polymer runs (100 min in total). They gave the same numbers as before; the results in `results/` come from these runs.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `boss.py report` was not part of this test.

## In progress (22 December 2026)
The PDF was not built again since `bubble_raft`, `crack_kalthoff2000`, `step_driver1985` and `channel_moser1999` were added. Still running:
- `channel_moser1999`: LES at Re_tau 392 and our own DNS at Re_tau 178 (`dns.py`, `dns.sh`).

## Open
- Logo: gas, mesh, crack, heat, in `logo/`; not checked against existing trademarks yet.
- Next benchmark: Sedov blast with MFEM's Laghos (exact solution). It has to be compiled.
