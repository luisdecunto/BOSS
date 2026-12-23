# Status

## Run again from this repository (22 December 2026)
All benchmarks, including the long polymer runs (100 min in total). They gave the same numbers as before; the results in `results/` come from these runs.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `boss.py report` was not part of this test.

## In progress (23 December 2026)
- `cylinder_vortices`: second tool OpenFOAM, in progress. Coarse grids give too much lift (1.28 with 3.5k cells, 1.16 with 14k cells, published 0.99 to 1.01); 57k cells are running, results missing until then.
- `drying_slice`: new and complete, both tools within 0.1 %.
- GitHub reran `bubble_bhaga1981`, `thread_anna2001`, `crack_porous` and `crack_injected`: 43 of 43 numbers are the stored ones (two moved by less than a tenth of the limit). Only `channel_moser1999` has never run there: it takes too long.
- `crack_porous`: new, exact limits. Next step: papers on cracks in porous solids (Carrier and Granet 2012, Lai et al. 2015).
- `crack_injected`: new and complete (oil injected into gelatin). Open question for the authors of the paper: two thirds of the injected oil does not show in the measured thickness.
- Automatic rerun on GitHub (`.github/workflows/rerun.yml`): the quick set passes, 107 of 107 numbers are the stored ones. Some runs failed at random: on machines with a special network card, MPI in FEniCSx stops at the start. `boss.py` now allows plain network only (UCX_TLS). The benchmarks hit by this have to run again.
- Clean install: fresh clone, empty home, all environments created as in the README, then every benchmark run again and compared with `boss.py same`. Found so far: the OpenFOAM environment had no Python of its own (fixed).
- `channel_moser1999`: our direct simulation has 4 % too little friction, and so does a coarser one. Solving each step more exactly does not change it (4.5 %). A box twice as wide neither (3.6 %). A box twice as long neither (4.3 %). A time step three times shorter helps (2.7 %). Last run: the fine grid with the short time step (`dns_best`).

## Open
- Logo: gas, mesh, crack, heat, in `logo/`; not checked against existing trademarks yet.
- Next: drying of real food, microwave heating (papers chosen); then shear-thinning and yield-stress liquids.
