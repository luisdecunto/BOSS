# Status

## Run again from this repository (22 December 2026)
All benchmarks, including the long polymer runs (100 min in total). They gave the same numbers as before; the results in `results/` come from these runs.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `boss.py report` was not part of this test.

## In progress (23 December 2026)
- `crack_porous`: new, exact limits. Next step: papers on cracks in porous solids (Carrier and Granet 2012, Lai et al. 2015).
- `crack_injected`: new and complete (oil injected into gelatin). Open question for the authors of the paper: two thirds of the injected oil does not show in the measured thickness.
- `bubble_bhaga1981`: corrected in FEniCSx, liquids b and d are 2 and 10 % too slow (before 23 and 39 %). Aphros is given up here, see the case.
- Automatic rerun on GitHub (`.github/workflows/rerun.yml`): the quick set passes, 107 of 107 numbers are the stored ones. Some runs failed at random: on machines with a special network card, MPI in FEniCSx stops at the start. `boss.py` now allows plain network only (UCX_TLS). The benchmarks hit by this have to run again.
- Clean install: fresh clone, empty home, all environments created as in the README, then every benchmark run again and compared with `boss.py same`. Found so far: the OpenFOAM environment had no Python of its own (fixed).
- `thread_anna2001`: starting height from the radius, no fitted stretch. Oil finished in FEniCSx and GetFEM (agree within 0.3 %), polymer 1 finished, polymer 2 running. After that: results, report, video.
- `channel_moser1999`: our direct simulation has 4 % too little friction, and so does a coarser one. Solving each step more exactly does not change it (4.5 %). A box twice as wide neither (3.6 %). A box twice as long neither (4.3 %). A time step three times shorter helps (2.7 %). Last run: the fine grid with the short time step (`dns_best`).

## Open
- Logo: gas, mesh, crack, heat, in `logo/`; not checked against existing trademarks yet.
- Next: drying, microwave heating (papers chosen); then shear-thinning and yield-stress liquids.
