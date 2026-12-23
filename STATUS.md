# Status

## Run again from this repository (22 December 2026)
All benchmarks, including the long polymer runs (100 min in total). They gave the same numbers as before; the results in `results/` come from these runs.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `boss.py report` was not part of this test.

## In progress (23 December 2026)
- `crack_injected`: new and complete (oil injected into gelatin). Open question for the authors of the paper: two thirds of the injected oil does not show in the measured thickness.
- `bubble_bhaga1981`: the bubble in FEniCSx slows down and dissolves (63 % left in liquid d), which explains the low speed. A stronger mobility delays this but does not stop it (77 to 82 % left). A conservative Allen-Cahn equation is being tested. The stored results are still the old ones. Aphros needs a 3D quarter of the bubble: with the real gas it blows up, with a gas 100 times thinner and lighter than the liquid it runs, about 10 s per step on 115k cells.
- Automatic rerun on GitHub (`.github/workflows/rerun.yml`): the quick set passes, 107 of 107 numbers are the stored ones. Some runs failed at random: on machines with a special network card, MPI in FEniCSx stops at the start. `boss.py` now allows plain network only (UCX_TLS). The benchmarks hit by this have to run again.
- Clean install: fresh clone, empty home, all environments created as in the README, then every benchmark run again and compared with `boss.py same`. Found so far: the OpenFOAM environment had no Python of its own (fixed).
- `thread_anna2001`: the paper gives an aspect ratio of 1 without saying whether of height to radius or to diameter. We took the diameter; the formula of the paper for the diameter at the stop (3.30 mm for the oil) fits the radius better (3.36 mm in our run, 3.52 mm with the diameter). The oil then breaks at 6.2 capillary times (measured 4.9, before 4.1). The polymer threads are being run again with half the height (`HEIGHT=.5`).
- `channel_moser1999`: our direct simulation has 4 % too little friction, and so does a coarser one. Solving each step more exactly does not change it (4.5 %). A box twice as wide neither (3.6 %). A box twice as long neither (4.3 %). A test with a time step three times shorter is running.

## Open
- Logo: gas, mesh, crack, heat, in `logo/`; not checked against existing trademarks yet.
- Next: drying, microwave heating (papers chosen); then shear-thinning and yield-stress liquids.
