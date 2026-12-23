# Status

## Run again from this repository (22 December 2026)
All benchmarks, including the long polymer runs (100 min in total). They gave the same numbers as before; the results in `results/` come from these runs.

## Install test (22 December 2026)
Fresh copy of the repository, all seven environments created from `envs/`, one or more benchmarks run in each: `cavity_resonance` (MFEM), `pores_sangani1982` and `viscoelastic_cylinder` (FEniCSx), `crack_centre` and `plate_vibration_buckling` (code_aster), `sloshing_tank` (OpenFOAM), `soft_contact_friction` (GetFEM), `coupled_heat` (preCICE). All give the stored results.
Tested on Linux only (x86-64). `boss.py report` was not part of this test.

## In progress (23 December 2026)
- `cylinder_vortices`: second tool OpenFOAM done. Lift 3.4 % low with 22k cells, 1.7 % with 49k cells and half the time step.
- `foam_rising_yazhgur2016`: second tool GetFEM done, same numbers as FEniCSx, so the gap to the experiment is the model's.
- `melting_wax`: second tool OpenFOAM done, 7 to 8 % behind the experiment like FEniCSx.
- `crack_kalthoff2000`: second tool GetFEM done, crack leaves at 72 degrees on an irregular mesh. Not run on GitHub (over an hour there).
- `flag_flapping`: second tool GetFEM done, same as FEniCSx to 3 to 4 digits. Not run on GitHub (hours there).
- With one tool: `step_driver1985` and `channel_moser1999` stay with OpenFOAM.
- `blast_sedov`: second tool OpenFOAM done. Shock 0.4 % too far out, peak 12.5 % too low.
- `viscoelastic_cylinder`: second tool GetFEM done, within 0.02 %.
- `sloshing_tank`: second tool MFEM done, within 0.1 %.
- `eddy_current_bar`: second tool MFEM, within 0.001 %.
- `crack_wet_gel`: new and complete, growing crack within 0.8 % of Noselli et al. 2016, standing crack within 0.15 % of the exact value, both tools nearly identical. GitHub gives the same. Open: which case Hui et al. 2013 solve (their factor differs from ours; paper not accessible).
- `flag_steady`: now also coupled with preCICE (FEniCSx liquid, GetFEM beam), within 1.1 % of the published values. On GitHub the first version failed without an error (GetFEM accuracy, see its case file); fixed, now the same there.
- `reaction_front`: new and complete. Exact limits within 0.2 %, FEniCSx and MFEM the same to 0.001 %. Against the flow within 6 % of the measurements in the two wider tubes, 15 % in the thinnest; with the flow the measured fronts are only half as fast relative to the liquid, not explained. GitHub: 19 of 19 numbers the same, together with `radiation_fin`.
- `radiation_fin`: new and complete, both tools within 0.06 %.
- `drying_slice` and `magnet_wire` on GitHub: 22 of 22 numbers are the stored ones.
- `magnet_wire`: new and complete, both tools within 0.06 %.
- `drying_slice`: new and complete, both tools within 0.1 %.
- GitHub reran `bubble_bhaga1981`, `thread_anna2001`, `crack_porous` and `crack_injected`: 43 of 43 numbers are the stored ones (two moved by less than a tenth of the limit). Only `channel_moser1999` has never run there: it takes too long.
- `crack_porous`: new, exact limits. Followed up by `crack_wet_gel`.
- `crack_injected`: new and complete (oil injected into gelatin). Open question for the authors of the paper: two thirds of the injected oil does not show in the measured thickness.
- Automatic rerun on GitHub (`.github/workflows/rerun.yml`): the quick set passes, 107 of 107 numbers are the stored ones. Some runs failed at random: on machines with a special network card, MPI in FEniCSx stops at the start. `boss.py` now allows plain network only (UCX_TLS). The benchmarks hit by this have to run again.
- Clean install: fresh clone, empty home, all environments created as in the README, then every benchmark run again and compared with `boss.py same`. Found so far: the OpenFOAM environment had no Python of its own (fixed).
- `channel_moser1999`: closed. Our direct simulation has 2.7 to 4.5 % too little friction in all seven runs. Grid, time step, solver accuracy and box size are not the reason. An earlier line here said that a shorter time step helps; with the fine grid it does not (3.7 %), and the difference was within the uncertainty. Left to test: other schemes, longer averaging.

## Open
- Logo: gas, mesh, crack, heat, in `logo/`; not checked against existing trademarks yet.
- Next: drying of real food, microwave heating (papers chosen); then shear-thinning and yield-stress liquids.
