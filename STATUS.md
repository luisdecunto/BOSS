# Status

Draft, 23 December 2026: 50 benchmarks, all but the two turbulence cases in two or more tools.

## Repeated elsewhere
- **Clean copy, same machine:** all environments created from `envs/`, every benchmark of 22 December run again, all numbers the same. Tested on Linux only (x86-64).
- **Fresh GitHub machines** (`.github/workflows/rerun.yml`): all benchmarks give the stored numbers, apart from tiny differences in a few flow cases (below a tenth of the limit). Not run there, because they take hours: `channel_moser1999`, and the GetFEM versions of `crack_kalthoff2000` and `flag_flapping`.
- **By another person:** not yet.

## A defect in our OpenFOAM installation, found on 23 December
OpenFOAM 2412 from conda-forge (build h946d6a9_1) gets one part of the friction term wrong in 3D and on wedge-shaped grids. In a plain square duct the pressure drop is 23 % too high (`duct_flow`). The cause is the compiler options `-O2 -ftree-vectorize` with GCC 13.3. The same source file, compiled without vectorization, is right (`lib/openfoam_repair`). A test on the grids of all our cases gives:
- **Not affected:** all flat 2D cases and `paste_pipe`.
- **Affected:** `bubble_bhaga1981` and `channel_moser1999`. All six bubbles have been repeated with the repair. They change by at most 2.6 % of the measured speed, and the slow one stays slow. The direct simulation of the channel changes a lot: its friction was 4.3 % too low for no known reason and is now 0.1 % off (uncertainty 0.9 %). The LES hardly changes. The run with the short time step has been repeated too: friction 1.2 % too low (3.7 % before), peak energy 7 % too low (20 % before).

## Known differences without an explanation
- `reaction_front`: with the flow, the measured fronts are about half as fast relative to the liquid as calculated.
- `crack_injected`: the volume that we get from the published thickness profile is smaller than the injected volume. We may have misread the data; the authors have not been asked yet.
- `bubble_bhaga1981`: the bubble in the thinnest liquid is 16 % too slow, 14 % with a finer mesh. The defect in OpenFOAM is not the reason.
- `thread_anna2001`: the polymer threads break too early.
- `rubber_balloon`: the sheet behaves as if it were about 10 % wider than stated in the paper.
- `fatigue_virkler1979`: the crack grows 9 to 16 % too early. The growth law comes from other sheets of the same alloy.
- `flag_flapping`: swings 1.5 to 4 % more than published. A finer mesh and shorter time steps removed only a small part of it.
- `drying_banana`: dries too fast at first and too slowly later, and the calculated slice cools down far too much at the start. The simple law of the paper for evaporation and the missing shrinkage are the likely reasons.

## Next
- **Refinement:** `python boss.py refine` repeats a benchmark on a coarser grid (`benchmarks/grids.yaml`), `refine --finer` on a finer one (`grids_finer.yaml`), and stores how far every number moves (`grid.json`). The slow ones run on GitHub (`.github/workflows/grids.yml`, list in `.github/grids.txt`, results on the branch `grid-results`, taken over with `boss.py merge`). Mostly only the cells change, not the time steps. No other grid for `channel_moser1999` and the FEniCSx version of `dambreak_martin1952`.
- Grains, the last topic without a benchmark.
- More comparisons with experiments: grains, microwave heating.
- The logo has not been checked against existing trademarks.
