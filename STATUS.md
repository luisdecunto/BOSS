# Status

Draft, 31 December 2026: 88 benchmarks, all but the two turbulence cases in two or more tools.

## Repeated elsewhere
- **Clean copy, same machine:** all environments created from `envs/`, every benchmark of 22 December run again, all numbers the same. Tested on Linux only (x86-64).
- **Fresh GitHub machines** (`.github/workflows/rerun.yml`): all benchmarks give the stored numbers, apart from tiny differences in a few flow cases (below a tenth of the limit) and one number in `glass_wavy_crack` (the swing of the wave just above its threshold, 0.8 % with GetFEM and 0.9 % with FEniCSx, limit 5 %; there it reacts to the smallest rounding). The newest ones (`dented_ball`, `soap_film`, `lid_cavity`, `squeeze_flow`, `peristalsis`, `stretched_sheet`, `silo_mankoc2007` with LAMMPS) give exactly the stored numbers there. `swirl_decay`, and the silo with Chrono, were calculated there only once. `channel_moser1999` ran there once: the averaged models and the LES give the stored numbers, the direct simulation gives slightly other averages (by more than 0.5 %; how much was not kept), as turbulence does. Not run there, because they take hours: the GetFEM versions of `crack_kalthoff2000` and `flag_flapping`.
- **By another person:** not yet.

## A defect in our OpenFOAM installation, found on 23 December
OpenFOAM 2412 from conda-forge (build h946d6a9_1) gets one part of the friction term wrong in 3D and on wedge-shaped grids. In a plain square duct the pressure drop is 23 % too high (`duct_flow`). The cause is the compiler options `-O2 -ftree-vectorize` with GCC 13.3. The same source file, compiled without vectorization, is right (`lib/openfoam_repair`). A test on the grids of all our cases gives:
- **Not affected:** all flat 2D cases and `paste_pipe`.
- **Affected:** `bubble_bhaga1981` and `channel_moser1999`. All six bubbles have been repeated with the repair. They change by at most 2.6 % of the measured speed, and the slow one stays slow. The direct simulation of the channel changes a lot: its friction was 4.3 % too low for no known reason and is now 0.1 % off (uncertainty 0.9 %). The LES hardly changes. The run with the short time step has been repeated too: friction 1.2 % too low (3.7 % before), peak energy 7 % too low (20 % before).

## Published numbers that look wrong
- `chladni_plate`: in Leissa's table for a free square plate, two of 19 tones (65.3680 and 173.6954) do not exist in any of our three tools, and one (281.11) is missing.
- `organ_pipe`: many books give 0.6133 radii for the extra length of an open pipe. The exact solution and both tools give 0.6127, as Aarts and others found in 2026.
- `plate_eddy_team7`: the lists of currents, see below.

## Known differences without an explanation
- `reaction_front`: with the flow, the measured fronts are about half as fast relative to the liquid as calculated. The lighter product explains about a fifth of it (tested on 24 December), the rest is open.
- `crack_injected`: the volume that we get from the published thickness profile is smaller than the injected volume. We may have misread the data; the authors have not been asked yet.
- `bubble_bhaga1981`: the bubble in the thinnest liquid is 16 % too slow. Found on 24 December: it tears off its rim as a ring, which the real bubble does not do. The main part alone is 9 % too slow. The rim is thinner than a cell; a grid 1.5 times finer did not cure it.
- `thread_anna2001`: the polymer threads break too early. The grid is a part of it: with finer cells polymer 1 breaks later and later (19.7, 21.8, 25.1, measured 29 to 37.5), and this has not settled.
- `rubber_balloon`: the sheet behaves as if it were about 10 % wider than stated in the paper.
- `fatigue_virkler1979`: the crack grows 9 to 16 % too early. The growth law comes from other sheets of the same alloy.
- `flag_flapping`: swings 1.5 to 4 % more than published. A finer mesh and shorter time steps removed only a small part of it.
- `crack_holes`: in the second test the real crack curls into the middle hole at the very end. Ours passes it at 0.05 to 0.09 inches and runs on.
- `plate_eddy_team7`: the published table seems to have its currents for the top and the bottom of the plate swapped, and their times do not fit. With both changed, three of four lists fit within 2 %. The bottom at 50 Hz is 24 % off.
- `glass_wavy_crack`: where the snaking begins fits the paper within 3 %. The grown wave is 18 % longer than in its drawing, and in the weaker glass it swings 8 % less.
- `flag_heat`: the pumping effort with the flapping flag is 9 % below the paper. The flag of the paper swings 10 % further than in the original benchmark and in our runs, which explains about half of it.
- `drying_banana`: dries too fast at first and too slowly later, and the calculated slice cools down far too much at the start. The law of the paper for evaporation causes the cooling. Shrinkage, which we suspected, is not the reason: with it the slice dries far too fast (tested on 24 December). Most likely water moves more slowly in drier fruit.
- `capillary_wave`: with oil and water the wave of OpenFOAM fades 14 % too slowly on 64 cells, and 27 % on 32. It is the grid. Aphros does not get this wave to swing at all; we may be using it wrongly.
- `steel_team13`: the scalar potential (GetFEM) gives 4 to 10 % too much magnetism on 315,000 unknowns and comes down only slowly with finer cells. The vector potential (FEniCSx) is within 1 % with half as many.
- On finer grids these numbers still move by more than their limit: `capillary_wave` with OpenFOAM (fading, 7 to 8 %), `falling_slinky` with Chrono (plastic Slinky, 3 %), `yoshimura_core` with GetFEM (forces after the snap with the core, 2 %). `paste_box` does not converge on the finer grid at the thickest paste, in both tools.
- `peristalsis`: at a Reynolds number of 100 the paper finds much more fluid in small, ring-shaped boluses than we do (33 % against 3 % at one point), while the flow agrees to 1.3 %. Both our tools agree, also on a finer grid. We do not know how the paper measures a ring.
- `stretched_sheet`: at 25 to 35 % stretch the measured wrinkles are lower than ours, by up to a fifth of the largest height. The calculation in the paper has the same gap.
- `yoshimura_core`: with GetFEM and the widest gap the height of a diamond moves by 28 % on a coarser mesh (limit 10 %); the finer run did not get far enough. For the narrowest gap the count at 1 % lies on the edge of the limit (8.4 % off, 10.0 % with finer cells). Also, over a narrow core the diamonds merge when the cylinder is pushed far together (8.9 to 7 around at a gap of 2.4 %). In the experiment of Seffen and Stott (2014) their number stays the same, perhaps because of friction, which we leave out.

## Mesh and time
`python bloss.py time` measures time and memory of every run on one machine, one after the other, and `time --coarser` and `--finer` do the same on the other grids. The results are in `benchmarks/CASE/cost.json`. Each page and each report section shows them next to the accuracy, and draws error against time where a tool was timed on two grids. Times are good to about 20 %. `yoshimura_core` and `channel_moser1999` have times noted by hand. The longest runs were measured on GitHub's machines (`.github/workflows/times.yml`), each one alone. Ten known runs show that those need 0.64 to 0.99 times as long as ours, in the middle 0.7. `cost.json` names the machine.

## Do the numbers depend on the grid?
Every benchmark, and nearly every number, was calculated on a second, coarser or finer grid. More than nine out of ten move by less than their limit. These do not:
- `blast_sedov`: highest density behind the shock in OpenFOAM (2.8 %, limit 1 %). In Laghos it has settled (0.2 %).
- `grain_column`: how far the grains run (7 to 12 % between 4000 and 8000 grains, another 9 to 10 % with 16000, mean of three runs, limit 5 %). It is measured to the last grain, so it depends on chance and keeps growing with the number of grains. The distance that holds 95 % of the grains is settled (3 to 4 %), but the paper does not give it.
- `channel_moser1999`: the peak energy of the fluctuations in our direct simulation (12 %, limit 5 %, only a coarser grid tried; it also varies by chance from run to run). The LES moves by just under the limit with every grid, always towards the published values.
- `thread_anna2001`: breaking of the polymer threads (polymer 1: 15 %, limit 10 %; the finer the grid, the later it breaks, so closer to the measurement). A grid finer still gives no answer: the calculation breaks down soon after the plates stop.

Count on 31 December: of 907 numbers, 890 have a second grid (710 a finer one, 180 only a coarser one), 876 of them move by less than their limit and 14 by more. 17 have no second grid: `grain_column` and `silo_mankoc2007` with Chrono, `yoshimura_core` with the thinner wall, and a few in `duct_flow`, `soft_contact_friction` and `dambreak_martin1952`.

A run on another grid that changes a number by more than half counts as broken and is not used (`bloss.py refine` says REJECTED). This caught two runs that had become unstable or had stopped early.

## Next
- **Refinement:** `python bloss.py refine` repeats a benchmark on a coarser grid (`benchmarks/grids.yaml`), `refine --finer` on a finer one (`grids_finer.yaml`), and stores how far every number moves (`grid.json`). The slow ones run on GitHub (`.github/workflows/grids.yml`, list in `.github/grids.txt`, results on the branch `grid-results`, taken over with `bloss.py merge`). Mostly only the cells change, not the time steps. No other grid for the FEniCSx version of `dambreak_martin1952`.
- More comparisons with experiments: microwave heating of real food.
- The logo has not been checked against existing trademarks.
