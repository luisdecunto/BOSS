# Status

Draft, 23 December 2026: 48 benchmarks, all but the two turbulence cases in two or more tools.

## Repeated elsewhere
- **Clean copy, same machine:** all environments created from `envs/`, every benchmark of 22 December run again, all numbers the same. Tested on Linux only (x86-64).
- **Fresh GitHub machines** (`.github/workflows/rerun.yml`): all benchmarks give the stored numbers, apart from tiny differences in a few flow cases (below a tenth of the limit). Not run there, because they take hours: `channel_moser1999`, and the GetFEM versions of `crack_kalthoff2000` and `flag_flapping`.
- **By another person:** not yet.

## Known differences without an explanation
- `channel_moser1999`: our direct simulation has 2.7 to 4.5 % too little friction in all seven runs. Grid, time step, solver accuracy and box size are not the reason. Other schemes and longer averaging are not tested.
- `reaction_front`: with the flow, the measured fronts are about half as fast relative to the liquid as calculated.
- `crack_injected`: the volume that we get from the published thickness profile is smaller than the injected volume. We may have misread the data; the authors have not been asked yet.
- `bubble_bhaga1981`: the bubble in the thinnest liquid is 15 % too slow, 14 % with a finer mesh.
- `thread_anna2001`: the polymer threads break too early.

- `rubber_balloon`: the sheet behaves as if it were about 10 % wider than stated in the paper.
- `fatigue_virkler1979`: the crack grows 9 to 16 % too early. The growth law comes from other sheets of the same alloy.
- `flag_flapping`: swings 1.5 to 4 % more than published. A finer mesh and shorter time steps removed only a small part of it.
- `drying_banana`: dries too fast at first and too slowly later, and the calculated slice cools down far too much at the start. The simple law of the paper for evaporation and the missing shrinkage are the likely reasons.

## Next
- Grains, the last topic without a benchmark.
- A real 3D flow around a cylinder.
- More comparisons with experiments: grains, microwave heating.
- The logo has not been checked against existing trademarks.
