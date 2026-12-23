# Status

Draft, 23 December 2026: 45 benchmarks, all but the two turbulence cases in two or more tools.

## Repeated elsewhere
- **Clean copy, same machine:** all environments created from `envs/`, every benchmark of 22 December run again, all numbers the same. Tested on Linux only (x86-64).
- **Fresh GitHub machines** (`.github/workflows/rerun.yml`): all benchmarks give the stored numbers, apart from tiny differences in a few flow cases (below a tenth of the limit). Not run there, because they take hours: `channel_moser1999`, and the GetFEM versions of `crack_kalthoff2000` and `flag_flapping`.
- **By another person:** not yet.

## Known differences without an explanation
- `channel_moser1999`: our direct simulation has 2.7 to 4.5 % too little friction in all seven runs. Grid, time step, solver accuracy and box size are not the reason. Other schemes and longer averaging are not tested.
- `reaction_front`: with the flow, the measured fronts are about half as fast relative to the liquid as calculated.
- `crack_injected`: the volume that we get from the published thickness profile is smaller than the injected volume. We may have misread the data; the authors have not been asked yet.
- `crack_wet_gel`: our factor for a standing crack differs from the one in the abstract of Hui et al. 2013; we have not seen the full paper.
- `bubble_bhaga1981`: the bubble in the thinnest liquid is about 9 % too slow.
- `thread_anna2001`: the polymer threads break too early.

## Next
- Grains and fatigue, the two topics without a benchmark.
- More comparisons with experiments: drying of food, microwave heating.
- A finer mesh for `flag_flapping`.
- The logo has not been checked against existing trademarks.
