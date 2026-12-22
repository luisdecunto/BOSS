<picture><source media="(prefers-color-scheme: dark)" srcset="logo/boss-logo-dark.svg"><img src="logo/boss-logo.svg" alt="BOSS" height="90"></picture>

# BOSS: Benchmarks for Open Source Simulation

How far can free simulation tools be pushed before they fail? This repository runs the same kind of problems in FEniCSx, GetFEM, code_aster, OpenFOAM, MFEM (with Laghos), preCICE and Aphros, and compares the results with exact solutions, published calculations and published experiments.

<table><tr><td width="50%"><img src="benchmarks/dambreak_martin1952/media/dambreak.gif" width="100%" alt="Dam break, with the measured front"><br>Dam break, with the measured front</td><td width="50%"><img src="benchmarks/impact_wilkins1973/media/impact.gif" width="100%" alt="Metal bars hit a wall, with the measured length"><br>Metal bars hit a wall, with the measured length</td></tr><tr><td width="50%"><img src="benchmarks/flag_flapping/media/flag.gif" width="100%" alt="Flag flapping in a flow"><br>Flag flapping in a flow</td><td width="50%"><img src="benchmarks/eddy_current_bar/media/induction.gif" width="100%" alt="Coil heating a steel bar"><br>Coil heating a steel bar</td></tr></table>

**All pictures and videos: [gallery](media/README.md).** **Report: [`report/report.pdf`](report/report.pdf)**. It is built from the stored results, so the tables always match the data.

## Which physics is covered
<img src="media/venn.png" width="620" alt="Venn diagram of the benchmarks in flow, solids, heat and electromagnetics">

Benchmarks per field and per combination. Red marks a gap. A benchmark counts for a field only if a result in that field was checked. The [grid of topics](media/topics.png) shows the gaps inside each field.

## Goal
A reference set for open simulation tools: what each one can do, how accurate it is, what it costs and where it fails. Every number is checked against a published reference, and failures are reported as openly as successes.

Later, a separate harness should let any AI agent choose and run the right tool for a problem, with these benchmarks as its test. That part is not built yet.

## Layout
| Place | Content |
|---|---|
| `benchmarks/<name>/case.yaml` | the benchmark: what it is, how to run it, reference values and their source, what failed |
| `benchmarks/<name>/<tool>/` | input for one tool; `results/` holds its stored results |
| `benchmarks/<name>/data/` | measurements from a paper, with source and table or figure number |
| `envs/`, `tools.yaml` | versions of the tools, and how each one is started |
| `lib/` | shared code (put on the path by `boss.py`) |
| `report/` | the PDF and what builds it |
| `media/` | gallery, and the script that draws the pictures and videos; the files are in `benchmarks/<name>/media/` |
| `logo/` | logo files (SVG, PNG) and the script that draws them |

## Use
```
micromamba create -f envs/fenicsx.yml          # one environment per tool you want to use
python boss.py list                            # all benchmarks
python boss.py run cavity_resonance fenicsx    # runs in work/, the stored results stay as they are
python boss.py check cavity_resonance --work   # compare this run with the reference
python boss.py check                           # compare all stored results
python boss.py same                            # does your machine give the stored numbers? compares all runs in work/
python boss.py media cavity_resonance          # pictures and videos of the last run
python boss.py report                          # tables, figures and PDF (needs Matplotlib and LaTeX)
```
`boss.py` needs Python 3.10 or newer with PyYAML and NumPy.

Some benchmarks borrow a second environment, for example to make a mesh or to read results: the OpenFOAM ones also need `fenicsx`, `soft_contact_friction` and `beam_bending` also need `getfem`, and `coupled_heat` needs the two `coupling-*` ones. Aphros and Laghos have no conda package: `bash envs/aphros.sh` (10 minutes) and `bash envs/laghos.sh` (30 minutes) build them. No micromamba? Set your own start commands in `tools.local.yaml`, see `tools.yaml`.

## Rules
1. Reference data comes from exact solutions or peer-reviewed papers, with the DOI in `report/references.bib` and the table or figure in `case.yaml`.
2. One limit for all benchmarks of a kind: 1 % (exact, other tool), 5 % (published calculation), 10 % (experiment). It is set in `boss.py`, not per case.
3. Every benchmark has a picture, and a video if something moves. Draw the experiment or the exact solution on top where possible.
4. Failures stay in: list them under `failures` in `case.yaml`.
5. No PDFs of papers and no copied figures.

## Adding a benchmark
Copy a folder, change `case.yaml`, run `python boss.py run <name> --keep`, then `python boss.py check <name>`. Add a drawing function to `media/draw.py` and run `python boss.py media <name>`. The keys of `case.yaml`:
`title`, `area`, `fields` and `topics` (for the overview, see `report/coverage.py`), `about`, `compared_with` (exact, published calculation, experiment, other tool), `references`, `input_from` (sources of material data, optional), `runs` (per tool: `steps`, `results`, `cost`), `checks` (`quantity`, `tool`, `value`, `reference` or `error: true`, `source`), `failures`, `notes`.
`value` and `reference` are numbers or short expressions on the result files, for example `r('tube_20')['collapse']`. A step runs in the tool's own environment, or in another one with `{fenicsx: command}`.

## Licence
- Code (scripts, `boss.py`, `lib/`, `envs/`, `case.yaml`): MIT, see `LICENSE`.
- Report, figures, stored results and our data tables: CC BY 4.0, see `LICENSE-CC-BY-4.0.txt`.
- The measurements in `benchmarks/*/data/` come from the papers named in each file; please cite those papers. The simulation tools have their own licences and are not included.

## State
See `STATUS.md`.
