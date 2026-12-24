<picture><source media="(prefers-color-scheme: dark)" srcset="logo/bloss-logo-dark.svg"><img src="logo/bloss-logo.svg" alt="BLOSS" height="90"></picture>

# BLOSS: Benchmark Library for Open Source Simulation

How far can free simulation tools be pushed before they fail? This repository runs the same kind of problems in FEniCSx, GetFEM, code_aster, OpenFOAM®, MFEM (with Laghos), preCICE, Aphros, LAMMPS, Chrono and CalculiX, and compares the results with exact solutions, published calculations and published experiments.

<table><tr><td width="50%"><img src="benchmarks/dambreak_martin1952/media/dambreak.gif" width="100%" alt="Dam break, with the measured front"><br>Dam break, with the measured front</td><td width="50%"><img src="benchmarks/impact_wilkins1973/media/impact.gif" width="100%" alt="Metal bars hit a wall, with the measured length"><br>Metal bars hit a wall, with the measured length</td></tr><tr><td width="50%"><img src="benchmarks/flag_flapping/media/flag.gif" width="100%" alt="Flag flapping in a flow"><br>Flag flapping in a flow</td><td width="50%"><img src="benchmarks/eddy_current_bar/media/induction.gif" width="100%" alt="Coil heating a steel bar"><br>Coil heating a steel bar</td></tr></table>

**All pictures and videos: [gallery](media/README.md).** **Report: [`report/report.pdf`](report/report.pdf)**. It is built from the stored results, so the tables always match the data.

## First finding: a broken package
OpenFOAM 2412 from conda-forge (build h946d6a9_1) gives wrong results in 3D without any warning. This package is built by conda-forge, not by OpenCFD Limited, and the source code of OpenFOAM is fine. Slow flow through a square duct needs 23 % too much pressure. The cause is two compiler options, `-O2 -ftree-vectorize`; the same source code compiled without vectorization is right. We noticed it because a benchmark did not reach its published value. With the repair, our turbulent channel went from 4.3 % too little friction to 0.1 %. See [`duct_flow`](benchmarks/duct_flow/case.yaml) and check your own installation in 15 seconds with [`reproduce.sh`](benchmarks/duct_flow/reproduce.sh).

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
| `lib/` | shared code (put on the path by `bloss.py`) |
| `report/` | the PDF and what builds it |
| `media/` | gallery, and the script that draws the pictures and videos; the files are in `benchmarks/<name>/media/` |
| `logo/` | logo files (SVG, PNG) and the script that draws them |

## Use
```
python bloss.py list                            # all benchmarks
python bloss.py install cavity_resonance        # get the tools for one benchmark; without a name: all of them (15 GB)
python bloss.py run cavity_resonance fenicsx    # runs in work/, the stored results stay as they are
python bloss.py check cavity_resonance --work   # compare this run with the reference
python bloss.py check                           # compare all stored results
python bloss.py same                            # does your machine give the stored numbers? compares all runs in work/
python bloss.py media cavity_resonance          # pictures and videos of the last run
python bloss.py report                          # tables, figures and PDF (needs Matplotlib and LaTeX)
```
`bloss.py` needs Python 3.10 or newer with PyYAML and NumPy, and [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) to install the tools (Linux).

Some benchmarks borrow a second tool, for example to make a mesh or to read results; `install` takes care of that. Aphros (10 minutes) and Laghos (30 minutes or more) have no conda package and are built from source. No micromamba? Set your own start commands in `tools.local.yaml`, see `tools.yaml`.

## Does it work on another machine?
`.github/workflows/rerun.yml` installs the tools on a fresh GitHub machine, runs a quick set of benchmarks and compares every number with the stored one. It runs on the 1st of every month and after a change of `envs/` or `lib/`. To run all or some benchmarks: Actions > Rerun > Run workflow. The result is on the page of the run.

## Rules
1. Reference data comes from exact solutions or peer-reviewed papers, with the DOI in `report/references.bib` and the table or figure in `case.yaml`.
2. One limit for all benchmarks of a kind: 1 % (exact, other tool), 5 % (published calculation), 10 % (experiment). It is set in `bloss.py`, not per case.
3. Every benchmark has a picture, and a video if something moves. Draw the experiment or the exact solution on top where possible.
4. Failures stay in: list them under `failures` in `case.yaml`.
5. No PDFs of papers and no copied figures.

## Adding a benchmark
Copy a folder, change `case.yaml`, run `python bloss.py run <name> --keep`, then `python bloss.py check <name>`. Add a drawing function to `media/draw.py` and run `python bloss.py media <name>`. The keys of `case.yaml`:
`title`, `area`, `fields` and `topics` (for the overview, see `report/coverage.py`), `about`, `compared_with` (exact, published calculation, experiment, other tool), `references`, `input_from` (sources of material data, optional), `runs` (per tool: `steps`, `results`, `cost`), `checks` (`quantity`, `tool`, `value`, `reference` or `error: true`, `source`), `failures`, `notes`.
`value` and `reference` are numbers or short expressions on the result files, for example `r('tube_20')['collapse']`. A step runs in the tool's own environment, or in another one with `{fenicsx: command}`.

## Licence
- Code (scripts, `bloss.py`, `lib/`, `envs/`, `case.yaml`): MIT, see `LICENSE`.
- Report, figures, stored results and our data tables: CC BY 4.0, see `LICENSE-CC-BY-4.0.txt`.
- The measurements in `benchmarks/*/data/` come from the papers named in each file; please cite those papers. The simulation tools have their own licences and are not included.
- The names and logos of the tools belong to their owners. The website shows their symbols, cut from the logos in `logo/tools/`, only to identify the tools; they are not covered by our licences. Three have a free licence of their own: FEniCS by Mattias Schläger (CC BY-SA 4.0), preCICE (CC BY 4.0) and GetFEM (GNU FDL 1.3). BLOSS is not connected with or endorsed by any of these projects. If a logo of yours should go, open an issue and we remove it. OPENFOAM® is a registered trade mark of OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com. This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com, and owner of the OPENFOAM® and OpenCFD® trade marks.

## How it was made, and how far to trust it
Written with an AI assistant (Claude), which also ran the simulations; the project is directed by [luisdecunto](https://github.com/luisdecunto). It has not been peer reviewed, and nobody else has repeated it from scratch yet. What speaks for the numbers: they are compared with references that can be looked up, most benchmarks run in two or more tools, and a fresh GitHub machine gives the same results. Some measurements were read off the figures of papers; each data file says so.

A disagreement with a paper is not a claim that the paper is wrong. Found a mistake, or know a better setting for a tool? Please open an issue.

## State
Draft. See `STATUS.md`.
