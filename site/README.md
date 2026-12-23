# Website

An interactive story and an explorer for all benchmarks: `index.html`, `style.css`, `app.js` (plain script, three.js r128 from a CDN) and `data/`. The story: what a simulation is, a guess, the tools, then one of four cases (the visitor picks it) from the question to the verdict, all results, the goal. Its texts for the four cases are in `FOUR` in `app.js`. All other cases have their own slides. `build.py` writes the numbers, the wall of tiles and the scenes of the story, `slides.py` one interactive slide per benchmark (`data/s/`).

```
python site/build.py cases wall clips guess  # after a new or changed benchmark; needs only the repository
python site/build.py                      # everything; needs the last runs in work/
python site/slides.py [case ...]          # the slides; needs work/ too
python site/fields_again.py               # reruns five cases whose fields are not kept in a normal run (15 min)
node site/four.js http://localhost:8000/       # pictures of the four cases, taken from the running page
python -m http.server -d site             # look at it
```
`clips/` (smaller copies of the videos) is not in git; the command above makes it. The numbers on the page come from `case.yaml` and the results, but the sentences in `index.html` and `app.js` are written by hand: check them when a result changes. For a new benchmark, add its picture section to `TILE` in `build.py` and a function with its name to `slides.py`. Without that function the explorer opens the page with the numbers instead.
