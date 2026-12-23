# Website

An interactive story and an explorer for all benchmarks: `index.html`, `style.css`, `app.js` (plain script, three.js r128 from a CDN) and `data/`, which `build.py` writes from the stored results and from the fields in `work/`.

```
python site/build.py cases wall clips     # after a new or changed benchmark; needs only the repository
python site/build.py                      # everything; needs the last runs in work/
python -m http.server -d site             # look at it
```
`clips/` (smaller copies of the videos) is not in git; the command above makes it. The numbers on the page come from `case.yaml` and the results, but the sentences in `index.html` and `app.js` are written by hand: check them when a result changes. For a new benchmark, add its picture section to `TILE` in `build.py`.
