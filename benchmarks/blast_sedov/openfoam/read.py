"""Density from OpenFOAM against the exact solution, judged like ../mfem/read_blast.py. python read.py CELLS ...      writes blast.json"""
import json, re, sys
import numpy as np
from sedov import Blast
B = Blast(2); t = .8; R = B.radius(t); out = {}
for n in map(int, sys.argv[1:]):
    g = lambda q: np.array(re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", open(f"r{n}/0.8/{q}").read(), re.S)[1].split(), float); d = g("p")/(8314.46261815324/1e4*g("T")); x = (np.arange(n)+.5)/n; r = np.hypot(*np.meshgrid(x, x)).ravel(); s = r < 1; ex = B(r[s], t)[1]; b = np.linspace(0, 1, 201 if n > 200 else 101 if n > 100 else 51); k = np.digitize(r, b)-1; prof = np.array([d[k == j].mean() if (k == j).any() else np.nan for j in range(len(b)-1)]); c = (b[1:]+b[:-1])/2; mid = (np.nanmax(prof)+1)/2; j = np.where(prof > mid)[0][-1]; h = prof[j:j+2]; pos = c[j]+(h[0]-mid)/(h[0]-h[1])*(c[1]-c[0]); log = open(f"r{n}/run.log").read()
    out[str(n)] = dict(cells=n*n, shock_radius=float(pos), shock_radius_exact=float(R), density_peak=float(np.nanmax(prof)), density_peak_exact=6., density_error=float(np.abs(d[s]-ex).sum()/ex.sum()), mass_error=float(d.sum()/n**2-1), steps=log.count("\nTime ="), wall=float(re.findall(r"ExecutionTime = ([\d.]+)", log)[-1]), r=c.tolist(), density=[None if np.isnan(v) else float(v) for v in prof]); print("RESULT", n, {a: v for a, v in out[str(n)].items() if not isinstance(v, list)})
json.dump(out, open("blast.json", "w"))
