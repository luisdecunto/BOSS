"""Melt front (melted width of every row of cells) from the OpenFOAM results. python read.py exact|flow FOLDER ...      writes FOLDER.json"""
import csv, json, os, re, sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfc
PR, STE, T0 = 56.2, .045, -.01
def field(p):
    s = open(p).read(); m = re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n?(.*?)\)\s*;", s, re.S)
    if not m: return None
    return np.array(m[1].replace("(", " ").replace(")", " ").split(), float)
for d in sys.argv[2:]:
    n = int(re.search(r"\((\d+) (\d+) 1\) simple", open(f"{d}/system/blockMeshDict").read())[1]); times = sorted((a for a in os.listdir(d) if re.fullmatch(r"[\d.]+", a) and float(a) > 0), key=float); rows, F = [], {}
    for t in times: a = field(f"{d}/{t}/wax:alpha1"); f = a.reshape(-1, n).mean(1); F[round(float(t))] = f; rows.append([float(t), float(f.mean()), float(f.max()), float(f.min())])
    y = (np.arange(len(f))+.5)/len(f); wall = float(re.findall(r"ExecutionTime = ([\d.]+)", open(f"{d}/run.log").read())[-1]); r = dict(cells=n*len(f), dt=float(re.search(r"deltaT (\S+);", open(f"{d}/system/controlDict").read())[1]), melted=rows[-1][1], front_top=float(f[-1]), front_bottom=float(f[0]), wall=wall, rows=rows, y=y.tolist(), front_40=F[40].tolist(), front_end=f.tolist())
    if sys.argv[1] == "exact": L = brentq(lambda l: l*np.sqrt(np.pi)/STE-np.exp(-l*l)/erf(l)-T0*np.exp(-l*l)/erfc(l), 1e-4, 1); r.update(front_exact=2*L*np.sqrt(rows[-1][0]/PR)); r["error"] = r["front_top"]/r["front_exact"]-1
    else:
        rd = lambda f: list(csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/"+f) if l[0] != "#"))
        for t, x in ((40, F[40]), (79, f)): o = [k for k in rd("front_okada1984.csv") if int(k["time"]) == t]; ye, xe = (np.array([float(k[q]) for k in o]) for q in "yx"); e = np.interp(ye, y, x)-xe; r[f"experiment_{t}"], r[f"experiment_bias_{t}"] = float(np.abs(e).mean()/xe.mean()), float(e.mean()/xe.mean())
    print("RESULT", d, {k: v for k, v in r.items() if not isinstance(v, list)}); json.dump(r, open(d+".json", "w"))
