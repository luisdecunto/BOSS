"""Averages over the runs. python average.py [GRAINS]      with GRAINS: the runs in the folder n<GRAINS>, written to grains_<GRAINS>.json"""
import glob, json, os, sys
import numpy as np
from grains import reach, result
n = sys.argv[1] if len(sys.argv) > 1 else ""; R = [json.load(open(f)) for f in sorted(glob.glob((f"n{n}/" if n else "")+"run_*.json"))]; P = lambda r: np.load((f"n{n}/" if n else "")+f"fields_{r['name']}_{r['seed']}.npz")
for r in R: f = P(r); r["reach95"] = reach(f["x"][-1].astype(float), f["d"], float(f["R0"]))
result(R, sum(r["wall"] for r in R))
if n: os.replace("grains.json", f"grains_{n}.json")
