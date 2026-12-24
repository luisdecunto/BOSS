"""Heat flow and energy, mean over the last third of the time, and how much they still changed in it. python read.py"""
import json, os, re
from cube import *
out = {}
for f in FIELDS:
    if not os.path.exists(f"field_{f}/history.txt"): continue
    h = np.loadtxt(f"field_{f}/history.txt"); l = h[h[:, 0] > h[-1, 0]*2/3]; out[f] = dict(nusselt=float(l[:, 1].mean()), energy=float(l[:, 2].mean()), t_end=float(h[-1, 0]), still_changing=float(max(np.ptp(l[:, 1])/h[-1, 1], np.ptp(l[:, 2])/h[-1, 2])), cells=int(re.search(r"nCells: *(\d+)", open(f"field_{f}/mesh.log").read())[1]), wall=float((re.findall(r"ClockTime = ([\d.]+)", open(f"field_{f}/run.log").read()) or [0])[-1])); print("RESULT", f, out[f], "paper", PAPER[f])
json.dump(out, open("cube.json", "w"), indent=1)
