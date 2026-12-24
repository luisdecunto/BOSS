"""Heat flow and energy at the end, and how much they still changed in the last tenth of the time. python read.py CELLS"""
import json, os, re, sys
from cube import *
out = {}
for f in FIELDS:
    if not os.path.exists(f"field_{f}/history.txt"): continue
    h = np.loadtxt(f"field_{f}/history.txt"); l = h[h[:, 0] > .9*h[-1, 0]]; out[f] = dict(nusselt=float(h[-1, 1]), energy=float(h[-1, 2]), t_end=float(h[-1, 0]), still_changing=float(max(np.ptp(l[:, 1])/h[-1, 1], np.ptp(l[:, 2])/h[-1, 2])), cells=int(sys.argv[1])**3, wall=float((re.findall(r"ClockTime = ([\d.]+)", open(f"field_{f}/run.log").read()) or [0])[-1])); print("RESULT", f, out[f], "paper", PAPER[f])
json.dump(out, open("cube.json", "w"), indent=1)
