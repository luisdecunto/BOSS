"""Heat through the hot and the cold wall from the OpenFOAM results. python read.py CELLS RAYLEIGH ..."""
import json, os, re, sys
import numpy as np
REF = {1e3: 1.118, 1e4: 2.245, 1e5: 4.522, 1e6: 8.825, 1e7: 16.523, 1e8: 30.225}; n = int(sys.argv[1]); out = []
for a in sys.argv[2:]:
    d = f"ra{a}"; t = max((x for x in os.listdir(d) if re.fullmatch(r"[\d.]+", x)), key=float); s = open(f"{d}/{t}/T").read(); T = np.array(re.search(r"List<scalar>\s*\d+\s*\(([^)]*)\)", s)[1].split(), float).reshape(n, n); G = float(os.environ.get("GRADE", 16)); r = G**(1/(n/2-1)); h = r**np.arange(n//2); h = h/h.sum()*.5; h = np.r_[h, h[::-1]]; hot, cold = ((.5-T[:, 0])/(h[0]/2)*h).sum(), ((T[:, -1]+.5)/(h[0]/2)*h).sum(); log = open(f"{d}/run.log").read(); out.append(dict(Ra=float(a), Nu=float((hot+cold)/2), hot=float(hot), cold=float(cold), ref=REF[float(a)], err=float((hot+cold)/2/REF[float(a)]-1), iterations=int(float(t)), converged="converged" in log, wall=float(re.findall(r"ExecutionTime = ([\d.]+)", log)[-1]))); print("RESULT", out[-1])
json.dump(dict(cells=n*n, runs=out), open("cavity.json", "w"))
