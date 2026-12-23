"""Drag, lift and frequency from the OpenFOAM forces, judged as in the FEniCSx version. python read.py FOLDER ..."""
import json, re, sys
import numpy as np
for d in sys.argv[1:]:
    h = np.loadtxt(f"{d}/postProcessing/forces/0/coefficient.dat"); names = [l for l in open(f"{d}/postProcessing/forces/0/coefficient.dat") if l.startswith("# Time")][0][1:].split(); h = h[:, [names.index(k) for k in ("Time", "Cd", "Cl")]]; end = h[-1, 0]; z = h[h[:, 0] > end-1.5]; up = np.where((z[:-1, 2] < 0) & (z[1:, 2] >= 0))[0]; T = z[up, 0]-z[up, 2]*(z[up+1, 0]-z[up, 0])/(z[up+1, 2]-z[up, 2]); log = open(f"{d}/run.log").read()
    r = dict(cells=int(re.search(r"cells:\s*(\d+)", open(f"{d}/check.log").read())[1]), dt=float(z[1, 0]-z[0, 0]), t_end=end, cd_max=z[:, 1].max(), cl_max=z[:, 2].max(), St=.1/np.diff(T).mean(), cl_max_prev=h[(h[:, 0] > end-3) & (h[:, 0] <= end-1.5), 2].max(), wall=float(re.findall(r"ClockTime = ([\d.]+)", log)[-1]), t=z[::5, 0].tolist(), cd=z[::5, 1].tolist(), cl=z[::5, 2].tolist()); json.dump(r, open(f"{d}.json", "w"), default=float); print("RESULT", d, {k: v for k, v in r.items() if not isinstance(v, list)})
