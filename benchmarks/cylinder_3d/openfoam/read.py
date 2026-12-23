"""Drag and lift from the OpenFOAM forces, and the check that the inflow has the right flow rate. python read.py FOLDER CELLS"""
import glob, re, sys
from flow3d import *
d = sys.argv[1]; f = f"{d}/postProcessing/forces/0/coefficient.dat"; h = np.loadtxt(f); names = [l for l in open(f) if l.startswith("# Time")][0][1:].split(); cd, cl = (h[:, names.index(k)] for k in ("Cd", "Cl")); log = open(f"{d}/run.log").read(); cells = int(re.search(r"cells:\s*(\d+)", open(f"{d}/check.log").read())[1])
def field(p): t = open(p).read(); i = t.index("internalField"); a = t.index("(", i); return np.array(re.findall(r"[-+\d.eE]+", t[a:t.index(";", a)]), float)
t = max((g for g in glob.glob(f"{d}/[0-9]*") if g.split("/")[-1] != "0"), key=lambda g: float(g.split("/")[-1])); X = np.array([field(f"{t}/C{k}") for k in "xyz"]).T; U = field(f"{t}/U").reshape(-1, 3); np.savez_compressed("fields_flow3d.npz", x=X.astype("f4"), u=U.astype("f4"))
judge(sys.argv[2], cd[-1], cl[-1], float(re.findall(r"ClockTime = ([\d.]+)", log)[-1]), 4*cells, cells=cells, steps=len(cd), last_change=float(np.ptp(cd[-50:])/cd[-1]))
