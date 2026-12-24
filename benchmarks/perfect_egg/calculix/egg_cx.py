"""CalculiX: ring cells of six nodes, one step for each temperature of the water. Its steps in time are of first order (backward Euler). python egg_cx.py"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from egg import *
t0 = time.time(); mesh("egg").finalize(); X, Q = read_gmsh("egg.msh"); Y, W = Q["YOLK"][1], Q["WHITE"][1]; E = np.vstack([Y, W]); skin = side_of(E, Q["SHELL"][1]); X[np.abs(X) < 1e-12] = 0; a, b = (int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1])))+1 for x in (0, RW)); near = np.argsort(np.hypot(X[:, 0]-RW, X[:, 1]))[:9]+1; P = X[near-1]; J = np.c_[np.ones(9), P[:, 0]-RW, P[:, 1], (P[:, 0]-RW)**2, (P[:, 0]-RW)*P[:, 1], P[:, 1]**2]; w = np.linalg.pinv(J)[0]          # value at RW from the nodes around it
head = nodes(X)+elements("CAX6", "YOLK", Y)+elements("CAX6", "WHITE", W, len(Y)+1)+nset("OUT", [a, *near])+"".join(f"*MATERIAL, NAME={n}\n*CONDUCTIVITY\n{LAM[k]}\n*DENSITY\n1.\n*SPECIFIC HEAT\n{RHOC[k]:.10g}\n*SOLID SECTION, ELSET={n}, MATERIAL={n}\n" for n, k in (("YOLK", "yolk"), ("WHITE", "white")))+f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, {START}\n"
def cook(k):
    s = "".join(f"*STEP, INC=100000\n*HEAT TRANSFER, DIRECT\n{DT}, {L:.10g}\n*FILM\n"+"".join(f"{e+1}, F{f}, {t}, {FILM}\n" for e, f in skin)+"*NODE PRINT, NSET=OUT\nNT\n*END STEP\n" for L, t in METHODS[k]); assert run(k, head+s); H, T, now = [(0., START, START)], {}, 0.
    for l in open(k+".dat"):
        q = l.split()
        if "time" in l: now = float(q[-1])
        elif len(q) == 2 and q[0].isdigit(): T.setdefault(now, {})[int(q[0])] = float(q[1])
    return np.array(H+[(t, v[a], w@[v[i] for i in near]) for t, v in sorted(T.items())])
judge({k: cook(k) for k in METHODS}, len(X), time.time()-t0)
