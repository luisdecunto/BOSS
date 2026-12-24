"""CalculiX, axisymmetric. python wave_cx.py CELL [CELLS_ALONG]      CELL: CAX8 (right) or CAX8R (half of the mass is missing in CalculiX 2.24 and before)"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from wave import *
kind = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 80; dt = T/n; X, Q, N = quad8(lambda s, q: (R*s, L*q, 0), 1, n)
t = nodes(X)+elements(kind, "BAR", Q)+nset("FOOT", [N[i, 0] for i in range(3)])+nset("AXIS", [N[0, j] for j in range(2*n+1)])+f"*MATERIAL, NAME=STEEL\n*ELASTIC\n{E}, 0.\n*DENSITY\n{RHO}\n*SOLID SECTION, ELSET=BAR, MATERIAL=STEEL\n*BOUNDARY\nAXIS, 1, 1\n*AMPLITUDE, NAME=PUSH\n0., 0., {END:.12g}, {V*END:.12g}\n*STEP, INC=100000\n*DYNAMIC, ALPHA=-.05\n{dt:.12g}, {END:.12g}, 1e-12, {dt:.12g}\n*BOUNDARY, AMPLITUDE=PUSH\nFOOT, 2, 2, 1.\n*NODE FILE, OUTPUT=2D\nU\n*END STEP\n"
assert run("wave_"+kind, t); F = fields("wave_"+kind, "DISP"); i = list(F[0][1]).index(N[0, 2*n]); judge("wave_"+kind, [0.]+[q[0] for q in F], [0.]+[float(q[2][i, 1]) for q in F], unknowns=2*len(X))
