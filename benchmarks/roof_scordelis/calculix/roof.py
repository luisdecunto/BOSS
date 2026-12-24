"""CalculiX: Scordelis-Lo roof under its weight with curved shell cells of eight nodes, one quarter. python roof.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
n = int(sys.argv[1]); a = np.radians(40); X, C, N = quad8(lambda s, t: (25*np.sin(a*s), 25*t, 25*np.cos(a*s)), n, n); R = range(2*n+1)
t = nodes(X)+elements("S8R", "ROOF", C)+"*NORMAL\n"+"".join(f"{e+1}, {q}, {X[q-1, 0]/25:.12g}, 0., {X[q-1, 2]/25:.12g}\n" for e, c in enumerate(C) for q in c)+nset("WALL", [N[i, 0] for i in R])+nset("MIDDLE", [N[i, 2*n] for i in R])+nset("CROWN", [N[0, j] for j in R])+"""*MATERIAL, NAME=CONCRETE
*ELASTIC
4.32e8, 0.
*DENSITY
1.
*SHELL SECTION, ELSET=ROOF, MATERIAL=CONCRETE
.25
*BOUNDARY
WALL, 1, 1
WALL, 3, 3
MIDDLE, 2, 2
MIDDLE, 4, 4
CROWN, 1, 1
CROWN, 5, 5
*STEP
*STATIC
*DLOAD
ROOF, GRAV, 360., 0., 0., -1.
*NODE FILE, OUTPUT=2D
U
*END STEP
"""
assert run("roof", t); _, k, d = fields("roof", "DISP")[0]; w = -float(d[list(k).index(N[2*n, 2*n]), 2]); save(f"roof_{n}", unknowns=6*len(X), sag=w, reference=.30059, error=w/.30059-1)
