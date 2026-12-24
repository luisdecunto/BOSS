"""CalculiX, thick tube (radii 1, 2), axisymmetric. a) Collapse pressure of a perfectly plastic tube, exact 2/sqrt(3) sy ln 2. b) Thermal stress of a tube hot inside, exact. python tube.py CELLS"""
import math, os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
n = int(sys.argv[1]); E, nu, sy, al, dT, U = 2.1e11, .3, 2.5e8, 1.2e-5, 100., 8e-3; X, C, N = quad8(lambda s, t: (1+s, .2*t, 0), n, 2); I = range(2*n+1); inner, outer = [N[0, j] for j in range(5)], [N[2*n, j] for j in range(5)]
head = nodes(X)+elements("CAX8R", "TUBE", C)+nset("FLAT", [N[i, j] for i in I for j in (0, 4)])+nset("INNER", inner)+nset("OUTER", outer)+f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, {nu}\n"; tail = "*SOLID SECTION, ELSET=TUBE, MATERIAL=M\n*BOUNDARY\nFLAT, 2, 2\n"
assert run("collapse", head+f"*PLASTIC\n{sy}, 0.\n{sy}, 1.\n"+tail+f"*STEP, INC=1000\n*STATIC, DIRECT\n.0125, 1.\n*BOUNDARY\nINNER, 1, 1, {U}\n*NODE FILE, OUTPUT=2D\nU\n*EL FILE\nS\n*END STEP\n")
S = fields("collapse", "STRESS"); p = [float(-np.mean([s[list(k).index(q), 0] for q in inner[::2]])) for _, k, s in S]; u = [U*q[0] for q in S]; ex = 2/math.sqrt(3)*sy*math.log(2)          # pressure = radial stress at the inner wall
assert run("thermal", head+f"*EXPANSION\n{al}\n*CONDUCTIVITY\n50.\n"+tail+f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, 0.\n*STEP\n*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n*BOUNDARY\nINNER, 11, 11, {dT}\nOUTER, 11, 11, 0.\n*NODE FILE, OUTPUT=2D\nU, NT\n*EL FILE\nS\n*END STEP\n")
_, k, s = fields("thermal", "STRESS")[-1]; row = [N[i, 0] for i in I]; hoop = [float(s[list(k).index(q), 2]) for q in row]; q = E*al*dT/(2*(1-nu)*math.log(2)); exa = q*(1-8/3*math.log(2)), q*(1-2/3*math.log(2))
save(f"tube_{n}", unknowns=2*len(X), collapse=max(p), collapse_exact=ex, collapse_error=p[-1]/ex-1, hoop_inside=hoop[0], hoop_outside=hoop[-1], thermal_max_error=max(abs(hoop[0]/exa[0]-1), abs(hoop[-1]/exa[1]-1)), r=X[np.array(row)-1, 0].tolist(), hoop=hoop, u=u, p=p)
