"""CalculiX: fin in the plane, ball axisymmetric; radiation is a load of the tool. python radiation_cx.py"""
import os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from radiation import *
t0 = time.time(); STEP = 1.                                  # s; CalculiX goes through time with a scheme of first order, so the steps are smaller than in the other tools
def head(X, C, kind, k, rc): return f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0., STEFAN BOLTZMANN={S}\n"+nodes(X)+elements(kind, "BODY", C)+f"*MATERIAL, NAME=M\n*CONDUCTIVITY\n{k}\n*SPECIFIC HEAT\n1.\n*DENSITY\n{rc}\n*SOLID SECTION, ELSET=BODY, MATERIAL=M\n"
nx, ny = 150, 2; X, C, N = quad8(lambda s, t: (LONG*s, THICK/2*t, 0), nx, ny); top = [(ny-1)*nx+i+1 for i in range(nx)]
assert run("fin", head(X, C, "CPE8", KF, 1.)+nset("ROOT", [N[0, j] for j in range(2*ny+1)])+f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, {ROOT}\n*STEP, INC=1000\n*HEAT TRANSFER, STEADY STATE\n*BOUNDARY\nROOT, 11, 11, {ROOT}\n*RADIATE\n"+"".join(f"{e}, R3, 0., {EF}\n" for e in top)+"*NODE FILE, OUTPUT=2D, FREQUENCY=1000\nNT\n*END STEP\n")
_, k, v = fields("fin", "NDTEMP")[-1]; T = dict(zip(k, v[:, 0])); row = lambda j: np.array([T[N[i, j]] for i in range(2*nx+1)]); x = LONG*np.arange(2*nx+1)/2/nx; y = EF*S*row(2*ny)**4; f = dict(x=x, T=row(0), heat=2*sum((x[i+2]-x[i])/6*(y[i]+4*y[i+1]+y[i+2]) for i in range(0, 2*nx, 2))); size = len(X)
def disc(s, t):                                             # square to quarter disc without a point where cells meet at zero size
    x, y = s, t; m = max(x, y); r = np.hypot(x, y); q = m/r if r else 1; w = m**2; return RB*x*((1-w)*1+w*q), RB*y*((1-w)*1+w*q), 0
n = 8; X, C, N = quad8(disc, n, n); size += len(X); rim = [((n-1)*n+i+1, 3) for i in range(n)]+[(j*n+n, 2) for j in range(n)]; out = round((TIMES[1]-TIMES[0])/STEP)
assert run("ball", head(X, C, "CAX8", KB, RC)+f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, {HOT}\n*STEP, INC=100000\n*HEAT TRANSFER, DIRECT\n{STEP}, {END}\n*RADIATE\n"+"".join(f"{e}, R{s}, 0., {EB}\n" for e, s in rim)+f"*NODE FILE, OUTPUT=2D, FREQUENCY={out}\nNT\n*END STEP\n")
F = fields("ball", "NDTEMP"); a, m = N[2*n, 2*n], N[0, 0]; g = lambda q: [HOT]+[float(v[list(k).index(q), 0]) for _, k, v in F]; judge(f, dict(t=[0.]+[q[0] for q in F], surface=g(a), middle=g(m)), time.time()-t0, size)
