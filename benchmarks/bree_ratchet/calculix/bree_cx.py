"""CalculiX: tube wall under steady pull and heating cycles, plane stress, steel without hardening. python bree_cx.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from bree import *
n = int(sys.argv[1]); H, AL, D = .2, 1e-5, .01          # height, expansion, thickness (thin, or it is no longer plane stress: CalculiX calculates flat cells as a 3D slice)
Xn, C, N = quad8(lambda s, t: (s-.5, H*t, 0), n, 2); I = range(2*n+1); top = [N[i, 4] for i in I]; res = {}
for name, (Xb, Yb) in CASES.items():
    t = nodes(Xn)+elements("CPS8R", "WALL", C)+nset("BASE", [N[i, 0] for i in I])+f"*MATERIAL, NAME=STEEL\n*ELASTIC\n{E}, .3\n*EXPANSION\n{AL}\n*PLASTIC\n{SY}, 0.\n{SY}, 10.\n*SOLID SECTION, ELSET=WALL, MATERIAL=STEEL\n{D}\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, 0.\n*BOUNDARY\nBASE, 2, 2\n{N[0, 0]}, 1, 1\n"+"".join(f"*EQUATION\n2\n{q}, 2, 1., {top[0]}, 2, -1.\n" for q in top[1:])          # the top stays flat
    out = "*NODE FILE, OUTPUT=2D, FREQUENCY=1000\nU\n*END STEP\n"; hot = "".join(f"{q+1}, {thermal(Yb, p[0])/AL:.12g}\n" for q, p in enumerate(Xn)); t += f"*STEP\n*STATIC\n.25, 1.\n*CLOAD\n{top[0]}, 2, {Xb*SY*D}\n"+out
    for k in range(2*NC): t += "*STEP, INC=1000\n*STATIC, DIRECT\n.1, 1.\n*TEMPERATURE\n"+(hot if k % 2 == 0 else "ALL, 0.\n")+out
    ok = run("bree_"+name, t); u = [float(d[list(k).index(top[0]), 1])/H*E/SY for _, k, d in fields("bree_"+name, "DISP")]; assert ok and len(u) == 1+2*NC, (name, len(u)); c = u[::2]; g = c[-1]-c[-2]; ex = growth(Xb, Yb); res[name] = dict(X=Xb, Y=Yb, growth=g, exact=ex, error=g/ex-1 if ex else g, ends=u); print("CASE", name, round(g, 5), round(ex, 5), flush=True)
save(f"bree_{n}", cases=res, unknowns=2*len(Xn))
