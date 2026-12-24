"""CalculiX: creep of a thick tube under pressure, Norton's law, axisymmetric. python creep.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
import creep_exact as ex
n = int(sys.argv[1]); X, E = [], []
for i in range(2*n+1): X += [(1+i/2/n, y, 0) for y in ((0, .1, .2) if i % 2 == 0 else (0, .2))]
a = lambda i: 5*i+1                                         # first node of the column on the left of cell i
E = [[a(i), a(i+1), a(i+1)+2, a(i)+2, a(i)+3, a(i+1)+1, a(i)+4, a(i)+1] for i in range(n)]; X = np.array(X); flat = [i+1 for i, p in enumerate(X) if p[1] in (0, .2)]; low = [i+1 for i, p in enumerate(X) if p[1] == 0]
out = "*NODE FILE, OUTPUT=2D\nU\n*EL FILE\nS\n"; t = nodes(X)+elements("CAX8R", "BODY", E)+nset("FLAT", flat)+f"""*MATERIAL, NAME=METAL
*ELASTIC
{ex.E}, {ex.NU}
*CREEP, LAW=NORTON
{ex.A}, {ex.N}, 0.
*SOLID SECTION, ELSET=BODY, MATERIAL=METAL
*BOUNDARY
FLAT, 2, 2
*STEP
*STATIC
1., 1.
*DLOAD
1, P4, {ex.PR}
{out}*END STEP
*STEP, INC=100000
*VISCO, CETOL=1e-6
{ex.TEND*1e-7:.10g}, {ex.TEND:.12g}, , {ex.TEND/60:.10g}
{out}*END STEP
"""
assert run("creep", t); U, S = fields("creep", "DISP"), fields("creep", "STRESS"); L, hoop, u = [], [], []
for (t_, k, d), (_, kk, s) in zip(U, S): x = X[k-1]; o = np.argsort(x[:, 0]); o = o[x[o, 1] == 0]; r = x[o, 0]; L.append(t_-1 if len(L) else 0.); hoop.append(s[[list(kk).index(q) for q in k[o]], 2].tolist()); u.append(float(d[o[0], 0]))
v = (u[-1]-u[-2])/(L[-1]-L[-2]); save(f"creep_{n}", speed=v, speed_exact=float(ex.speed(1.)), hoop_error=float(np.abs(np.array(hoop[-1])/ex.st(r)-1).max()), elastic_error=float(np.abs(np.array(hoop[0])/ex.lame_t(r)-1).max()), t=L, r=r.tolist(), hoop=hoop, u=u)
