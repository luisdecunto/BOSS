"""GetFEM: triangles of degree 2, axisymmetric; water and temperature solved together in every step, implicit. python banana_gf.py [CELLS]"""
import sys, time
import getfem as gf, numpy as np
from banana import *
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 16; t0 = time.time(); S = 1e3; q = lambda k: 1-(1-np.linspace(0, 1, k+1))**2; m = gf.Mesh("regular simplices", S*RAD*q(2*n), S*HALF*q(n))          # lengths in mm
V, mi = gf.MeshFem(m, 1), gf.MeshIm(m, 6); V.set_classical_fem(2); f = m.outer_faces(); N = np.array([m.normal_of_face(int(c), int(k)) for c, k in f.T]); m.set_region(1, f[:, (N[:, 0] > .9) | (N[:, 1] > .9)]); X = V.basic_dof_nodes(); one = np.ones(V.nbdof()); mid = int(np.argmin(np.hypot(*X)))
total = lambda a: float(np.ravel(gf.asm("generic", mi, 0, "a*X(1)", -1, "a", 0, V, a))[0]); vol, runs = total(one), {}
for v in (.7, .5):
    md = gf.Model("real"); [md.add_fem_variable(k, V) for k in ("M", "T")]; [md.add_initialized_fem_data(k, V, a*one) for k, a in (("Mo", M0), ("To", T0))]; md.set_variable("M", M0*one); md.set_variable("T", T0*one); md.add_initialized_data("dt", 1.); hT, hm = transfer(v); w = "(100*M/(1+M))"; cp, k = CP.replace("({w})**2", "sqr({w})").format(w=w), COND.format(w=w)
    md.add_nonlinear_term(mi, f"((M-Mo)/dt*Test_M+{D*S*S:.12g}*Grad_M.Grad_Test_M)*X(1)"); md.add_nonlinear_term(mi, f"{hm*S:.12g}*(M-{ME})*Test_M*X(1)", 1)
    md.add_nonlinear_term(mi, f"1e-6*({DRY}*(1+M)*{cp}*(T-To)/dt*Test_T+{S*S}*{k}*Grad_T.Grad_Test_T)*X(1)"); md.add_nonlinear_term(mi, f"-1e-6*{S}*({hT:.12g}*({AIR}-T)-{hm*DRY*HFG:.12g}*(M-{ME}))*Test_T*X(1)", 1); o = dict(t=[0.], water=[M0], middle=[M0], temp=[T0])
    for i in range(1, len(TIMES)):
        md.set_variable("dt", TIMES[i]-TIMES[i-1]); md.set_variable("Mo", md.variable("M")); md.set_variable("To", md.variable("T")); a, ok = md.solve("max_res", 1e-9, "max_iter", 30, "lsearch", "simplest", "alpha min", .2)[:2]; assert ok, (i, a); M = md.variable("M"); o["t"].append(TIMES[i]); o["water"].append(total(M)/vol); o["middle"].append(M[mid]); o["temp"].append(total(md.variable("T"))/vol)
    runs[v] = o
judge(runs, time.time()-t0, 2*V.nbdof())
