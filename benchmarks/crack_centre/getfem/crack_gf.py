"""GetFEM: plate with a centre crack, one quarter, plane strain, quadratic cells that shrink towards the tip. Energy released by the crack as an integral over a ring around the tip. python crack_gf.py CELLS"""
import json, math, sys, time
import getfem as gf, numpy as np
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]); E, nu, s, a = 2.1e11, .3, 1e8, .5; t0 = time.time(); g = np.r_[0, np.geomspace(.004*10/n, .5, n)]; m = gf.Mesh("cartesian", np.r_[.5-g[::-1], .5+g[1:]], np.r_[0, np.geomspace(.004*10/n, 3, 2*n)]); f = m.outer_faces(); N = m.normal_of_faces(f)
W, S, T = N[0] < -.5, N[1] < -.5, N[1] > .5; m.set_region(1, f[:, W]); m.set_region(3, f[:, T]); low = f[:, S]; ahead = [m.pts_from_cvid(int(c))[0][0].mean() > a for c in low[0]]; m.set_region(2, low[:, ahead])
mf = gf.MeshFem(m, 2); mf.set_classical_fem(2); mq = gf.MeshFem(m, 1); mq.set_classical_fem(1); mi = gf.MeshIm(m, 6); md = gf.Model("real"); md.add_fem_variable("u", mf); md.add_initialized_data("la", E*nu/(1+nu)/(1-2*nu)); md.add_initialized_data("mu", E/2/(1+nu)); md.add_initialized_data("s", s); sig = "(la*Trace(Grad_u)*Id(2)+2*mu*Sym(Grad_u))"
md.add_linear_term(mi, sig+":Grad_Test_u"); md.add_linear_term(mi, "-s*Test_u(2)", 3); ml = gf.MeshFem(m, 1); ml.set_classical_fem(2)
for r, c in ((1, 1), (2, 2)): md.add_filtered_fem_variable(f"l{c}", ml, r); md.add_linear_term(mi, f"l{c}*Test_u({c})+u({c})*Test_l{c}", r)
assert md.solve("max_res", 1e-6, "max_iter", 3)[1], "GetFEM found no solution"; X = mq.basic_dof_nodes(); r = np.hypot(X[0]-a, X[1]); K = {}; md.add_fem_data("q", mq)
for R0, R1 in ((.05, .2), (.1, .4)):
    md.set_variable("q", np.clip((R1-r)/(R1-R0), 0, 1)); G = 2*float(np.ravel(gf.asm("generic", mi, 0, f"(({sig}*Grad_q).(Grad_u*[1;0]))-({sig}:Grad_u)/2*Grad_q(1)", -1, md))[0]); K[f"{R0}-{R1}"] = math.sqrt(G*E/(1-nu**2))          # both halves; energy per area
ref = s*math.sqrt(math.pi*a)*(1-.025*a**2+.06*a**4)/math.sqrt(math.cos(math.pi*a/2)); v = K["0.05-0.2"]; d = dict(K_from_energy=v, other_ring=K["0.1-0.4"], K_reference=ref, error=v/ref-1, unknowns=int(mf.nbdof()), wall=time.time()-t0); json.dump(d, open(f"crack_{n}.json", "w")); print("RESULT", n, d)
