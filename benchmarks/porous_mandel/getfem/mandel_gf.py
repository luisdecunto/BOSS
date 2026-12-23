"""GetFEM: Mandel's problem with displacement (quadratic), pressure (linear) and the movement of the plate as one more unknown. python mandel_gf.py CELLS SUBSTEPS"""
import json, sys, time
import getfem as gf, numpy as np
from mandel import *
gf.util("trace level", 0); n, ns = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); g = np.linspace(0, 1, n+1); m = gf.Mesh("cartesian", 1-(1-g)**1.6, g); f = m.outer_faces(); N = m.normal_of_faces(f)
for r, k in ((1, N[0] < -.5), (2, N[0] > .5), (3, N[1] < -.5), (4, N[1] > .5)): m.set_region(r, f[:, k])
mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); ml = gf.MeshFem(m, 1); ml.set_classical_fem(1); mi = gf.MeshIm(m, 4); md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_variable("U", 1); md.add_filtered_fem_variable("l", ml, 4); md.add_fem_data("u0", mu); md.add_initialized_data("dt", 1.); [md.add_initialized_data(a, b) for a, b in (("G", G), ("La", LA), ("k", KAPPA), ("F", FORCE))]
md.add_linear_term(mi, "(2*G*Sym(Grad_u)+La*Trace(Grad_u)*Id(2)):Grad_Test_u-p*Trace(Grad_Test_u)-Test_p*Trace(Grad_u-Grad_u0)-dt*k*Grad_p.Grad_Test_p"); md.add_linear_term(mi, "l*(Test_u(2)-Test_U)+Test_l*(u(2)-U)", 4); md.add_explicit_rhs("U", [-FORCE])
md.add_Dirichlet_condition_with_simplification("p", 2)
md.add_initialized_data("H1", np.array([[1., 0.], [0., 0.]])); md.add_initialized_data("H2", np.array([[0., 0.], [0., 1.]])); md.add_initialized_data("z", [0., 0.]); md.add_generalized_Dirichlet_condition_with_multipliers(mi, "u", mu, 1, "z", "H1"); md.add_generalized_Dirichlet_condition_with_multipliers(mi, "u", mu, 3, "z", "H2")
X = mp.basic_dof_nodes(); line = np.where(X[1] < 1e-9)[0]; line = line[np.argsort(X[0, line])]; T = steps(ns); mid, pl, tt, prof = [], [], [], {}
for s, h in zip(T[1:], np.diff(T)):
    md.set_variable("dt", h); assert md.solve("max_res", 1e-9, "max_iter", 5)[1], "GetFEM found no solution"; md.set_variable("u0", md.variable("u")); P = md.variable("p"); mid.append(float(P[line[0]])); pl.append(float(np.ravel(md.variable("U"))[0])); tt.append(s)
    for z in SHOW:
        if abs(s-z) < 1e-12: prof[z] = (X[0, line].copy(), P[line].copy())
r = dict(unknowns=int(mu.nbdof()+mp.nbdof()), steps=len(tt), wall=time.time()-t0, **evaluate(tt, mid, pl, prof)); json.dump(r, open(f"mandel_{n}.json", "w")); print("RESULT", {a: b for a, b in r.items() if not isinstance(b, (list, dict))})
