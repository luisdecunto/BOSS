"""GetFEM: real and imaginary part as two variables. python sound_gf.py WAVENUMBER CELL_SIZE ..."""
import json, sys, time
import getfem as gf, numpy as np
from sound import *
gf.util("trace level", 0); gf.util("warning level", 0); k = float(sys.argv[1]); runs = []
for h in map(float, sys.argv[2:]):
    t0 = time.time(); g = mesh(h); g.finalize(); full = gf.Mesh("import", "gmsh", "sound.msh"); mf = gf.MeshFem(full, 1); mf.set_classical_fem(3); mi = gf.MeshIm(full, 6); md = gf.Model("real"); md.add_fem_variable("a", mf); md.add_fem_variable("b", mf); [md.add_initialized_data(n, v) for n, v in (("k", k), ("Ro", ROUT*1.0001), ("Ri", RIN))]
    for n, e in (("er", "X/Norm(X)"), ("et", "[-X(2);X(1)]/Norm(X)"), ("s", "1/(k*(Ro-Norm(X)))"), ("S", "log((Ro-Ri)/(Ro-Norm(X)))/(k*Norm(X))"), ("crr", "(1+s*S)/(1+s*s)"), ("cri", "(S-s)/(1+s*s)"), ("ctr", "(1+s*S)/(1+S*S)"), ("cti", "(s-S)/(1+S*S)"), ("cmr", "(1-s*S)"), ("cmi", "(s+S)")): md.add_macro(n, e)          # complex stretching, as in sound_fx.py
    md.add_linear_term(mi, "Grad_a.Grad_Test_a+Grad_b.Grad_Test_b-k*k*(a*Test_a+b*Test_b)", 1); md.add_linear_term(mi, "(crr*(Grad_a.er)-cri*(Grad_b.er))*(Grad_Test_a.er)+(ctr*(Grad_a.et)-cti*(Grad_b.et))*(Grad_Test_a.et)-k*k*(cmr*a-cmi*b)*Test_a+(crr*(Grad_b.er)+cri*(Grad_a.er))*(Grad_Test_b.er)+(ctr*(Grad_b.et)+cti*(Grad_a.et))*(Grad_Test_b.et)-k*k*(cmr*b+cmi*a)*Test_b", 2)
    md.add_linear_term(mi, "k*er(1)*(sin(k*X(1))*Test_a-cos(k*X(1))*Test_b)", 11); assert md.solve("max_res", 1e-9, "max_iter", 2, "lsolver", "mumps")[1], "GetFEM found no solution"; X = mf.basic_dof_nodes(); w = md.variable("a")+1j*md.variable("b"); runs.append(dict(h=h, unknowns=int(2*mf.nbdof()), wall=time.time()-t0, **judge(k, X[0], X[1], w))); print("RESULT", runs[-1])
np.savez_compressed("fields_sound.npz", x=X[0], y=X[1], u=w, k=k); json.dump(runs, open("sound.json", "w"))
