"""GetFEM: Turek-Hron FSI1, monolithic: Navier-Stokes on a moving mesh + St. Venant-Kirchhoff beam, one coupled steady solve.
Same equations as ../fenicsx/flag.py. Published: ux 2.270e-5, uy 8.209e-4 m, drag 14.295, lift 0.7638 N/m."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import getfem as gf, numpy as np, gmsh
from gf_common import residual, save, solve
hb = float(sys.argv[1]); t0 = time.time(); gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
r = o.addRectangle(0, 0, 0, 2.5, .41); c = o.addDisk(.2, .2, 0, .05, .05); ch, _ = o.cut([(2, r)], [(2, c)]); b = o.addRectangle(.22, .19, 0, .38, .02); bm, _ = o.cut([(2, b)], [(2, o.addDisk(.2, .2, 0, .05, .05))]); _, pm = o.fragment(ch, bm); o.synchronize()
sol = [t for _, t in pm[1]]; flu = [t for _, t in gmsh.model.getEntities(2) if t not in sol]; gmsh.model.addPhysicalGroup(2, flu, 1); gmsh.model.addPhysicalGroup(2, sol, 2); near = {abs(t) for _, t in gmsh.model.getBoundary([(2, q) for q in sol], oriented=False)} | {t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"}
f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", sorted(near)); f.setNumber(1, "Sampling", 200); f.add("MathEval", 2); f.setString(2, "F", f"Min({hb}+0.12*F1,0.04)"); f.setAsBackgroundMesh(2)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write("fsi.msh"); gmsh.finalize()
m = gf.Mesh("import", "gmsh", "fsi.msh"); cv = {k: m.region(k)[0] for k in (1, 2)}; F = m.outer_faces(); N = np.array([m.normal_of_face(int(c), int(q)) for c, q in F.T]); C = np.array([m.pts(m.pid_from_cvid(int(c))[0]).mean(1) for c in F[0]])
rows = lambda c: np.array([c, 0*c-1]); m.set_region(101, rows(cv[1])); m.set_region(102, rows(cv[2])); L, R = (N[:, 0] < -.999) & (C[:, 0] < .05), (N[:, 0] > .999) & (C[:, 0] > 2.4); wal = (np.abs(N[:, 1]) > .9999) & ((C[:, 1] < .035) | (C[:, 1] > .375)) & ~L & ~R; cyl = ~(L | R | wal)
for k, q in ((1, L), (2, R), (3, wal), (4, cyl), (5, L | wal | cyl), (6, L | R | wal | cyl)): m.set_region(k, F[:, q])
mv, mp, mi = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshIm(m, 6); mv.set_classical_fem(2); mp.set_classical_fem(1); md = gf.Model("real"); md.add_fem_variable("v", mv); md.add_fem_variable("u", mv); md.add_filtered_fem_variable("p", mp, 101)
rf, muf, mus = 1e3, 1., .5e6; ls = 4*mus; FF = "(Id(2)+Grad_u)"; J = f"Det({FF})"; Fi = f"Inv({FF})"; L_ = f"(Grad_v*{Fi})"
fl = f"{J}*({rf}*(({L_}*v).Test_v)+{muf}*(({L_}+{L_}'):(Grad_Test_v*{Fi}))-p*Trace(Grad_Test_v*{Fi}))"; md.add_nonlinear_term(mi, fl+f"-{J}*Trace({L_})*Test_p", 101)
Eg = f"(.5*({FF}'*{FF}-Id(2)))"; md.add_nonlinear_term(mi, f"({FF}*({2*mus}*{Eg}+{ls}*Trace({Eg})*Id(2))):Grad_Test_v", 102)          # beam: force balance, tested with the velocity test function
md.add_nonlinear_term(mi, "1e4*(v.Test_u)", 102)                                                                                     # steady: the beam does not move
md.add_linear_term(mi, "1e-9*(pow(element_size,-2)*((Grad_u+Grad_u'):(Grad_Test_u+Grad_Test_u')))", 101)                               # mesh follows the beam
y = mv.basic_dof_nodes(); md.add_initialized_data("s", 0.); g = np.zeros(mv.nbdof()); g[0::2] = 1.5*.2*4*y[1, 0::2]*(.41-y[1, 0::2])/.1681; md.add_initialized_fem_data("g", mv, g); md.add_fem_data("bc", mv)
md.add_Dirichlet_condition_with_multipliers(mi, "v", mv, 5, "bc") if False else md.add_Dirichlet_condition_with_simplification("v", 5, "bc"); md.add_Dirichlet_condition_with_simplification("u", 6); its = 0; ok = True; inl = np.isin(np.arange(mv.nbdof()), mv.basic_dof_on_region(1))
for s in (.25, .5, .75, 1.): md.set_variable("bc", g*inl*s); n, k_ = solve(md, 1e-8, 40); its += n; ok &= k_
sd = np.zeros(mv.nbdof(), bool); sd[mv.basic_dof_on_region(4)] = 1; sd[np.unique(np.concatenate([mv.basic_dof_from_cvid(int(c))[0] for c in cv[2]]))] = 1; fr = residual(md, mi, fl, "v", 101); tip = np.hypot(y[0]-.6, y[1]-.2); k = tip.argmin()//2*2; u = md.variable("u")
got = dict(ux=u[k], uy=u[k+1], drag=-fr[0::2][sd[0::2]].sum(), lift=-fr[1::2][sd[1::2]].sum()); ref = dict(ux=2.270e-5, uy=8.209e-4, drag=14.295, lift=.7638); fen = dict(ux=2.26731e-5, uy=8.16939e-4, drag=14.26901, lift=.764112)
save("flag", dict(converged=ok, dofs=2*mv.nbdof()+mp.nbdof(), newton=its, wall=time.time()-t0, **{f"{a}": got[a] for a in got}, **{f"err_{a}": got[a]/ref[a]-1 for a in got}, **{f"vs_fenicsx_{a}": got[a]/fen[a]-1 for a in got}))
