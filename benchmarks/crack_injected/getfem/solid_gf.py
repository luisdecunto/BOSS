"""GetFEM: the same as solid_fx.py, elastic solid around a disc-shaped crack of radius 1, axisymmetric, E' = 1. python solid_gf.py FINENESS
Triangles of good shape: in long thin cells (a graded rectangular grid) GetFEM merges points that lie close together compared with the size of the cell, and the result is wrong without a warning."""
import sys, time
import getfem as gf, gmsh, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from inject import exact_opening, intensity
gf.util("trace level", 0); gf.util("warning level", 0); n = float(sys.argv[1]); t0 = time.time(); L, tip, nu = 15., 1e-4, .3; E = 1-nu**2
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.geo; p = [g.addPoint(*q, 0) for q in ((0, 0), (1, 0), (L, 0), (L, L), (0, L))]; l = [g.addLine(p[i], p[(i+1) % 5]) for i in range(5)]; g.addPlaneSurface([g.addCurveLoop(l)], 1); g.synchronize(); F = gmsh.model.mesh.field; F.add("MathEval", 1); d = lambda x0: f"Sqrt((x-{x0})^2+y^2)"; F.setString(1, "F", f"Min(Min({tip}+{1/n}*{d(1)}, .01+{1.5/n}*{d(0)}), 2)"); F.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]
gmsh.model.addPhysicalGroup(2, [1], 10); gmsh.model.addPhysicalGroup(1, [l[0]], 1); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.write("solid.msh"); gmsh.finalize(); m = gf.Mesh("import", "gmsh", "solid.msh");
mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); mi = gf.MeshIm(m, 5); md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_data("q", mp); md.add_initialized_data("la", E*nu/(1+nu)/(1-2*nu)); md.add_initialized_data("mu", E/2/(1+nu))
md.add_linear_term(mi, "X(1)*(la*(Div_u+u(1)/X(1))*(Div_Test_u+Test_u(1)/X(1))+2*mu*(Sym(Grad_u):Sym(Grad_Test_u)+u(1)*Test_u(1)/sqr(X(1))))"); md.assembly("build_matrix"); T = md.tangent_matrix(); jc, ir = T.csc_ind(); K = sp.csc_matrix((np.ravel(T.csc_val()), ir, jc), shape=(mu.nbdof(),)*2)
X, Xp = mu.basic_dof_nodes(), mp.basic_dof_nodes(); on = np.where((Xp[1] < 1e-12) & (Xp[0] < 1+1e-9))[0]; on = on[np.argsort(Xp[0, on])]; x = Xp[0, on]; k = np.arange(mu.nbdof()); fixed = ((k % 2 == 0) & (X[0] < 1e-12)) | ((k % 2 == 1) & (X[1] < 1e-12) & (X[0] > 1-1e-9)); free = np.where(~fixed)[0]; lu = splu(K[free][:, free].tocsc()); ou = np.array([np.argmin(np.hypot(X[0]-s, X[1])+10*(k % 2 == 0)) for s in x]); C = np.zeros((len(x),)*2)
for j, d in enumerate(on):
    q = np.zeros(mp.nbdof()); q[d] = 1; md.set_variable("q", q); F = np.ravel(gf.asm("generic", mi, 1, "q*Test_u(2)*X(1)", 1, md)); y = np.zeros(mu.nbdof()); y[free] = lu.solve(F[free]); C[:, j] = 2*y[ou]
k_ = intensity(x, C); np.savez("solid.npz", x=x, C=C, k=k_); w = C.sum(1); print("RESULT unknowns", mu.nbdof(), "nodes", len(x), "opening error", np.abs(w-exact_opening(x)).max()/(8/np.pi), "K", k_.sum()/(2/np.sqrt(np.pi))-1, "wall", time.time()-t0)
