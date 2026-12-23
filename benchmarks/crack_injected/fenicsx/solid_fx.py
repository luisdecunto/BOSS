"""FEniCSx: elastic solid around a disc-shaped crack of radius 1, axisymmetric, half of it (mirror plane = plane of the crack), E' = 1. python solid_fx.py CELLS
Writes the opening and the stress intensity for a unit pressure at every node of the crack."""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from mpi4py import MPI
from petsc4py import PETSc
n = int(sys.argv[1]); t0 = time.time(); from inject import exact_opening, intensity; L, tip = 15., 1e-4; nu = .3; E = 1-nu**2          # the opening depends on E' only, so any nu will do
a = np.r_[0, np.geomspace(.01, .06, max(3, n//8)), 1-np.r_[np.geomspace(tip, .06, n//2)[::-1], 0]]; a = np.unique(np.r_[a, np.linspace(.06, .94, n//2)]);           # small cells in the middle (injection) and at the tip
b = 1+np.r_[0, np.geomspace(tip, L-1, n+n//3)][1:]; r_, z_ = np.r_[a, b], np.r_[0, np.geomspace(tip, L, n+n//3)]; m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [len(r_)-1, len(z_)-1]], [len(r_)-1, len(z_)-1], mesh.CellType.quadrilateral); X = m.geometry.x; X[:, 0], X[:, 1] = r_[np.rint(X[:, 0]).astype(int)], z_[np.rint(X[:, 1]).astype(int)]
V = fem.functionspace(m, ("Lagrange", 2, (2,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); r = ufl.SpatialCoordinate(m)[0]; la, mu = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu); e = lambda w: ufl.as_matrix([[w[0].dx(0), 0, .5*(w[0].dx(1)+w[1].dx(0))], [0, w[0]/r, 0], [.5*(w[0].dx(1)+w[1].dx(0)), 0, w[1].dx(1)]]); sg = lambda w: la*ufl.tr(e(w))*ufl.Identity(3)+2*mu*e(w)
P = fem.functionspace(m, ("Lagrange", 1)); q = fem.Function(P); crack = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], 0) & (x[0] < 1+1e-9)); ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 1, np.sort(crack), np.ones(len(crack), np.int32))); dof = lambda k, f: fem.locate_dofs_geometrical((V.sub(k), V.sub(k).collapse()[0]), f)[0]
bc = [fem.dirichletbc(np.float64(0), dof(0, lambda x: np.isclose(x[0], 0)), V.sub(0)), fem.dirichletbc(np.float64(0), dof(1, lambda x: np.isclose(x[1], 0) & (x[0] > 1-1e-9)), V.sub(1))]; A = assemble_matrix(fem.form(ufl.inner(sg(u), e(v))*r*ufl.dx), bcs=bc); A.assemble(); k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps")
Lf = fem.form(q*v[1]*r*ds(1)); Xp, Xu = P.tabulate_dof_coordinates(), V.tabulate_dof_coordinates(); on = np.where((np.abs(Xp[:, 1]) < 1e-12) & (Xp[:, 0] < 1+1e-9))[0]; on = on[np.argsort(Xp[on, 0])]; x = Xp[on, 0]; ou = np.array([np.argmin(np.hypot(Xu[:, 0]-s, Xu[:, 1])) for s in x]); N = len(x); C, kk = np.zeros((N, N)), np.zeros(N); fixed = np.concatenate([b_.dof_indices()[0] for b_ in bc]); U = fem.Function(V)
for j, d in enumerate(on):
    q.x.array[:] = 0; q.x.array[d] = 1; f = assemble_vector(Lf); fa = f.array.copy(); fa[fixed] = 0; y = A.createVecRight(); k.solve(PETSc.Vec().createWithArray(fa), y); U.x.array[:] = y.array; C[:, j] = 2*y.array[2*ou+1]
kk = intensity(x, C); np.savez("solid.npz", x=x, C=C, k=kk); w = C.sum(1); print("RESULT unknowns", len(U.x.array), "nodes", N, "opening, largest error / largest opening", np.abs(w-exact_opening(x)).max()/(8/np.pi), "K", kk.sum(), "exact", 2/np.sqrt(np.pi), kk.sum()/(2/np.sqrt(np.pi))-1, "wall", time.time()-t0)
