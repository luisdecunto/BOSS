"""The flow in the S, really calculated: steady Navier-Stokes in FEniCSx, liquid enters at the upper end. Writes the stream function (flow_s.npz).
python flow_s.py [REYNOLDS]"""
import os, sys; sys.path.insert(0, "..")
import gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
RE = float(sys.argv[1]) if len(sys.argv) > 1 else 120.; W = .23; p = np.load("s_line.npy")/100; p[:, 1] = 1-p[:, 1]
s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; d = np.gradient(p, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; nx, ny = 28, 300; i = np.linspace(0, s[-1], ny+1); C = np.c_[np.interp(i, s, p[:, 0]), np.interp(i, s, p[:, 1])]; N = np.c_[np.interp(i, s, n[:, 0]), np.interp(i, s, n[:, 1])]; N /= np.hypot(*N.T)[:, None]
m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, -.5], [1, .5]], [ny, nx], mesh.CellType.quadrilateral); q = m.geometry.x.copy(); k = np.rint(q[:, 0]*ny).astype(int); e = q[:, 1].copy(); m.geometry.x[:, :2] = C[k]+W*e[:, None]*N[k]      # the grid follows the letter
m.topology.create_connectivity(1, 2); fx = mesh.exterior_facet_indices(m.topology); g2 = mesh.entities_to_geometry(m, 1, fx); K, E = k[g2], e[g2]; top, out = (K == 0).all(1), (K == ny).all(1); left, right = (E < -.499).all(1), (E > .499).all(1)
V, Q, S = fem.functionspace(m, ("Lagrange", 2, (2,))), fem.functionspace(m, ("Lagrange", 1)), fem.functionspace(m, ("Lagrange", 2)); u, pr = fem.Function(V), fem.Function(Q); v, r = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q)); nu = fem.Constant(m, .01); g, I = ufl.grad, ufl.inner
A = (I(ufl.dot(g(u), u), v)+nu*I(g(u), g(v))-pr*ufl.div(v)-r*ufl.div(u))*ufl.dx; vin, z = fem.Function(V), fem.Function(V); c0, n0, d0 = C[0], N[0], d[0]; eta = lambda x: ((x[0]-c0[0])*n0[0]+(x[1]-c0[1])*n0[1])/W; vin.interpolate(lambda x: np.vstack([1.5*(1-4*eta(x)**2)*d0[0], 1.5*(1-4*eta(x)**2)*d0[1]])); loc = lambda X, w: fem.locate_dofs_topological(X, 1, fx[w])
P = petsc.NonlinearProblem(ufl.extract_blocks(A), [u, pr], bcs=[fem.dirichletbc(vin, loc(V, top)), fem.dirichletbc(z, loc(V, left | right))], petsc_options_prefix="l_", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-9})
for R in [q for q in (20, 60, 100, 150, 200) if q < RE]+[RE]: nu.value = W/R; P.solve(); assert P.solver.getConvergedReason() > 0
a, b = ufl.TrialFunction(S), ufl.TestFunction(S); f0, f1, fi = fem.Function(S), fem.Function(S), fem.Function(S); f1.x.array[:] = 1; h = lambda x: .5+1.5*eta(x)-2*eta(x)**3; fi.interpolate(h)          # stream function: 0 on one wall, 1 on the other
sg = np.sign(d0[0]*n0[1]-d0[1]*n0[0]); L = ufl.dot(ufl.as_vector([-u[1], u[0]])*sg/W, g(b))*ufl.dx; psi = petsc.LinearProblem(I(g(a), g(b))*ufl.dx, L, bcs=[fem.dirichletbc(fi, loc(S, top)), fem.dirichletbc(f0, loc(S, left)), fem.dirichletbc(f1, loc(S, right))], petsc_options_prefix="t_", petsc_options={"ksp_type": "preonly", "pc_type": "lu"}).solve()
X = S.tabulate_dof_coordinates()[:, :2]; t = S.dofmap.list; T = np.concatenate([t[:, w] for w in ([0, 4, 8], [0, 8, 5], [4, 1, 6], [4, 6, 8], [5, 8, 7], [5, 7, 2], [8, 6, 3], [8, 3, 7])]); np.savez_compressed("flow_s.npz", x=X, tri=T, psi=psi.x.array, reynolds=RE); print("stream function", psi.x.array.min(), psi.x.array.max())
