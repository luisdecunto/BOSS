"""The flow in the L, really calculated: steady Navier-Stokes in FEniCSx, liquid enters at the top and leaves at the end of the foot. Writes the stream function (flow.npz).
python flow.py [REYNOLDS]"""
import sys, gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
RE = float(sys.argv[1]) if len(sys.argv) > 1 else 95.; H, W, F = 1., .23, .54          # height, width of the stroke, length of the foot
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; o.fuse([(2, o.addRectangle(0, 0, 0, W, H))], [(2, o.addRectangle(0, 0, 0, F, W))]); o.synchronize()
gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1); gmsh.option.setNumber("Mesh.MeshSizeMax", .011); gmsh.model.mesh.generate(2); m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize()
V, Q = fem.functionspace(m, ("Lagrange", 2, (2,))), fem.functionspace(m, ("Lagrange", 1)); u, p = fem.Function(V), fem.Function(Q); v, q = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q)); nu = fem.Constant(m, W/20.); g, i = ufl.grad, ufl.inner
A = (i(ufl.dot(g(u), u), v)+nu*i(g(u), g(v))-p*ufl.div(v)-q*ufl.div(u))*ufl.dx; vin, z = fem.Function(V), fem.Function(V); vin.interpolate(lambda x: np.vstack([0*x[0], -6*x[0]*(W-x[0])/W**2]))
top, out = (lambda x: x[1] > H-1e-9), (lambda x: x[0] > F-1e-9); m.topology.create_connectivity(1, 2); fx = mesh.exterior_facet_indices(m.topology); c = mesh.compute_midpoints(m, 1, fx).T; wall = fx[~top(c) & ~out(c)]
bcs = [fem.dirichletbc(vin, fem.locate_dofs_geometrical(V, top)), fem.dirichletbc(z, fem.locate_dofs_topological(V, 1, wall))]
P = petsc.NonlinearProblem(ufl.extract_blocks(A), [u, p], bcs=bcs, petsc_options_prefix="l_", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-9})
for r in (20, 60, RE): nu.value = W/r; P.solve(); assert P.solver.getConvergedReason() > 0; print("Re", r, "iterations", P.solver.getIterationNumber())
S = fem.functionspace(m, ("Lagrange", 2)); a, b = ufl.TrialFunction(S), ufl.TestFunction(S); inner = lambda x: ((x[0] > W-1e-9) & (x[1] > W-1e-9)); outer = lambda x: (x[0] < 1e-9) | (x[1] < 1e-9)          # stream function: 0 on the outer wall, 1 on the inner wall
val = fem.Function(S); val.interpolate(lambda x: np.where(top(x), (3*(x[0]/W)**2-2*(x[0]/W)**3), np.where(inner(x), 1., 0.))); d = np.unique(np.r_[fem.locate_dofs_geometrical(S, top), fem.locate_dofs_geometrical(S, inner), fem.locate_dofs_geometrical(S, outer)])
psi = petsc.LinearProblem(i(g(a), g(b))*ufl.dx, (ufl.dot(ufl.as_vector([-u[1], u[0]])/W, g(b)))*ufl.dx, bcs=[fem.dirichletbc(val, d)], petsc_options_prefix="s_", petsc_options={"ksp_type": "preonly", "pc_type": "lu"}).solve()
X = S.tabulate_dof_coordinates()[:, :2]; t = S.dofmap.list; t = np.concatenate([t[:, k] for k in ([0, 5, 4], [5, 1, 3], [4, 3, 2], [3, 4, 5])]); np.savez_compressed("flow.npz", x=X, tri=t, psi=psi.x.array, reynolds=RE); print("stream function", psi.x.array.min(), psi.x.array.max())
