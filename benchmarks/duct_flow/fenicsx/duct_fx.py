"""FEniCSx: quadratic bricks for the speed, linear for the pressure. The speed is given at the inflow, as in OpenFOAM. python duct_fx.py [CELLS]"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from duct import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5; t0 = time.time(); m = mesh.create_box(MPI.COMM_WORLD, [[0, 0, 0], [LONG, 1, 1]], [2*n, n, n], mesh.CellType.hexahedron); EL = basix.ufl.element; W = fem.functionspace(m, basix.ufl.mixed_element([EL("Lagrange", "hexahedron", 2, shape=(3,)), EL("Lagrange", "hexahedron", 1)])); V, _ = W.sub(0).collapse(); w = fem.Function(W); u, p = ufl.split(w); v, q = ufl.TestFunctions(W); g = ufl.grad
F = (NU*ufl.inner(g(u), g(v))+ufl.inner(ufl.dot(g(u), u), v)-p*ufl.div(v)-q*ufl.div(u))*ufl.dx; wall = lambda x: np.isclose(x[1]*(1-x[1])*x[2]*(1-x[2]), 0); ui, u0 = fem.Function(V), fem.Function(V); ui.x.array[::3] = MEAN; L = lambda f: fem.locate_dofs_geometrical((W.sub(0), V), f)
bcs = [fem.dirichletbc(ui, L(lambda x: np.isclose(x[0], 0) & ~wall(x)), W.sub(0)), fem.dirichletbc(u0, L(wall), W.sub(0))]; pr = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="d", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-10}); pr.solve(); assert pr.solver.getConvergedReason() > 0
U, P = w.sub(0).collapse(), w.sub(1).collapse(); X = V.tabulate_dof_coordinates(); k = np.isclose(X[:, 0], 1.6); ds = ufl.dS; Y = P.function_space.tabulate_dof_coordinates(); at = lambda x: P.x.array[np.isclose(Y[:, 0], x)].mean(); mean = fem.assemble_scalar(fem.form(U[0]*ufl.ds(subdomain_data=mesh.meshtags(m, 2, (f := np.sort(mesh.locate_entities_boundary(m, 2, lambda x: np.isclose(x[0], LONG)))), np.ones(len(f), np.int32)))(1)))
judge("fenicsx", X[k, 1], X[k, 2], U.x.array[::3][k]/mean, (at(1.4)-at(1.8))/.4/(NU*mean), time.time()-t0, W.dofmap.index_map.size_global)
