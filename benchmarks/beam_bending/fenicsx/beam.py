import json, sys, time, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
d = gio.read_from_msh(f"beam_{sys.argv[1]}.msh", MPI.COMM_WORLD, 0, gdim=3); m = d.mesh; t0 = time.time(); V = fem.functionspace(m, ("Lagrange", 2, (3,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); e = lambda w: ufl.sym(ufl.grad(w)); mu, la = 1/2.6, .3/1.3/.4
D = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0)); s = LinearProblem(2*mu*ufl.inner(e(u), e(v))*ufl.dx+la*ufl.div(u)*ufl.div(v)*ufl.dx, ufl.inner(fem.Constant(m, (0., 0., -1e-4)), v)*ufl.dx, bcs=[fem.dirichletbc(np.zeros(3), D, V)], petsc_options_prefix="b_", petsc_options=dict(ksp_type="preonly", pc_type="cholesky", pc_factor_mat_solver_type="mumps")).solve(); s = s[0] if isinstance(s, tuple) else s
x = V.tabulate_dof_coordinates(); k = np.where(np.isclose(x[:, 0], 5))[0]; tip, sol, n = float(s.x.array.reshape(-1, 3)[k, 2].min()), time.time()-t0, len(s.x.array); json.dump(dict(tip=tip, solve_s=sol, unknowns=n), open(f"beam_{sys.argv[1]}.json", "w")); np.savez_compressed(f"fields_beam_{sys.argv[1]}.npz", x=x, u=s.x.array.reshape(-1, 3)); print("RESULT tip %.8f solve %.2f dofs %d" % (tip, sol, n))
