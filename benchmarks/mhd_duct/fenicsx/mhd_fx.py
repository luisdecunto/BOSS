"""FEniCSx: speed and field together, quadratic quadrilaterals, a quarter of the duct. python mhd_fx.py [CELLS]"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from mhd import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 32; rows, out = [], {}
for kind, Ha in CASES:
    t0 = time.time(); m = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral); gx, gy = grid(n, Ha); X = m.geometry.x; X[:, 0], X[:, 1] = np.interp(X[:, 0], np.linspace(0, 1, n+1), gx), np.interp(X[:, 1], np.linspace(0, 1, n+1), gy)
    V = fem.functionspace(m, basix.ufl.element("Lagrange", "quadrilateral", 2, shape=(2,))); (u, b), (v, w) = ufl.TrialFunctions(V), ufl.TestFunctions(V); g = ufl.grad
    a = (ufl.dot(g(u), g(v))+ufl.dot(g(b), g(w))-Ha*b.dx(1)*v-Ha*u.dx(1)*w)*ufl.dx; side = lambda i, f: fem.dirichletbc(0., fem.locate_dofs_geometrical((V.sub(i), V.sub(i).collapse()[0]), f)[0], V.sub(i)); R, T, B = (lambda x: np.isclose(x[0], 1)), (lambda x: np.isclose(x[1], 1)), (lambda x: np.isclose(x[1], 0))
    bc = [side(0, R), side(0, T), side(1, R), side(1, B)]+([side(1, T)] if kind == "shercliff" else [])                  # the middle: u is even and b odd in y
    s = LinearProblem(a, v*ufl.dx, bcs=bc, petsc_options_prefix="mhd", petsc_options=dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")).solve(); Q = 4*fem.assemble_scalar(fem.form(s[0]*ufl.dx)); P = V.tabulate_dof_coordinates(); z = s.x.array.reshape(-1, 2)
    rows.append(judge(kind, Ha, Q, P[:, 0], P[:, 1], z[:, 0], z[:, 1], len(s.x.array), time.time()-t0)); out[f"{kind}_{Ha:g}"] = np.c_[P[:, :2], z]
store(rows); np.savez("fields.npz", **out)
