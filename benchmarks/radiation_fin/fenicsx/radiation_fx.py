"""FEniCSx: fin in two dimensions, ball axisymmetric; elements of degree 2, Newton, implicit trapezoidal steps. python radiation_fx.py"""
import time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from radiation import *
t0 = time.time(); W = MPI.COMM_WORLD; O = {"snes_type": "newtonls", "snes_linesearch_type": "none", "snes_rtol": 1e-11, "snes_atol": 1e-10, "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
m = mesh.create_rectangle(W, [[0, 0], [LONG, THICK/2]], [150, 2], mesh.CellType.quadrilateral); V = fem.functionspace(m, ("Lagrange", 2)); T, v = fem.Function(V), ufl.TestFunction(V); top = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], THICK/2)); ds = ufl.ds(subdomain_data=mesh.meshtags(m, 1, np.sort(top), np.full(len(top), 1, "i4"))); T.x.array[:] = ROOT; root = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0))
F = KF*ufl.dot(ufl.grad(T), ufl.grad(v))*ufl.dx+EF*S*T**4*v*ds(1); p = NonlinearProblem(F, T, bcs=[fem.dirichletbc(ROOT, root, V)], petsc_options_prefix="fin", petsc_options=O); p.solve(); assert p.solver.getConvergedReason() > 0; X = V.tabulate_dof_coordinates(); k = np.where(X[:, 1] < 1e-12)[0]; f = dict(x=X[k, 0], T=T.x.array[k], heat=2*fem.assemble_scalar(fem.form(EF*S*T**4*ds(1)))); n = len(X); np.savez("fields_fin.npz", x=X[:, :2], T=T.x.array)
m = mesh.create_rectangle(W, [[0, 0], [1, 1]], [8, 12], mesh.CellType.quadrilateral)          # coordinates: radius / RB and angle / 90 degrees
V = fem.functionspace(m, ("Lagrange", 2)); s, q = ufl.SpatialCoordinate(m); R, A = RB*s, np.pi/2*q; T, T0, v = fem.Function(V), fem.Function(V), ufl.TestFunction(V); jv = R*R*ufl.cos(A)*RB*np.pi/2; g = lambda f: ufl.as_vector([f.dx(0)/RB, f.dx(1)/(np.pi/2)/R]); rim = np.sort(mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], 1))); ja, da = RB**2*ufl.cos(A)*np.pi/2, ufl.ds(subdomain_data=mesh.meshtags(m, 1, rim, np.full(len(rim), 1, "i4")))(1)
T.x.array[:] = T0.x.array[:] = HOT; dt = TIMES[1]-TIMES[0]; rest = lambda f: KB*ufl.dot(g(f), g(v))*jv*ufl.dx+EB*S*f**4*v*ja*da; F = RC*(T-T0)*v*jv*ufl.dx+.5*dt*(rest(T)+rest(T0)); p = NonlinearProblem(F, T, petsc_options_prefix="ball", petsc_options=O); X = V.tabulate_dof_coordinates(); i, j = (int(np.argmin(np.hypot(X[:, 0]-c, X[:, 1]-.5))) for c in (0, 1)); b = dict(t=[0.], surface=[HOT], middle=[HOT])
for t in TIMES[1:]: p.solve(); assert p.solver.getConvergedReason() > 0; T0.x.array[:] = T.x.array; b["t"].append(float(t)); b["surface"].append(T.x.array[j]); b["middle"].append(T.x.array[i])
judge(f, b, time.time()-t0, n+len(X))
