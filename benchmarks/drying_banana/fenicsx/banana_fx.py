"""FEniCSx: 9-node cells, axisymmetric; water first, then temperature in every step, both implicit. python banana_fx.py [CELLS]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from banana import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 16; t0 = time.time(); m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [2*n, n], mesh.CellType.quadrilateral); X = m.geometry.x; X[:, 0] = RAD*(1-(1-X[:, 0])**2); X[:, 1] = HALF*(1-(1-X[:, 1])**2)
V = fem.functionspace(m, ("Lagrange", 2)); M, Mo, T, To, s = fem.Function(V), fem.Function(V), fem.Function(V), fem.Function(V), ufl.TestFunction(V); r = ufl.SpatialCoordinate(m)[0]; dt = fem.Constant(m, 1.); hT, hm = fem.Constant(m, 1.), fem.Constant(m, 1.); f = np.sort(mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], RAD) | np.isclose(x[1], HALF))); ds = ufl.ds(subdomain_data=mesh.meshtags(m, 1, f, np.full(len(f), 1, "i4")))(1); dx = ufl.dx(metadata={"quadrature_degree": 6}); w = "100*M/(1+M)"
cp, k = eval(CP.format(w=w)), eval(COND.format(w=w)); rho = DRY*(1+M); leave = hm*DRY*(M-ME)          # water leaving, kg/m2/s
O = {"snes_rtol": 1e-10, "snes_atol": 1e-14, "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}; g = ufl.grad
wa = NonlinearProblem((M-Mo)/dt*s*r*dx+D*ufl.dot(g(M), g(s))*r*dx+hm*(M-ME)*s*r*ds, M, petsc_options_prefix="w", petsc_options=O); he = NonlinearProblem((rho*cp*(T-To)/dt*s+k*ufl.dot(g(T), g(s)))*r*dx-(hT*(AIR-T)-leave*HFG)*s*r*ds, T, petsc_options_prefix="t", petsc_options={**O, "snes_atol": 1e-9}); mean = lambda F: fem.assemble_scalar(F)/vol; vol = fem.assemble_scalar(fem.form(fem.Constant(m, 1.)*r*dx)); fM, fT = fem.form(M*r*dx), fem.form(T*r*dx); P = V.tabulate_dof_coordinates(); mid = int(np.argmin(np.hypot(P[:, 0], P[:, 1]))); runs, keep = {}, {}
for v in (.7, .5):
    hT.value, hm.value = transfer(v); M.x.array[:] = Mo.x.array[:] = M0; T.x.array[:] = To.x.array[:] = T0; o = dict(t=[0.], water=[M0], middle=[M0], temp=[T0]); shots = [(0., M.x.array.astype("f4").copy(), T.x.array.astype("f4").copy())]
    for i in range(1, len(TIMES)):
        dt.value = TIMES[i]-TIMES[i-1]; wa.solve(); he.solve(); assert min(p.solver.getConvergedReason() for p in (wa, he)) > 0; Mo.x.array[:] = M.x.array; To.x.array[:] = T.x.array; o["t"].append(TIMES[i]); o["water"].append(mean(fM)); o["middle"].append(M.x.array[mid]); o["temp"].append(mean(fT))
        if i % 5 == 0: shots.append((TIMES[i], M.x.array.astype("f4").copy(), T.x.array.astype("f4").copy()))
    runs[v] = o; keep.update({f"t{v}": [q[0] for q in shots], f"M{v}": [q[1] for q in shots], f"T{v}": [q[2] for q in shots]})
np.savez_compressed("fields_banana.npz", x=P[:, :2], **keep); judge(runs, time.time()-t0, 2*len(P))
