"""FEniCSx: cells with 8/9 nodes, axisymmetric, trapezoidal steps (for the spot slightly on the implicit side, 0.57). python drying_fx.py [CELLS]"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from drying import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40; t0 = time.time(); W = MPI.COMM_WORLD; out, keep, size = {}, {}, 0
OPT = {"snes_type": "newtonls", "snes_linesearch_type": "none", "snes_rtol": 1e-9, "snes_atol": 1e-13, "snes_max_it": 30, "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
for part in ("slice", "spot"):
    wet = part == "spot"; TH = .57 if wet else .5; top, cells, times = ((RAD, HALF), (2*n, n), T_SLICE) if not wet else ((SIZE, SIZE), (2*n, 2*n), T_SPOT); m = mesh.create_rectangle(W, [[0, 0], top], cells, mesh.CellType.quadrilateral)
    if not wet: X = m.geometry.x; X[:, 0] = RAD*(1-(1-X[:, 0]/RAD)**1.5); X[:, 1] = HALF*(1-(1-X[:, 1]/HALF)**1.5)                      # smaller cells at the dry sides
    V = fem.functionspace(m, ("Lagrange", 1 if wet else 2)); u, u0, v = fem.Function(V), fem.Function(V), ufl.TestFunction(V); r = ufl.SpatialCoordinate(m)[0]; dt = fem.Constant(m, 1.); P = V.tabulate_dof_coordinates(); f = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], top[0]) | np.isclose(x[1], top[1])); f.sort(); ds = ufl.ds(subdomain_data=mesh.meshtags(m, 1, f, np.full(len(f), 1, "i4")))
    u.interpolate(lambda x: spot(np.hypot(x[0], x[1]), 1.) if wet else np.ones(len(x[0]))); u0.x.array[:] = u.x.array
    flow = lambda a: (ufl.max_value(a, 0)+1e-7)*ufl.grad(a) if wet else D*ufl.grad(a); rest = lambda a: ufl.dot(flow(a), ufl.grad(v))*r*ufl.dx+fem.Constant(m, 0. if wet else HM)*a*v*r*ds(1)
    F = (u-u0)*v*r*ufl.dx+dt*(TH*rest(u)+(1-TH)*rest(u0)); pb = NonlinearProblem(F, u, petsc_options_prefix=part, petsc_options=OPT); tot = fem.form(u*r*ufl.dx); vol = fem.assemble_scalar(fem.form(fem.Constant(m, 1.)*r*ufl.dx)); size += len(P); near = lambda x, y: int(np.argmin(np.hypot(P[:, 0]-x, P[:, 1]-y)))
    axis = np.where(P[:, 0] < 1e-9)[0]; axis = axis[np.argsort(P[axis, 1])]; dia = np.where(np.abs(P[:, 0]-P[:, 1]) < 1e-9)[0]; dia = dia[np.argsort(P[dia, 0])]; o = dict(t=[], left=[], centre=[], rim=[]) if not wet else dict(t=[], total=[], centre=[], edge=[], edge45=[]); shots = []
    def note(t):
        a = u.x.array; o["t"].append(float(t)); o["centre"].append(a[near(0, 0)]); q = fem.assemble_scalar(tot); shots.append(a.astype("f4").copy())
        if wet: o["total"].append(4*np.pi*q); o["edge"].append(measured_edge(P[axis, 1], a[axis])); o["edge45"].append(measured_edge(np.hypot(P[dia, 0], P[dia, 1]), a[dia]))
        else: o["left"].append(q/vol); o["rim"].append(a[near(*top)])
    note(times[0])
    for i in range(1, len(times)):
        dt.value = times[i]-times[i-1]; pb.solve(); assert pb.solver.getConvergedReason() > 0, (part, i); u0.x.array[:] = u.x.array; note(times[i])
    out[part] = o; keep.update({part+"_x": P[:, :2], part: np.array(shots[::2]), part+"_t": times[::2]})
np.savez_compressed("fields_drying.npz", **keep); judge(out, time.time()-t0, size)
