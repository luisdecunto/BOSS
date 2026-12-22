"""Left half (0 < x < 1) in FEniCSx: takes the temperature of the interface from GetFEM, returns the heat flux. Exact: u = 1 + x^2 + 3 y^2 + 1.2 t."""
import json, sys, time
import numpy as np, precice, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
n = int(sys.argv[1]); t0 = time.time(); m = mesh.create_unit_square(MPI.COMM_WORLD, n, n); V = fem.functionspace(m, ("Lagrange", 2)); X = V.tabulate_dof_coordinates(); ue = lambda x, t: 1+x[0]**2+3*x[1]**2+1.2*t
u, v, un, uh = ufl.TrialFunction(V), ufl.TestFunction(V), fem.Function(V), fem.Function(V); un.interpolate(lambda x: ue(x, 0)); b = fem.Function(V); f = 1.2-2-6; D = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 0) | np.isclose(x[1], 1) | np.isclose(x[0], 1)); I = np.where(np.isclose(X[:, 0], 1))[0]; I = I[np.argsort(X[I, 1])]
p = precice.Participant("FEniCSx", "precice-config.xml", 0, 1); ids = p.set_mesh_vertices("Left-Mesh", X[I, :2]); p.initialize(); dt = p.get_max_time_step_size(); k = fem.Constant(m, dt); lp = LinearProblem(u*v*ufl.dx+k*ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx, (un+k*f)*v*ufl.dx, bcs=[fem.dirichletbc(b, D)], u=uh, petsc_options=dict(ksp_type="preonly", pc_type="lu"))
W = fem.functionspace(m, ("DG", 1)); g = fem.Function(W); ge = fem.Expression(uh.dx(0), W.element.interpolation_points()); tree = mesh.locate_entities(m, 2, lambda x: x[0] > 1-1.01/n); mid = mesh.compute_midpoints(m, 2, tree); m.topology.create_connectivity(1, 2); fc = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], 1)); fm = mesh.compute_midpoints(m, 1, fc)[:, 1]; f2c = m.topology.connectivity(1, 2); cells = np.array([f2c.links(fc[np.abs(fm-y).argmin()])[0] for y in X[I, 1]])
t, its, err = 0., 0, 0.
while p.is_coupling_ongoing():
    if p.requires_writing_checkpoint(): save, ts = un.x.array.copy(), t
    b.x.array[:] = ue(X.T, t+dt); b.x.array[I[1:-1]] = p.read_data("Left-Mesh", "Temperature", ids, dt)[1:-1]; lp.solve(); g.interpolate(ge); p.write_data("Left-Mesh", "Flux", ids, g.eval(X[I], cells).ravel()); p.advance(dt); its += 1
    if p.requires_reading_checkpoint(): un.x.array[:] = save; t = ts
    else: un.x.array[:] = uh.x.array; t += dt; err = max(err, np.abs(uh.x.array-ue(X.T, t)).max())
p.finalize(); np.savez(f"fields_left_{sys.argv[2]}.npz", x=X[:, :2], u=uh.x.array); print("RESULT FEniCSx", dict(max_error=float(err), iterations=its, windows=round(t/dt), wall=time.time()-t0)); json.dump(dict(max_error=float(err), iterations=its, windows=round(t/dt)), open(f"left_{sys.argv[2]}.json", "w"))
