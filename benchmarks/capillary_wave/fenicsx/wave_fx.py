"""FEniCSx: the surface is a line of the mesh. For a tiny wave the mesh stays flat, the height of the wave is an unknown of its own, driven by the vertical speed. Quadratic speed, linear pressure (with a jump at the surface), second order in time. python wave_fx.py CELLS"""
import sys, basix.ufl, ufl
from dolfinx import fem, mesh as dm
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from wave import *
n = int(sys.argv[1]); t0 = time.time(); s = np.linspace(-1, 1, 2*(n//2)+1); Y = np.sign(s)*(np.exp(3.2*np.abs(s))-1)/(np.exp(3.2)-1)*L/2          # rows, closer at the surface
m = dm.create_rectangle(MPI.COMM_WORLD, [[0, 0], [L/2, len(Y)-1]], [n//2, len(Y)-1], dm.CellType.quadrilateral); m.geometry.x[:, 1] = np.interp(m.geometry.x[:, 1], np.arange(len(Y)), Y); cell = m.basix_cell(); m.topology.create_connectivity(1, 2)          # half a wave
V = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", cell, 2, shape=(2,)), basix.ufl.element("DPC", cell, 1, discontinuous=True)])); (u, p), (v, q) = ufl.TrialFunctions(V), ufl.TestFunctions(V); w0 = fem.Function(V); U0, _ = w0.split(); x = ufl.SpatialCoordinate(m); mid = np.array(sorted(dm.locate_entities(m, 1, lambda z: np.isclose(z[1], 0))), "i4"); dS = ufl.dS(subdomain_data=dm.meshtags(m, 1, mid, np.ones(len(mid), "i4")))(1)
H, b1 = V.sub(0).sub(1).collapse(); h = fem.Function(H); S0, b0 = V.sub(0).sub(0).collapse(); bc = [fem.dirichletbc(fem.Function(H), fem.locate_dofs_geometrical((V.sub(0).sub(1), H), lambda z: np.isclose(np.abs(z[1]), L/2)), V.sub(0).sub(1)), fem.dirichletbc(fem.Function(S0), fem.locate_dofs_geometrical((V.sub(0).sub(0), S0), lambda z: np.isclose(z[0], 0) | np.isclose(z[0], L/2)), V.sub(0).sub(0))]; runs = {}; X = H.tabulate_dof_coordinates(); tip = int(np.argmin(np.hypot(X[:, 0]-L/2, X[:, 1]))); b1 = np.asarray(b1).ravel()
for name, P in PAIRS.items():
    low = ufl.conditional(ufl.lt(x[1], 0), 1., 0.); rho = low*P["lower"][0]+(1-low)*P["upper"][0]; mu = low*P["lower"][1]+(1-low)*P["upper"][1]; T = PERIODS/P["paper"][1]; N = 400; dt = T/N; D = lambda a: ufl.sym(ufl.grad(a)); g = P["sigma"]; dv = lambda a: ufl.avg(a.dx(0)); w0.x.array[:] = 0; h.x.array[:] = np.cos(2*np.pi*(X[:, 0]/L-.5))          # height / A; speeds / A as well
    a = fem.form((rho/dt*ufl.inner(u, v)+mu*ufl.inner(D(u), D(v))-p*ufl.div(v)-q*ufl.div(u))*ufl.dx+g*dt/4*dv(u[1])*dv(v[1])*dS); l = fem.form((rho/dt*ufl.inner(U0, v)-mu*ufl.inner(D(U0), D(v)))*ufl.dx-g*(dv(h)+dt/4*dv(U0[1]))*dv(v[1])*dS); A_ = petsc.assemble_matrix(a, bcs=bc); A_.assemble(); k = PETSc.KSP().create(); k.setOperators(A_); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); H_ = [1.]
    for i in range(N): b = petsc.assemble_vector(l); petsc.set_bc(b, bc); y = b.duplicate(); k.solve(b, y); old = w0.x.array[b1].copy(); w0.x.array[:] = y.array; h.x.array[:] += dt/2*(old+w0.x.array[b1]); H_.append(h.x.array[tip]); b.destroy(); y.destroy()
    runs[name] = (np.arange(N+1)*dt, np.array(H_))
judge(runs, dict(unknowns=V.dofmap.index_map.size_global*V.dofmap.index_map_bs), time.time()-t0)
