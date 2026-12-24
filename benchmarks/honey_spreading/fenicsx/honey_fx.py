"""FEniCSx: linear cells along the plate. python honey_fx.py"""
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from honey import *
t0 = time.time(); runs = {}
for kind in POWER:
    m = mesh.create_unit_interval(MPI.COMM_WORLD, N); m.geometry.x[:, 0] *= WIDE[kind]; V = fem.functionspace(m, ("Lagrange", 1)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); h = fem.Function(V); r = 2*ufl.pi*ufl.SpatialCoordinate(m)[0] if kind == "round" else 1.; F = h**3*h.dx(0)*v.dx(0)*r*ufl.dx; f, J = fem.form(F), fem.form(ufl.derivative(F, h, u)); csr = lambda a: fem.assemble_matrix(a).to_scipy().tocsr().copy(); M = csr(fem.form(u*v*r*ufl.dx)); x = V.tabulate_dof_coordinates()[:, 0]; o = np.argsort(x)
    def flux(q): h.x.array[:] = q; return fem.assemble_vector(f).array.copy(), csr(J)
    runs[kind] = (x[o], [(t, q[o]) for t, q in spread(kind, x, M, flux)])
judge(runs, N+1, time.time()-t0)
