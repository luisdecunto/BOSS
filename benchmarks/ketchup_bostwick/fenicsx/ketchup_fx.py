"""FEniCSx: linear cells along the channel. python ketchup_fx.py"""
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from ketchup import *
t0 = time.time(); runs = {}
for k, n in LIQUIDS.items():
    m = mesh.create_unit_interval(MPI.COMM_WORLD, N); m.geometry.x[:, 0] *= WIDE; V = fem.functionspace(m, ("Lagrange", 1)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); h = fem.Function(V); s = h.dx(0); F = abs(h)**(2+1/n)*(s*s+1e-16)**((1/n-1)/2)*s*v.dx(0)*ufl.dx(metadata=dict(quadrature_degree=8)); f, J = fem.form(F), fem.form(ufl.derivative(F, h, u)); csr = lambda a: fem.assemble_matrix(a).to_scipy().tocsr().copy(); M = csr(fem.form(u*v*ufl.dx)); x = V.tabulate_dof_coordinates()[:, 0]; o = np.argsort(x)
    def flux(q): h.x.array[:] = q; return fem.assemble_vector(f).array.copy(), csr(J)
    runs[k] = (x[o], [(t, q[o]) for t, q in spread(n, x, M, flux)]); print(k, "%.0f s" % (time.time()-t0), flush=True)
judge(runs, N+1, time.time()-t0)
