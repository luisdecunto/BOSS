"""FEniCSx has no beam elements: ordinary cells of degree 4 along the rod, where the kinks between cells are held closed by a weak term (interior penalty). python rod_fx.py"""
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from rod import *
t0 = time.time(); m = mesh.create_unit_interval(MPI.COMM_WORLD, N//2); V = fem.functionspace(m, ("Lagrange", 4)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); n = ufl.FacetNormal(m); d2 = lambda w: w.dx(0).dx(0); kink = lambda w: ufl.jump(ufl.grad(w), n)
x = ufl.SpatialCoordinate(m)[0]; held = ufl.conditional(ufl.gt(x, .5), 1., 0.); slope = lambda w: w.dx(0); p = 4*16*(N//2); csr = lambda a: fem.assemble_matrix(fem.form(a)).to_scipy().tocsr().copy(); K = csr(d2(u)*d2(v)*ufl.dx+(-ufl.avg(d2(u))*kink(v)-ufl.avg(d2(v))*kink(u)+p*kink(u)*kink(v))*ufl.dS+held*(-d2(u)*slope(v)-d2(v)*slope(u)+p*slope(u)*slope(v))*ufl.ds); M = csr(u*v*ufl.dx)          # last part: no turning at the held end
X = V.tabulate_dof_coordinates()[:, 0]; free = np.where(X < 1-1e-9)[0]; f = fem.Function(V); W = fem.functionspace(m, ("DG", 2)); e = fem.Expression(d2(f), W.element.interpolation_points); c = fem.Function(W); Y = W.tabulate_dof_coordinates()[:, 0]; o = np.argsort(Y, kind="stable")
def curvature(w): f.x.array[:] = 0; f.x.array[free] = w; c.interpolate(e); return c.x.array[o].copy()
K, M = K[free][:, free], M[free][:, free]; T, C = march(K, M, (1-X[free])**2/2, curvature); judge(Y[o], T, C, len(X), time.time()-t0)
