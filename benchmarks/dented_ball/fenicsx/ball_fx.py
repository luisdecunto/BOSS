"""FEniCSx: triangles; w cubic, u and v quadratic; the slope of w may jump between cells, and the jumps are held small (interior penalty). python ball.py, then python ball_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from ball import *
class Shell:
    def __init__(s, beta=8.):
        d = np.load("mesh.npz"); m = s.m = mesh.create_mesh(MPI.COMM_WORLD, d["t"].astype("i8"), basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)), d["x"]); m.topology.create_connectivity(1, 2); el, e3 = basix.ufl.element("Lagrange", "triangle", 2), basix.ufl.element("Lagrange", "triangle", 3); W = fem.functionspace(m, basix.ufl.mixed_element([el, el, e3])); s.f = w_ = fem.Function(W); P = s.P = fem.functionspace(m, e3); s.w0, s.wf = fem.Function(P), fem.Function(P); u, v, w = ufl.split(w_); TT, U = ufl.TestFunction(W), ufl.TrialFunction(W); g = ufl.grad; z = g(s.w0); t = g(w)+z; ex, ey, gm = u.dx(0)+w+t[0]**2/2-z[0]**2/2, v.dx(1)+w+t[1]**2/2-z[1]**2/2, u.dx(1)+v.dx(0)+t[0]*t[1]-z[0]*z[1]; k = g(g(w)); A, D = T/(1-NU**2), T**3/K12; dx, dS, ds = (q(metadata=dict(quadrature_degree=6)) for q in (ufl.dx, ufl.dS, ufl.ds)); n = ufl.FacetNormal(m); h = ufl.CellDiameter(m)
        mom = lambda f: D*((1-NU)*ufl.dot(n, g(g(f))*n)+NU*ufl.div(g(f))); turn = lambda f: ufl.dot(g(f), n); J = turn(w)("+")+turn(w)("-"); E = (A/2*(ex**2+ey**2+2*NU*ex*ey+(1-NU)/2*gm**2)+D/2*((1-NU)*ufl.inner(k, k)+NU*ufl.tr(k)**2))*dx+(-ufl.avg(mom(w))*J+beta*D/2/ufl.avg(h)*J**2)*dS+(-mom(w)*turn(w)+beta*D/h*turn(w)**2)*ds; F = ufl.derivative(E, w_, TT); s.F, s.J = fem.form(F), fem.form(ufl.derivative(F, w_, U)); s.n = W.dofmap.index_map.size_global; s.mass = s.mat(fem.form(ufl.inner(U, TT)*dx)); fac = mesh.locate_entities_boundary(m, 1, lambda x: np.hypot(x[0], x[1]) > HALF*(1-1e-9)); s.fixed = np.unique(np.concatenate([fem.locate_dofs_topological(W.sub(q), 1, fac) for q in range(3)])); s.free = np.setdiff1d(np.arange(s.n), s.fixed); s.mw = np.ravel(W.sub(2).collapse()[1]); s.X = P.tabulate_dof_coordinates()[:, :2]; s.tip = int(s.mw[np.abs(s.X).max(1).argmin()]); s.cells = {}
    def mat(s, f): M = petsc.assemble_matrix(f); M.assemble(); i, j, a = M.getValuesCSR(); M.destroy(); return sp.csr_matrix((a, j, i), shape=(s.n, s.n))
    def isw(s, keep): return np.isin(keep, s.mw)
    def system(s, q): s.f.x.array[:] = q; b = petsc.assemble_vector(s.F); r = b.array.copy(); b.destroy(); return r, s.mat(s.J)
    def at(s, q, x, y):
        p = np.c_[x, y, 0*x]; key = (len(x), float(x.sum()), float(np.abs(y).sum()))
        if key not in s.cells: c = geometry.compute_colliding_cells(s.m, geometry.compute_collisions_points(geometry.bb_tree(s.m, 2), p), p); s.cells[key] = np.array([c.links(i)[0] for i in range(len(p))])
        s.wf.x.array[:] = q[s.mw]; return s.wf.eval(p, s.cells[key]).ravel()
    def dent(s, f): s.w0.x.array[:] = f(s.X[:, 0], s.X[:, 1])
if __name__ == "__main__": run(Shell)
