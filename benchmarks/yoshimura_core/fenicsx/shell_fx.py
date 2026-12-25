"""FEniCSx. python shell_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from shell import *
class Shell:
    """Cylinder as a closed surface of flat strips whose widths add up to the true circumference. u, v, w: quadratic; the slope of w may jump between cells, and the jumps are held small (interior penalty)."""
    def __init__(s, h, L, nx, ny, beta=8.):
        s.h, s.L = h, L; R = np.pi/ny/np.sin(np.pi/ny); i, j = np.meshgrid(np.arange(nx+1), np.arange(ny), indexing="ij"); th = 2*np.pi*j/ny; X = np.stack([R*np.cos(th), R*np.sin(th), i*L/nx], -1).reshape(-1, 3); node = lambda a, b: a*ny+b % ny; a, b = (q.ravel() for q in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")); cells = np.stack([node(a, b), node(a+1, b), node(a, b+1), node(a+1, b+1)], 1); m = s.m = mesh.create_mesh(MPI.COMM_WORLD, cells, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(3,)), X); m.topology.create_connectivity(1, 2); el = basix.ufl.element("Lagrange", "quadrilateral", 2); W = s.W = fem.functionspace(m, basix.ufl.mixed_element([el, el, el])); s.f = w_ = fem.Function(W); nc = m.topology.index_map(2).size_local; c = mesh.compute_midpoints(m, 2, np.arange(nc, dtype="i4")); r = np.hypot(c[:, 0], c[:, 1]); S = fem.functionspace(m, ("DG", 0, (3,))); e2 = fem.Function(S); e2.x.array[:] = np.c_[-c[:, 1]/r, c[:, 0]/r, 0*r].ravel(); e1 = ufl.as_vector((0., 0., 1.)); s.gap, s.hard = fem.Constant(m, 1e3), fem.Constant(m, 0.); s.w0 = fem.Function(fem.functionspace(m, el)); u, v, w = ufl.split(w_); T, U = ufl.TestFunction(W), ufl.TrialFunction(W); g = lambda f: (ufl.dot(ufl.grad(f), e1), ufl.dot(ufl.grad(f), e2)); H = lambda f: (lambda M: (ufl.dot(e1, M*e1), ufl.dot(e2, M*e2), ufl.dot(e1, M*e2)))(ufl.grad(ufl.grad(f)))
        A, D = h/(1-NU**2), h**3/12/(1-NU**2); z = g(s.w0); t = tuple(p+q for p, q in zip(g(w), z)); ex, ey, gm = g(u)[0]+t[0]**2/2-z[0]**2/2, g(v)[1]+w+t[1]**2/2-z[1]**2/2, g(u)[1]+g(v)[0]+t[0]*t[1]-z[0]*z[1]; k = H(w); dx, dS, ds = (q(metadata=dict(quadrature_degree=6)) for q in (ufl.dx, ufl.dS, ufl.ds)); n = ufl.FacetNormal(m); low = -s.gap-s.w0-w; hx, hy = L/nx, 2*np.pi/ny
        E = (A/2*(ex**2+ey**2+2*NU*ex*ey+(1-NU)/2*gm**2)+D/2*(k[0]**2+k[1]**2+2*NU*k[0]*k[1]+2*(1-NU)*k[2]**2)+s.hard/2*ufl.conditional(ufl.gt(low, 0), low, 0.)**2)*dx
        def M(f): q = H(f); a, b = ufl.dot(n, e1), ufl.dot(n, e2); return D*((q[0]+NU*q[1])*a**2+(q[1]+NU*q[0])*b**2+2*(1-NU)*q[2]*a*b)
        turn = lambda f: ufl.dot(ufl.grad(f), n); size = lambda n_: abs(ufl.dot(n_, e1))*hx+abs(ufl.dot(n_, e2))*hy; J = turn(w)("+")+turn(w)("-"); E += (-ufl.avg(M(w))*J+beta*D/2/ufl.avg(size(n))*J**2)*dS+(-M(w)*turn(w)+beta*D/hx*turn(w)**2)*ds
        F = ufl.derivative(E, w_, T); s.F, s.J = fem.form(F), fem.form(ufl.derivative(F, w_, U)); lin = (g(u)[0]+NU*(g(v)[1]+w), g(v)[1]+w+NU*g(u)[0], (1-NU)/2*(g(u)[1]+g(v)[0])); a, b = g(T[2]), g(U[2]); s.Gf = fem.form(A*(lin[0]*a[0]*b[0]+lin[1]*a[1]*b[1]+lin[2]*(a[0]*b[1]+a[1]*b[0]))*dx); s.n = W.dofmap.index_map.size_global; P, s.mw = W.sub(2).collapse(); s.mw = np.ravel(s.mw); s.P = P; X = s.X = P.tabulate_dof_coordinates(); s.y = np.arctan2(X[:, 1], X[:, 0]) % (2*np.pi); end = lambda x: np.isclose(x[2], 0) | np.isclose(x[2], L); fac = mesh.locate_entities_boundary(m, 1, end); s.fixed = np.unique(np.concatenate([fem.locate_dofs_topological(W.sub(q), 1, fac) for q in range(3)])); s.free = np.setdiff1d(np.arange(s.n), s.fixed); s.top = np.unique(fem.locate_dofs_topological(W.sub(0), 1, mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[2], L)))); s.isw = np.isin(s.free, s.mw); s.mass = s.mat(fem.form(ufl.inner(U, T)*dx))
        _, s.K0 = s.system(np.zeros(s.n)); one = np.zeros(s.n); one[s.top] = -1e-6; r = s.K0@one; s.push = one.copy(); s.push[s.free] -= factor(s.K0[s.free][:, s.free])(r[s.free])
    def mat(s, f): M = petsc.assemble_matrix(f); M.assemble(); i, j, a = M.getValuesCSR(); M.destroy(); return sp.csr_matrix((a, j, i), shape=(s.n, s.n))
    def system(s, q): s.f.x.array[:] = q; b = petsc.assemble_vector(s.F); r = b.array.copy(); b.destroy(); return r, s.mat(s.J)
    def G(s, q): s.f.x.array[:] = q; return s.mat(s.Gf)
    def core(s, gap, hard): s.gap.value, s.hard.value = gap, hard
    def stress(s, q): return -float(s.system(q)[0][s.top].sum())/(2*np.pi*s.h)
    def dent(s, f): s.w0.x.array[:] = f(s.X[:, 2], s.y)
    def grid(s, q):
        """w on the nodes, ordered: (x, y, w)"""
        o = np.lexsort((s.y.round(9), s.X[:, 2].round(9))); nx = len(np.unique(s.X[:, 2].round(9))); return s.X[o, 2].reshape(nx, -1), s.y[o].reshape(nx, -1), q[s.mw][o].reshape(nx, -1)
    def waves(s, q): return int(np.argmax(np.abs(np.fft.rfft(s.grid(q)[2], axis=1)).sum(0)[1:])+1)
if __name__ == "__main__": n = os.environ.get("FINE", "1.5"); a = int(round(24*float(n))); run(Shell, {200: (a, 4*a), 400: (4*a//3, 16*a//3)}, lambda s, q: s.grid(q))
