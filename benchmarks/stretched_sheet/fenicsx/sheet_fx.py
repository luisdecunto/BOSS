"""FEniCSx: squares of second order for all three directions; the slope of the height may jump between cells, and the jumps are held small (interior penalty). python sheet_fx.py [CELLS ALONG [ACROSS]]"""
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from sheet import *
class Sheet:
    def __init__(s, nx, ny, beta=8.):
        m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, .5]], [nx, ny], mesh.CellType.quadrilateral); el = basix.ufl.element("Lagrange", "quadrilateral", 2); W = fem.functionspace(m, basix.ufl.mixed_element([el]*3)); s.f = q = fem.Function(W); u, v, w = ufl.split(q); g = ufl.grad; I = ufl.Identity(2); F = I+ufl.as_matrix([[g(u)[0], g(u)[1]], [g(v)[0], g(v)[1]]]); C = F.T*F+ufl.outer(g(w), g(w)); J = ufl.det(C); t = ufl.tr(C); dx, dS, ds = (a(metadata=dict(quadrature_degree=6)) for a in (ufl.dx, ufl.dS, ufl.ds)); n = ufl.FacetNormal(m)
        E = T*(C10*(t+1/J-3)+C01*(t/J+J-3))*dx; b = ufl.variable(ufl.sym(g(g(w)))); tb = ufl.tr(b); j = t*tb-ufl.inner(C, b); db = b[0, 0]*b[1, 1]-b[0, 1]*b[1, 0]; r = 2*j**2/J**3-2*db/J**2; B = T**3/6/J*(C10*r+C01*(t*r-2*tb*j/J**2+2*db)); M = ufl.diff(B, b)          # bending: second derivative of the rubber energy in the direction of the curvature b, through the thickness, which shrinks with the stretch
        turn = ufl.dot(g(w), n); Mn = ufl.dot(n, M*n); hx, hy = 1/nx, .5/ny; size = abs(n[0])*hx+abs(n[1])*hy; D = T**3/3; mid = lambda a: ufl.conditional(ufl.lt(ufl.SpatialCoordinate(m)[0], 1e-6), a, 0.)+ufl.conditional(ufl.gt(ufl.SpatialCoordinate(m)[0], 1-1e-6), a, 0.); jump = turn("+")+turn("-")
        E += B*dx+(-ufl.avg(Mn)*jump+beta*D/2/ufl.avg(size)*jump**2)*dS+mid(-Mn*turn+beta*D/size*turn**2)*ds; R = ufl.derivative(E, q); s.R, s.K = fem.form(R), fem.form(ufl.derivative(R, q)); s.n = W.dofmap.index_map.size_global; P, a = W.sub(2).collapse(); s.w = s.heights = np.ravel(a); s.u, s.v = (np.ravel(W.sub(i).collapse()[1]) for i in (0, 1)); X = s.X = P.tabulate_dof_coordinates()[:, :2]; end, mid_, low = np.isclose(X[:, 0], 1), np.isclose(X[:, 0], 0), np.isclose(X[:, 1], 0); s.end = s.u[end]; s.free = np.setdiff1d(np.arange(s.n), np.unique(np.r_[s.u[end], s.v[end], s.w[end], s.u[mid_], s.v[low], s.w[low]])); o = np.where(mid_)[0]; s.o = o[X[o, 1].argsort()]
    def start(s, f): q = np.zeros(s.n); q[s.w] = f(*s.X.T); q[s.u] = .12*s.X[:, 0]; q[s.v] = -.055*s.X[:, 1]*(1-s.X[:, 0]**8); return q
    def pull(s, q, e): q = q.copy(); old = q[s.end].mean(); q[s.u] += (e-old)*s.X[:, 0]; q[s.end] = e; return q
    def system(s, q):
        s.f.x.array[:] = q; b = petsc.assemble_vector(s.R); r = b.array.copy(); b.destroy(); M = petsc.assemble_matrix(s.K); M.assemble(); i, j, a = M.getValuesCSR(); M.destroy(); return r, sp.csr_matrix((a, j, i), shape=(s.n, s.n))
    def line(s, q): return s.X[s.o, 1]+q[s.v][s.o], q[s.w][s.o]
if __name__ == "__main__":
    nx = int(sys.argv[1]) if len(sys.argv) > 1 else 30; ny = int(sys.argv[2]) if len(sys.argv) > 2 else 60; s = Sheet(nx, ny); F = run(s, s.n); np.savez_compressed("fields.npz", x=s.X, strain=list(F), u=np.array([q[s.u] for q in F.values()]).astype("f4"), v=np.array([q[s.v] for q in F.values()]).astype("f4"), w=np.array([q[s.w] for q in F.values()]).astype("f4"))
