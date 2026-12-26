"""FEniCSx: squares of second order; the slope of the height may jump between cells, and the jumps are held small (interior penalty). python tall_fx.py [CELLS PER RADIUS ALONG, AROUND]"""
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from tall import *
FAST = dict(cffi_extra_compile_args=["-O3", "-march=native", "-ffast-math"])
class Shell:
    def __init__(s, nx, ny, beta=8.):
        m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [LONG, np.pi]], [nx, ny], mesh.CellType.quadrilateral); el = basix.ufl.element("Lagrange", "quadrilateral", 2); W = fem.functionspace(m, basix.ufl.mixed_element([el]*3)); s.f = q = fem.Function(W); u, v, w = ufl.split(q); g = ufl.grad; P, a = W.sub(2).collapse(); s.w = np.ravel(a); iu, iv = (np.ravel(W.sub(i).collapse()[1]) for i in (0, 1)); X = s.X = P.tabulate_dof_coordinates()[:, :2]; w0 = fem.Function(P); w0.x.array[:] = dents(*X.T); deg = dict(quadrature_degree=4); dx, dS, ds = (a(metadata=deg) for a in (ufl.dx, ufl.dS, ufl.ds)); n = ufl.FacetNormal(m); hx, hy = LONG/nx, np.pi/ny
        A, D = H/(1-NU**2), H**3/12/(1-NU**2); t, z = g(w)+g(w0), g(w0); ex, ey, gm = g(u)[0]+t[0]**2/2-z[0]**2/2, g(v)[1]+w+t[1]**2/2-z[1]**2/2, g(u)[1]+g(v)[0]+t[0]*t[1]-z[0]*z[1]; k = g(g(w)); low = -DEEP-w0-w; E = (A/2*(ex**2+ey**2+2*NU*ex*ey+(1-NU)/2*gm**2)+D/2*(k[0, 0]**2+k[1, 1]**2+2*NU*k[0, 0]*k[1, 1]+2*(1-NU)*k[0, 1]**2)+50*H/2*ufl.conditional(ufl.gt(low, 0), low, 0.)**2)*dx
        def M(f): h = g(g(f)); return D*((h[0, 0]+NU*h[1, 1])*n[0]**2+(h[1, 1]+NU*h[0, 0])*n[1]**2+2*(1-NU)*h[0, 1]*n[0]*n[1])
        turn = ufl.dot(g(w), n); size = abs(n[0])*hx+abs(n[1])*hy; J = turn("+")+turn("-"); E += (-ufl.avg(M(w))*J+beta*D/2/ufl.avg(size)*J**2)*dS+(-M(w)*turn+beta*D/size*turn**2)*ds; F = ufl.derivative(E, q); s.F, s.J = (fem.form(a, jit_options=FAST) for a in (F, ufl.derivative(F, q))); s.n = W.dofmap.index_map.size_global; ends, side = np.isclose(X[:, 0]*(X[:, 0]-LONG), 0), np.isclose(X[:, 1]*(X[:, 1]-np.pi), 0); s.top = iu[np.isclose(X[:, 0], LONG)]; s.fixed = np.unique(np.r_[iu[ends], iv[ends], s.w[ends], iv[side]]); s.free = np.setdiff1d(np.arange(s.n), s.fixed); s.isw = np.isin(s.free, s.w); a, b = ufl.TrialFunction(W), ufl.TestFunction(W); s.A = petsc.create_matrix(s.J); s.mass = s.csr(petsc.assemble_matrix(fem.form(ufl.inner(a, b)*dx))); s.o = np.lexsort((np.rint(2*X[:, 1]/hy), np.rint(2*X[:, 0]/hx))); s.shape = 2*nx+1, 2*ny+1
    def csr(s, M): M.assemble(); i, j, a = M.getValuesCSR(); return sp.csr_matrix((a, j, i), shape=(s.n, s.n))
    def system(s, q): s.f.x.array[:] = q; b = petsc.assemble_vector(s.F); r = b.array.copy(); b.destroy(); s.A.zeroEntries(); petsc.assemble_matrix(s.A, s.J); return r, s.csr(s.A)
    def factor(s, K):
        A = sp.triu(K, format="csr"); A.sort_indices(); C = PETSc.COMM_SELF; P = PETSc.Mat().createSBAIJ(A.shape, 1, csr=(A.indptr, A.indices, A.data), comm=C); k = PETSc.KSP().create(C); k.setOperators(P); k.setType("preonly"); c = k.getPC(); c.setType("cholesky"); c.setFactorSolverType("mumps"); k.setUp()
        def solve(b): B, x = PETSc.Vec().createWithArray(b.copy(), comm=C), P.createVecRight(); k.solve(B, x); y = x.array.copy(); [o.destroy() for o in (B, x, k, P)]; return y
        return solve
    def stress(s, q): return -float(s.system(q)[0][s.top].sum())/(np.pi*H)
    def grid(s, q): return q[s.w][s.o].reshape(s.shape)
if __name__ == "__main__":
    a, b = (float(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (20, 14); s = Shell(int(round(a*LONG)), int(round(b*np.pi))); print("unknowns", s.n, flush=True); push(s)
