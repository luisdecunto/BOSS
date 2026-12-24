"""FEniCSx: half a ring in a cut through the gap, squares with quadratic speeds and linear pressure. python couette_fx.py"""
import scipy.sparse as sp, scipy.sparse.linalg as sl, basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from couette import *
t0 = time.time(); N = int(os.environ.get("N", 16)); el = basix.ufl.element; q2, q1 = el("Lagrange", "quadrilateral", 2), el("Lagrange", "quadrilateral", 1)
class Cell:
    def __init__(s, k):
        H = np.pi/k; m = s.m = mesh.create_rectangle(MPI.COMM_WORLD, [[R1, 0], [R2, H]], [N, N], mesh.CellType.quadrilateral); W = s.W = fem.functionspace(m, basix.ufl.mixed_element([el("Lagrange", "quadrilateral", 2, shape=(2,)), q1, q2])); s.w = fem.Function(W); r = s.r = ufl.SpatialCoordinate(m)[0]; s.V = A*r+B/r; F = lambda f: mesh.locate_entities_boundary(m, 1, f); wall, ends = F(lambda x: np.isclose(x[0], R1) | np.isclose(x[0], R2)), F(lambda x: np.isclose(x[1], 0) | np.isclose(x[1], H)); D = lambda S, f: np.asarray(fem.locate_dofs_topological(S, 1, f)); s.meri = np.unique(np.r_[D(W.sub(0), wall), D(W.sub(0).sub(1), ends)]); s.turn = D(W.sub(2), wall); s.pin = D(W.sub(1), F(lambda x: np.isclose(x[0], R1) & (x[1] < H/N*1.01)))[:1]; Q, s.map = W.sub(2).collapse(); s.x = Q.tabulate_dof_coordinates()[:, :2]; s.map = np.ravel(s.map); s.inner = s.map[np.isclose(s.x[:, 0], R1)]; s.mid = np.unique(np.r_[np.ravel(W.sub(0).collapse()[1]), np.ravel(W.sub(1).collapse()[1])]); s.H = H
    def lap(s, a, b): return ufl.inner(ufl.grad(a), ufl.grad(b))*s.r+a*b/s.r
    def stokes(s, u, p, w, q): d = lambda a: ufl.div(a)+a[0]/s.r; return s.lap(u[0], w[0])+ufl.inner(ufl.grad(u[1]), ufl.grad(w[1]))*s.r-p*d(w)*s.r-q*d(u)*s.r
def mat(f): M = petsc.assemble_matrix(fem.form(f*ufl.dx)); M.assemble(); return sp.csr_matrix(M.getValuesCSR()[::-1], shape=M.getSize())
def critical_fx(k, keep=False):
    c = Cell(k); (u, p, v), (w, q, z) = ufl.TrialFunctions(c.W), ufl.TestFunctions(c.W); S, K, P, R = (mat(f) for f in (c.stokes(u, p, w, q), c.lap(v, z), 2*c.V*v*w[0], -2*A*u[0]*z*c.r)); a = np.setdiff1d(c.mid, np.r_[c.meri, c.pin]); b = np.setdiff1d(c.map, c.turn); s1, s2 = sl.splu(S[a][:, a].tocsc()), sl.splu(K[b][:, b].tocsc()); P, R = P[a][:, b], R[b][:, a]; x = np.zeros(c.W.dofmap.index_map.size_global); x[c.map] = np.sin(np.pi*(c.x[:, 0]-R1))*np.cos(np.pi*c.x[:, 1]/c.H); re, v = onset(lambda v: s2.solve(R@s1.solve(P@v)), x[b])
    if not keep: return re
    y = np.zeros(len(x)); y[b] = v; y[a] = re*s1.solve(P@v); return re, y, c
re, k, curve = lowest(critical_fx); _, y, c = critical_fx(exact()[1], True)
def full(c, start):
    """the flow at Re = FAST by Newton's method"""
    w = c.w; w.x.array[:] = start; u, p, v = ufl.split(w); a, q, z = ufl.TestFunctions(c.W); F = (c.stokes(u, p, a, q)/FAST+ufl.dot(ufl.dot(ufl.grad(u), u), a)*c.r-v*v*a[0]+c.lap(v, z)/FAST+(ufl.dot(ufl.grad(v), u)+u[0]*v/c.r)*z*c.r)*ufl.dx; L, J = fem.form(F), fem.form(ufl.derivative(F, w)); fix = np.unique(np.r_[c.meri, c.turn, c.pin]).astype("i4")
    for it in range(30):
        b = petsc.assemble_vector(L); f = b.array.copy(); free = np.setdiff1d(np.arange(len(f)), fix); M = petsc.assemble_matrix(J); M.assemble(); M = sp.csr_matrix(M.getValuesCSR()[::-1], shape=M.getSize()); d = sl.splu(M[free][:, free].tocsc()).solve(f[free]); w.x.array[free] -= d; print("step", it, "%.2e" % np.abs(d).max(), flush=True)
        if np.abs(d).max() < 1e-11: break
    return float(petsc.assemble_vector(L).array[c.inner].sum()*R1*FAST+R1*c.H)          # torque of the inner cylinder on the half ring, per radian. The form holds dv/dr, the stress is dv/dr-v/r
base = np.zeros_like(y); base[c.map] = V(c.x[:, 0]); base[c.map[np.isclose(c.x[:, 0], R2)]] = 0; g0 = full(c, base); assert np.abs(c.w.x.array[c.meri]).max() < 1e-6; g = full(c, base+.35*y/np.abs(y[c.map]).max()); w = c.w.x.array
S0, m0 = c.W.sub(0).collapse(); xy = S0.tabulate_dof_coordinates()[:, :2]; U = w[np.ravel(m0)].reshape(-1, 2); np.savez_compressed("fields.npz", x=c.x, v=w[c.map], xu=xy, u=U, eig=y[c.map], H=c.H)
judge(dict(critical=re, wave=k, curve=curve, torque=g/g0, laminar=g0/(2*B*c.H), radial=float(U[:, 0].max()), unknowns=len(y)), time.time()-t0)
