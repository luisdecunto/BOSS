"""FEniCSx: round flow in one wave, squares of second order for the speeds and first order for the pressure, Newton; the two ends are joined value by value. python wave_fx.py [CELLS ALONG [ACROSS]]"""
import basix.ufl, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from wave import *
nx = int(sys.argv[1]) if len(sys.argv) > 1 else 96; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 16; t0 = time.time(); C = MPI.COMM_WORLD; EL = basix.ufl.element
m = mesh.create_rectangle(C, [[-.5, 0], [.5, 1]], [nx, nr], mesh.CellType.quadrilateral, ghost_mode=mesh.GhostMode.none); X0 = m.geometry.x.copy(); W = fem.functionspace(m, basix.ufl.mixed_element([EL("Lagrange", "quadrilateral", 2, shape=(2,)), EL("Lagrange", "quadrilateral", 1)])); V, vm = W.sub(0).collapse(); Q, qm = W.sub(1).collapse(); w = fem.Function(W); u, p = ufl.split(w); v, q = ufl.TestFunctions(W); Re = fem.Constant(m, 0.); r = ufl.SpatialCoordinate(m)[1]; dx = ufl.dx(metadata=dict(quadrature_degree=6)); G = ufl.grad
F = ((ufl.inner(2*ufl.sym(G(u)), G(v))+2*u[1]*v[1]/r**2+Re*ufl.dot(ufl.dot(G(u), u), v))-p*(ufl.div(v)+v[1]/r)-q*(ufl.div(u)+u[1]/r))*r*dx; FR, FK = fem.form(F), fem.form(ufl.derivative(F, w)); S = fem.functionspace(m, ("Lagrange", 2)); s, t = ufl.TrialFunction(S), ufl.TestFunction(S); PK, PF = fem.form(ufl.inner(G(s), G(t))*dx), fem.form(r*(u[0]*t.dx(1)-u[1]*t.dx(0))*dx); VOL = fem.form(t*r*dx)          # stream function: d psi/dr = r u_x
xv = V.tabulate_dof_coordinates()[:, :2]; xq = Q.tabulate_dof_coordinates()[:, :2]; xs = S.tabulate_dof_coordinates()[:, :2]; vm, qm = np.array(vm).ravel(), np.array(qm).ravel(); n = len(w.x.array); eq = lambda a, b: np.abs(a-b) < 1e-9
own = np.arange(n)          # joined ends: value at x = 1/2 is that at x = -1/2
for P, M in ((xv, [vm[0::2], vm[1::2]]), (xq, [qm])):
    a, b = np.where(eq(P[:, 0], -.5))[0], np.where(eq(P[:, 0], .5))[0]; a, b = a[P[a, 1].argsort()], b[P[b, 1].argsort()]
    for k in M: own[k[b]] = k[a]
ids, col = np.unique(own, return_inverse=True); T = sp.csr_matrix((np.ones(n), (np.arange(n), col)), (n, len(ids))); lid = eq(xv[:, 1], 1); axis = eq(xv[:, 1], 0); fixed = np.r_[vm[0::2][lid], vm[1::2][lid], vm[1::2][axis], qm[eq(xq[:, 0], -.5) & eq(xq[:, 1], 0)]]; keep = np.setdiff1d(np.arange(len(ids)), col[fixed])
def shape(L, c): m.geometry.x[:, 0] = X0[:, 0]*L; m.geometry.x[:, 1] = X0[:, 1]*wall(X0[:, 0]*L, L, c)
def system(U): w.x.array[:] = U; return fem.assemble_vector(FR).array.copy(), fem.assemble_matrix(FK).to_scipy()
def solve(re, L, c):
    shape(L, c)
    def step(re, U): U = np.zeros(n) if U is None else U.copy(); U[vm[0::2][lid]] = -1; U[vm[1::2][lid]] = -slope(xv[lid, 0]*L, L, c); Re.value = re; return newton(system, U, keep, T)
    U = climb(step, re); w.x.array[:] = U
    A = fem.assemble_matrix(PK).to_scipy().tocsr(); b = fem.assemble_vector(PF).array; k = np.where(~eq(xs[:, 1], 0))[0]; psi = np.zeros(len(xs)); psi[k] = sl.spsolve(A[k][:, k].tocsc(), b[k]); vol = fem.assemble_vector(VOL).array; return U, psi, vol, 2*np.pi*float(np.median(psi[eq(xs[:, 1], 1)]))
R, keepers = {}, {}
for re, L, c in CASES:
    U, psi, vol, q = solve(re, L, c); i = np.where(eq(xv[:, 0], 0) & axis)[0][0]; R[re, L, c] = dict(flow=q+np.pi*(1+c*c/2), bolus=bolus(xs[:, 0], xs[:, 1], psi, vol), volume=bolus(xs[:, 0], xs[:, 1], psi, vol)*np.pi*L*(1+c*c/2), centre=float(U[vm[0::2][i]])); keepers[f"{re}_{L}_{c}"] = psi.astype("f4"); keepers[f"u{re}_{L}_{c}"] = U[vm].reshape(-1, 2).astype("f4"); print(re, L, c, R[re, L, c], "long waves", long_wave(c), f"{time.time()-t0:.0f} s", flush=True)
long = {str(c): dict(flow=solve(0, LONG, c)[3]+np.pi*(1+c*c/2), exact=long_wave(c)[0]) for c in (.2, .4, .6)}
from scipy.optimize import brentq
crest = eq(xv[:, 0], 0); trap = {str(L): brentq(lambda c: solve(0, L, c)[0][vm[0::2][crest]].max(), .2, .4, xtol=1e-4) for L in (1, 2, 4, 6, LONG)}
judge(R, len(ids), time.time()-t0, long=long, trap=trap, trap_exact=trap_long()); np.savez_compressed("fields.npz", xs=xs, xv=xv, **keepers)
