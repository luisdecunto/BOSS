"""GetFEM: the same flow with triangles of second order for the speeds and first order for the pressure. python wave_gf.py [CELLS ALONG [ACROSS]]"""
import getfem as gf
from wave import *
nx = int(sys.argv[1]) if len(sys.argv) > 1 else 96; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 16; t0 = time.time(); eq = lambda a, b: np.abs(a-b) < 1e-9
def build(L, c):
    m = gf.Mesh("regular simplices", np.linspace(-.5, .5, nx+1), np.linspace(0, 1, nr+1)); P0 = m.pts().copy(); fu, fp, fs = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshFem(m, 1); fu.set_classical_fem(2); fp.set_classical_fem(1); fs.set_classical_fem(2); ref = [f.basic_dof_nodes().copy() for f in (fu, fp, fs)]          # places before bending
    P = P0.copy(); P[0] = P0[0]*L; P[1] = P0[1]*wall(P0[0]*L, L, c); m.set_pts(P); im = gf.MeshIm(m, gf.Integ("IM_TRIANGLE(7)")); M = gf.Model("real"); M.add_fem_variable("u", fu); M.add_fem_variable("p", fp); M.add_initialized_data("Re", [0.])
    M.add_nonlinear_term(im, "X(2)*(2*Sym(Grad_u):Grad_Test_u+2*u(2)*Test_u(2)/sqr(X(2))+Re*(Grad_u*u).Test_u-p*(Trace(Grad_Test_u)+Test_u(2)/X(2))-Test_p*(Trace(Grad_u)+u(2)/X(2)))"); return m, fu, fp, fs, im, M, ref
def solve(re, L, c):
    m, fu, fp, fs, im, M, (xu, xq, xs) = build(L, c); nu, nq = fu.nbdof(), fp.nbdof(); n = nu+nq; iu, ip = M.interval_of_variable("u"), M.interval_of_variable("p"); own = np.arange(n); ends = lambda x: [np.where(eq(x[0], s))[0] for s in (-.5, .5)]
    for x, off, step in ((xu[:, 0::2], iu[0], 2), (xu[:, 1::2], iu[0]+1, 2), (xq, ip[0], 1)): a, b = ends(x); a, b = a[x[1, a].argsort()], b[x[1, b].argsort()]; own[off+step*b] = off+step*a
    ids, col = np.unique(own, return_inverse=True); T = sp.csr_matrix((np.ones(n), (np.arange(n), col)), (n, len(ids))); X = xu[:, 0::2]; lid, axis = eq(X[1], 1), eq(X[1], 0); ur, uz = iu[0]+2*np.arange(nu//2)+1, iu[0]+2*np.arange(nu//2); fixed = np.r_[uz[lid], ur[lid], ur[axis], ip[0]+np.where(eq(xq[0], -.5) & eq(xq[1], 0))[0]]; keep = np.setdiff1d(np.arange(len(ids)), col[fixed])
    def system(U): M.to_variables(U); M.assembly("build_all"); K = M.tangent_matrix(); K = K if isinstance(K, gf.Spmat) else gf.Spmat("copy", K); j, i = K.csc_ind(); return -M.rhs(), sp.csc_matrix((K.csc_val(), i, j), (n, n)).tocsr()
    def step(re, U): U = np.zeros(n) if U is None else U.copy(); U[uz[lid]] = -1; U[ur[lid]] = -slope(X[0, lid]*L, L, c); M.set_variable("Re", [re]); return newton(system, U, keep, T)
    U = climb(step, re); M.to_variables(U); S = gf.Model("real"); S.add_fem_variable("s", fs); S.add_initialized_fem_data("u", fu, M.variable("u")); S.add_linear_term(im, "Grad_s.Grad_Test_s-X(2)*(u(1)*Grad_Test_s(2)-u(2)*Grad_Test_s(1))"); S.set_variable("s", np.zeros(fs.nbdof())); k = np.where(eq(xs[1], 0))[0]; m.set_region(1, m.faces_from_pid(np.where(eq(m.pts()[1], 0))[0])); S.add_Dirichlet_condition_with_simplification("s", 1); S.solve("lsolver", "mumps"); psi = S.variable("s"); vol = gf.asm_generic(im, 1, "X(2)*Test_t", -1, "t", 1, fs, np.zeros(fs.nbdof())); vol = vol[-fs.nbdof():]
    q = 2*np.pi*float(np.median(psi[eq(xs[1], 1)])); return q, psi, vol, xs, float(U[uz[np.where(eq(X[0], 0) & axis)[0][0]]]), len(ids), float(U[uz[eq(X[0], 0)]].max())
R = {}
for re, L, c in CASES: q, psi, vol, xs, mid, size, _ = solve(re, L, c); b = bolus(xs[0], xs[1], psi, vol); R[re, L, c] = dict(flow=q+np.pi*(1+c*c/2), bolus=b, volume=b*np.pi*L*(1+c*c/2), centre=mid); print(re, L, c, R[re, L, c], f"{time.time()-t0:.0f} s", flush=True)
long = {str(c): dict(flow=solve(0, LONG, c)[0]+np.pi*(1+c*c/2), exact=long_wave(c)[0]) for c in (.2, .4, .6)}
from scipy.optimize import brentq
trap = {str(L): brentq(lambda c: solve(0, L, c)[6], .2, .4, xtol=1e-4) for L in (1, 2, 4, 6, LONG)}; judge(R, size, time.time()-t0, long=long, trap=trap, trap_exact=trap_long())
