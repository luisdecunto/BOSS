"""GetFEM: heights in cubic pieces with continuous slopes, u and v of second order. python tall_gf.py [CELLS PER RADIUS ALONG, AROUND]"""
import getfem as gf, mumps
from tall import *
gf.util("trace level", 0); gf.util("warning level", 0)
class Shell:
    def __init__(s, nx, ny):
        m = s.m = gf.Mesh("cartesian", np.linspace(0, LONG, nx+1), np.linspace(0, np.pi, ny+1)); s.mi = gf.MeshIm(m, gf.Integ("IM_QUADC1_COMPOSITE(IM_TRIANGLE(5))")); s.mu, s.mw = gf.MeshFem(m, 1), gf.MeshFem(m, 1); s.mu.set_classical_fem(2); s.mw.set_fem(gf.Fem("FEM_QUADC1_COMPOSITE")); s.md = md = gf.Model("real"); [md.add_fem_variable(k, f) for k, f in (("u", s.mu), ("v", s.mu), ("w", s.mw))]; md.add_fem_data("w0", s.mw); I = {k: int(md.interval_of_variable(k)[0]) for k in "uvw"}; xu, xw = s.mu.basic_dof_nodes().T, s.mw.basic_dof_nodes().T; s.n = md.nbdof(); s.iw = I["w"]; seen = {}
        for i, p in enumerate(map(tuple, np.round(xw*1e7).astype(int))): seen.setdefault(p, []).append(i)
        end = lambda x: np.isclose(x[0]*(x[0]-LONG), 0, atol=1e-6); side = lambda x: np.isclose(x[1]*(x[1]-np.pi), 0, atol=1e-6); fix, height, w0 = [], [], np.zeros(len(xw)); P = np.array([xw[D[0]] for D in seen.values() if len(D) == 3]); e = 1e-5; val = dents(*P.T), (dents(P[:, 0]+e, P[:, 1])-dents(P[:, 0]-e, P[:, 1]))/2/e, (dents(P[:, 0], P[:, 1]+e)-dents(P[:, 0], P[:, 1]-e))/2/e; j = 0
        for D in seen.values():          # at a corner: height, slope along x, slope along y; in the middle of a side: slope across it
            x = xw[D[0]]; fix += D if end(x) else ([D[2]] if len(D) == 3 else D) if side(x) else []
            if len(D) == 3: height.append(D[0]); w0[D] = val[0][j], val[1][j], val[2][j]; j += 1
            else: nx_ = np.isclose((x[0]*nx/LONG) % 1, .5); q = np.array([[0, e], [0, -e]] if nx_ else [[e, 0], [-e, 0]])+x; a = dents(*q.T); w0[D[0]] = (a[0]-a[1])/2/e
        md.set_variable("w0", w0); s.fixed = np.unique(np.r_[[I[k]+i for k in "uv" for i in np.where([end(x) for x in xu])[0]], I["v"]+np.where([side(x) for x in xu])[0], s.iw+np.array(fix)]).astype(int); s.free = np.setdiff1d(np.arange(s.n), s.fixed); s.top = I["u"]+np.where(np.isclose(xu[:, 0], LONG))[0]; s.isw = np.isin(s.free, s.iw+np.array(height)); A, D = H/(1-NU**2), H**3/12/(1-NU**2); W, U = "(Grad_w+Grad_w0)", "Grad_w0"; ex, ey, g = f"(Grad_u(1)+sqr({W}(1))/2-sqr({U}(1))/2)", f"(Grad_v(2)+w+sqr({W}(2))/2-sqr({U}(2))/2)", f"(Grad_u(2)+Grad_v(1)+{W}(1)*{W}(2)-{U}(1)*{U}(2))"
        md.add_nonlinear_term(s.mi, f"{A/2}*(sqr({ex})+sqr({ey})+{2*NU}*{ex}*{ey}+{(1-NU)/2}*sqr({g}))+{D/2}*(sqr(Hess_w(1,1))+sqr(Hess_w(2,2))+{2*NU}*Hess_w(1,1)*Hess_w(2,2)+{2*(1-NU)}*sqr(Hess_w(1,2)))"); md.add_nonlinear_term(s.mi, f"-{50*H}*neg_part(w+w0+{DEEP})*Test_w"); s.mass = s.csr(gf.asm("generic", s.mi, 2, "u*Test_u+v*Test_v+w*Test_w", -1, md)); gx, gy = np.linspace(0, LONG, 4*nx//2+1), np.linspace(0, np.pi, 4*ny//2+1); X, Y = np.meshgrid(gx, gy, indexing="ij"); s.shape = X.shape; t = 1e-9; s.see = s.table(np.array([X.ravel(), Y.ravel()]).clip([[t], [t]], [[LONG-t], [np.pi-t]]))
    def table(s, P): return P
    def csr(s, M): M.to_csc(); a, i = M.csc_ind(); return sp.csc_matrix((M.csc_val(), i, a), shape=(s.n, s.n)).tocsr()
    def system(s, q): s.md.to_variables(q); s.md.assembly("build_all"); return -s.md.rhs(), s.csr(s.md.tangent_matrix())
    def factor(s, K):
        c = mumps.Context(); c.set_matrix(sp.tril(K).tocoo() if 0 else K.tocoo(), symmetric=True); c.factor(); return lambda b: c.solve(b)
    def stress(s, q): return -float(s.system(q)[0][s.top].sum())/(np.pi*H)
    def grid(s, q): return np.asarray(gf.compute_interpolate_on(s.mw, q[s.iw:], s.see)).reshape(s.shape)
if __name__ == "__main__":
    a, b = (float(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (15, 11); s = Shell(int(round(a*LONG)), int(round(b*np.pi))); print("unknowns", s.n, flush=True); push(s)
