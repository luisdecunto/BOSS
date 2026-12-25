"""GetFEM. python shell_gf.py"""
import getfem as gf
from shell import *
gf.util("trace level", 0); gf.util("warning level", 0)
class Shell:
    """Cylinder, unrolled. w: cubic pieces with continuous slopes; u, v: quadratic."""
    def __init__(s, h, L, nx, ny):
        s.h, s.L = h, L; C = 2*np.pi; s.m = m = gf.Mesh("cartesian", np.linspace(0, L, nx+1), np.linspace(0, C, ny+1)); s.mi = gf.MeshIm(m, gf.Integ("IM_QUADC1_COMPOSITE(IM_TRIANGLE(6))")); s.mu, s.mw = gf.MeshFem(m, 1), gf.MeshFem(m, 1); s.mu.set_classical_fem(2); s.mw.set_fem(gf.Fem("FEM_QUADC1_COMPOSITE")); s.md = md = gf.Model("real"); [md.add_fem_variable(k, f) for k, f in (("u", s.mu), ("v", s.mu), ("w", s.mw))]; md.add_fem_data("w0", s.mw); [md.add_initialized_data(k, x) for k, x in (("h", h), ("gap", 1e3), ("hard", 0.))]
        I = {k: int(md.interval_of_variable(k)[0]) for k in "uvw"}; xu, xw = s.mu.basic_dof_nodes().T, s.mw.basic_dof_nodes().T; s.I, s.xu, s.xw, nu, nw = I, xu, xw, len(xu), len(xw); N = 2*nu+nw; s.all = N; key = lambda x: np.round(np.c_[x[:, 0]*1e6, np.where(np.isclose(x[:, 1], C), 0, x[:, 1])*1e6]).astype(int); kind = np.zeros(nw, int); seen = {}
        for i, p in enumerate(map(tuple, np.round(xw*1e6).astype(int))): kind[i] = seen.get(p, 0); seen[p] = kind[i]+1
        T, col = {}, np.zeros(N, int)
        for name, x, kd in (("u", xu, np.zeros(nu, int)), ("v", xu, np.zeros(nu, int)), ("w", xw, kind)):
            for i, (p, c) in enumerate(zip(map(tuple, key(x)), kd)): col[I[name]+i] = T.setdefault((name, p, c), len(T))
        s.n = len(T); s.P = sp.csr_matrix((np.ones(N), (np.arange(N), col)), shape=(N, s.n)); s.col = col; s.kind = kind
        A = f"{h/(1-NU**2)}"; s.mem = f"({A}*(ex*(tx)+ey*(ty)+{NU}*(ex*(ty)+ey*(tx))+{(1-NU)/2}*g*(tg)))"; W, U = "(Grad_w+Grad_w0)", "Grad_w0"; ex, ey, g = f"(Grad_u(1)+sqr({W}(1))/2-sqr({U}(1))/2)", f"(Grad_v(2)+w+sqr({W}(2))/2-sqr({U}(2))/2)", f"(Grad_u(2)+Grad_v(1)+{W}(1)*{W}(2)-{U}(1)*{U}(2))"; D = h**3/12/(1-NU**2)
        s.energy = f"{A}/2*(sqr({ex})+sqr({ey})+{2*NU}*{ex}*{ey}+{(1-NU)/2}*sqr({g}))+{D/2}*(sqr(Hess_w(1,1))+sqr(Hess_w(2,2))+{2*NU}*Hess_w(1,1)*Hess_w(2,2)+{2*(1-NU)}*sqr(Hess_w(1,2)))"; s.touch = "-hard*neg_part(w+w0+gap)*Test_w"; s.hard = 0.; s.stiff = f"{A}*((Grad_u(1)+{NU}*(Grad_v(2)+w))*Grad_Test_w(1)*Grad_Test2_w(1)+((Grad_v(2)+w)+{NU}*Grad_u(1))*Grad_Test_w(2)*Grad_Test2_w(2)+{(1-NU)/2}*(Grad_u(2)+Grad_v(1))*(Grad_Test_w(1)*Grad_Test2_w(2)+Grad_Test_w(2)*Grad_Test2_w(1)))"
        end = lambda x: np.isclose(x[:, 0], 0) | np.isclose(x[:, 0], L); eu, ew = end(xu), end(xw); fix = np.r_[I["u"]+np.where(eu)[0], I["v"]+np.where(eu)[0], I["w"]+np.where(ew)[0]]; s.fixed = np.unique(col[fix]); s.free = np.setdiff1d(np.arange(s.n), s.fixed); s.top = np.unique(col[I["u"]+np.where(np.isclose(xu[:, 0], L))[0]])          # at the ends all four values of w are zero: height, both slopes, twist
        _, s.K0 = s.system(np.zeros(s.n)); one = np.zeros(s.n); one[s.top] = -1e-6; r = s.K0@one; s.push = one.copy(); s.push[s.free] -= factor(s.K0[s.free][:, s.free])(r[s.free])
        s.mass = s.csr(gf.asm("generic", s.mi, 2, "u*Test_u+v*Test_v+w*Test_w", -1, md)); s.isw = np.isin(s.free, col[I["w"]+np.where(kind == 0)[0]])
    def dent(s, f): s.md.set_variable("w0", s.fit(f))
    def fit(s, f):
        x = np.asarray(s.md.interpolation("X", D := gf.MeshImData(s.mi, -1, 2))).reshape(-1, 2); M = gf.asm("generic", s.mi, 2, "w*Test_w", -1, s.md); s.md.add_im_data("aim", gf.MeshImData(s.mi, -1, 1)); s.md.set_variable("aim", f(x[:, 0], x[:, 1])); r = np.asarray(gf.asm("generic", s.mi, 1, "aim*Test_w", -1, s.md)).ravel(); K = s.csr(M); k = np.unique(s.col[s.I["w"]:s.I["w"]+len(s.xw)]); z = np.zeros(s.n); z[k] = sl.spsolve(K[k][:, k].tocsc(), (s.P.T@r)[k]); return (s.P@z)[s.I["w"]:s.I["w"]+len(s.xw)]
    def csr(s, M): M.to_csc(); a, i = M.csc_ind(); return (s.P.T@sp.csc_matrix((M.csc_val(), i, a), shape=(s.all, s.all))@s.P).tocsr()
    def system(s, q):
        s.md.to_variables(s.P@q); f, K = np.asarray(gf.asm("generic", s.mi, 1, s.energy, -1, s.md)).ravel(), s.csr(gf.asm("generic", s.mi, 2, s.energy, -1, s.md))
        if s.hard: f = f+np.asarray(gf.asm("generic", s.mi, 1, s.touch, -1, s.md)).ravel(); K = K+s.csr(gf.asm("generic", s.mi, 2, s.touch, -1, s.md))
        return s.P.T@f, K
    def core(s, gap, hard): s.hard = hard; s.md.set_variable("gap", gap); s.md.set_variable("hard", hard)
    def G(s, q): s.md.to_variables(s.P@q); return s.csr(gf.asm("generic", s.mi, 2, s.stiff, -1, s.md))
    def stress(s, q): return -float((s.system(q)[0])[s.top].sum())/(2*np.pi*s.h)
    def field(s, q, x, y): return np.asarray(gf.compute_interpolate_on(s.mw, (s.P@q)[s.I["w"]:s.I["w"]+len(s.xw)], np.array([x, y]))).ravel()
    def waves(s, q): y = np.linspace(0, 2*np.pi, 256, endpoint=False); return int(np.argmax(sum(np.abs(np.fft.rfft(s.field(q, np.full(256, a*s.L), y))) for a in (.31, .5, .77))[1:])+1)
def grid(s, q): X, Y = np.meshgrid(np.linspace(0, s.L, 49), np.linspace(0, 2*np.pi, 193), indexing="ij"); return X, Y, s.field(q, X.ravel(), Y.ravel()).reshape(X.shape)
if __name__ == "__main__": n = float(os.environ.get("FINE", "1.25")); a = int(round(16*n)); run(Shell, {200: (a, 4*a), 400: (4*a//3+1, 16*a//3+3)}, grid)
