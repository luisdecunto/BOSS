"""GetFEM: half a ring in a cut through the gap, squares with quadratic speeds and linear pressure. python couette_gf.py"""
import getfem as gf, scipy.sparse as sp, scipy.sparse.linalg as sl
from couette import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); N = int(os.environ.get("N", 16)); BASE = f"({A!r}*X(1)+{B!r}/X(1))"
STOKES = "X(1)*Grad_u:Grad_Test_u+u(1)*Test_u(1)/X(1)-p*(X(1)*Div_Test_u+Test_u(1))-(X(1)*Div_u+u(1))*Test_p"; TURN = "X(1)*Grad_v.Grad_Test_v+v*Test_v/X(1)"
def csr(M): M.to_csc(); a, i = M.csc_ind(); n = M.size()[0]; return sp.csc_matrix((M.csc_val(), i, a), shape=(n, n)).tocsr()
def cell(k):
    H = np.pi/k; m = gf.Mesh("cartesian", np.linspace(R1, R2, N+1), np.linspace(0, H, N+1)); mfu, mfp, mfv = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshFem(m, 1); [q.set_classical_fem(d) for q, d in ((mfu, 2), (mfp, 1), (mfv, 2))]; md = gf.Model("real"); [md.add_fem_variable(n, q) for n, q in (("u", mfu), ("p", mfp), ("v", mfv))]; md.add_initialized_data("Re", FAST); mi = gf.MeshIm(m, 6); I = {n: np.arange(*(lambda a: (a[0], a[0]+a[1]))(md.interval_of_variable(n))) for n in "upv"}; x, xu = mfv.basic_dof_nodes().T, mfu.basic_dof_nodes().T; part = np.arange(len(xu)) % 2; rim = lambda x: np.isclose(x[:, 0], R1) | np.isclose(x[:, 0], R2); fix = np.r_[I["u"][rim(xu) | (part == 1) & (np.isclose(xu[:, 1], 0) | np.isclose(xu[:, 1], H))], I["p"][:1]]; return md, mi, I, x, xu, fix, I["v"][rim(x)], H
def critical_gf(k, keep=False):
    md, mi, I, x, xu, fix, turn, H = cell(k); K = csr(gf.asm("generic", mi, 2, STOKES+"+"+TURN, -1, md)); P = csr(gf.asm("generic", mi, 2, f"-2*{BASE}*v*Test_u(1)+{2*A!r}*X(1)*u(1)*Test_v", -1, md)); n = K.shape[0]; a = np.setdiff1d(np.r_[I["u"], I["p"]], fix); b = np.setdiff1d(I["v"], turn); s1, s2 = sl.splu(K[a][:, a].tocsc()), sl.splu(K[b][:, b].tocsc()); P1, P2 = -P[a][:, b], -P[b][:, a]; s = np.zeros(n); s[I["v"]] = np.sin(np.pi*(x[:, 0]-R1))*np.cos(np.pi*x[:, 1]/H); re, v = onset(lambda v: s2.solve(P2@s1.solve(P1@v)), s[b])
    if not keep: return re
    y = np.zeros(n); y[b] = v; y[a] = re*s1.solve(P1@v); return re, y, (md, mi, I, x, xu, fix, turn, H)
re, k, curve = lowest(critical_gf); _, y, c = critical_gf(exact()[1], True); md, mi, I, x, xu, fix, turn, H = c; free = np.setdiff1d(np.arange(len(y)), np.r_[fix, turn])
def full(w):
    e = STOKES.replace("X(1)*Grad_u:Grad_Test_u+u(1)*Test_u(1)/X(1)", "(X(1)*Grad_u:Grad_Test_u+u(1)*Test_u(1)/X(1))/Re")+"+X(1)*(Grad_u*u).Test_u-v*v*Test_u(1)+("+TURN+")/Re+(X(1)*Grad_v.u+u(1)*v)*Test_v"
    for it in range(30):
        md.to_variables(w); r = np.asarray(gf.asm("generic", mi, 1, e, -1, md)).ravel(); K = csr(gf.asm("generic", mi, 2, e, -1, md)); d = sl.splu(K[free][:, free].tocsc()).solve(r[free]); w[free] -= d; print("step", it, "%.2e" % np.abs(d).max(), flush=True)
        if np.abs(d).max() < 1e-11: break
    md.to_variables(w); r = np.asarray(gf.asm("generic", mi, 1, e, -1, md)).ravel(); return float(r[I["v"][np.isclose(x[:, 0], R1)]].sum()*R1*FAST+R1*H), w
base = np.zeros(len(y)); base[I["v"]] = np.where(np.isclose(x[:, 0], R2), 0, V(x[:, 0])); g0, _ = full(base.copy()); g, w = full(base+.35*y/np.abs(y[I["v"]]).max()); judge(dict(critical=re, wave=k, curve=curve, torque=g/g0, laminar=g0/(2*B*H), radial=float(w[I["u"]][::2].max()), unknowns=len(y)), time.time()-t0)
