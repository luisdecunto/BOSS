"""GetFEM: triangles, movement of degree 2, pressure in the rubber of degree 1; the same steps with given height of the pole, matrices from GetFEM, solved with SciPy. python balloon_gf.py [CELLS]"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from balloon import *
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 60; t0 = time.time(); m = gf.Mesh("regular simplices", *mesh(n, 2)); mu, mp, mi = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshIm(m, 6); mu.set_classical_fem(2); mp.set_classical_fem(1); f = m.outer_faces(); no = np.array([m.normal_of_face(int(c), int(k)) for c, k in f.T]); m.set_region(1, f[:, no[:, 1] < -.9]); runs, keep = {}, {}
F = "(Id(2)+Grad_u)"; C = f"({F}'*{F})"; th = "(1+u(1)/X(1))"; mid = f"((Norm_sqr(Id(2)+Grad_u))/2)"; c11, c22, c12 = "(sqr(1+Grad_u(1,1))+sqr(Grad_u(2,1)))", "(sqr(1+Grad_u(2,2))+sqr(Grad_u(1,2)))", "((1+Grad_u(1,1))*Grad_u(1,2)+Grad_u(2,1)*(1+Grad_u(2,2)))"; q = f"sqrt((sqr(({c11}-{c22})/2)+sqr({c12}))/sqr({mid})+1e-9)"; J = f"(Det({F})*{th})"
both = lambda k: f"(pow({mid},{k/2})*(pow(1+{q},{k/2})+pow(1-{q},{k/2})))"          # a**k+b**k of the stretches in the plane
for law, terms in LAWS.items():
    en = lambda T: "("+"+".join(f"{a}*(pow({J},{-b/3:.15g})*({both(b)}+pow({th},{b}))-3)".replace("+-", "-") for a, b in ((x/y, y) for x, y in T))+")"
    md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_initialized_data("air", 0.); md.add_nonlinear_term(mi, f"(({en(terms)}-p*({J}-1))*X(1))"); push = f"-X(1)*{th}*Det({F})*((Inv({F})'*[0;-1]).Test_u)"; md.add_nonlinear_term(mi, f"-air*{push}", 1)
    iu, ip = md.interval_of_variable("u"), md.interval_of_variable("p"); N = iu[1]+ip[1]; y = mu.basic_dof_nodes()[:, 0::2]; U = lambda x: x[iu[0]:iu[0]+iu[1]].reshape(-1, 2); dof = iu[0]+np.arange(iu[1]).reshape(-1, 2); hold = np.r_[dof[(y[0] > RAD-1e-9) & (np.abs(y[1]-THICK/2) < 1e-9)].ravel(), dof[y[0] < 1e-9, 0]]; free = np.setdiff1d(np.arange(N), hold); top = np.where(y[1] > THICK-1e-9)[0]; pole = dof[np.argmin(np.hypot(y[0], y[1]-THICK)), 1]; i = int(np.searchsorted(free, pole)); o, shots = dict(height=[0.], pressure=[0.], stretch=[1.], radius=[1e4]), []
    def solve(x, h):
        for _ in range(25):
            md.set_variable("u", x[iu[0]:iu[0]+iu[1]]); md.set_variable("p", x[ip[0]:ip[0]+ip[1]]); md.set_variable("air", x[-1])
            try: md.assembly("build_all"); g = -np.ravel(gf.asm("generic", mi, 1, push, 1, md))[:N][free]
            except RuntimeError: return None
            T = md.tangent_matrix(); jc, ir = T.csc_ind(); K = sp.csc_matrix((np.ravel(T.csc_val()), ir, jc), shape=(N, N))[free][:, free]
            if not np.isfinite(K.data).all(): return None
            lu = splu(K.tocsc()); a, z = lu.solve(np.ravel(md.rhs())[free]), lu.solve(-g); dP = (h-x[pole]-a[i])/z[i]; s = a+dP*z; size = np.abs(s).max(); k = min(1., .5/size); x[free] += k*s; x[-1] += k*dP
            if not np.isfinite(size): return None
            if size < 1e-7: return x
        return None
    def record(x, h): V = U(x); lam, rad = read(y[0, top], V[top, 0], V[top, 1]); o["height"].append(h); o["pressure"].append(x[-1]); o["stretch"].append(lam); o["radius"].append(rad); print(law, h, round(MMHG*x[-1], 1), round(lam, 3), round(rad/10, 3), round(time.time()-t0), "s", flush=True); return lam
    path(np.zeros(N+1), solve, record); runs[law] = o
judge(runs, time.time()-t0, int(N))
