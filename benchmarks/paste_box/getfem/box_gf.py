"""GetFEM: triangles, quadratic velocity with linear continuous pressure (Taylor-Hood). python box_gf.py"""
import getfem as gf, scipy.sparse as sp, scipy.sparse.linalg as sl
from box import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); m = gf.Mesh("regular simplices", LINE, LINE); mu, mp, ms = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); ms.set_classical_fem(2); mi = gf.MeshIm(m, 6); X = mu.basic_dof_nodes().T; P = ms.basic_dof_nodes().T; n, nn = len(X), len(X)+mp.nbdof()
wall = np.minimum(X, 1-X).min(1) < 1e-9; free = np.setdiff1d(np.arange(nn), np.where(wall)[0]); z = np.zeros(nn); lid = (X[:, 1] > 1-1e-9) & (X[:, 0] > 1e-9) & (X[:, 0] < 1-1e-9) & (np.arange(n) % 2 == 0); z[:n][lid] = 1.; G = "sqrt(Norm_sqr(Grad_u+Grad_u')/2+1e-14)"; POWER = f"(sqr({G})/2+bn*({G}+exp(-{M}*{G})/{M}))"
md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_initialized_data("bn", 0.); md.add_nonlinear_term(mi, POWER+"-p*Trace(Grad_u)-1e-10*sqr(p)"); iu, ip = (md.interval_of_variable(v) for v in "up"); order = np.r_[np.arange(iu[0], iu[0]+iu[1]), np.arange(ip[0], ip[0]+ip[1])]
def power(v): return float(gf.asm_generic(mi, 0, POWER, -1, "u", 1, mu, v[:n], "bn", 0, md.variable("bn")))
def system(v):
    md.set_variable("u", v[:n]); md.set_variable("p", v[n:]); md.assembly("build_all"); K = md.tangent_matrix(); K.to_csc(); a, i = K.csc_ind(); K = sp.csc_matrix((K.csc_val(), i, a), shape=(nn, nn))[order][:, order][free][:, free]; return -np.array(md.rhs())[order], lambda f: sl.spsolve(K, f)
L = gf.asm_generic(mi, 2, "Grad_s.Grad_Test_s", -1, "s", 1, ms, np.zeros(len(P))); L.to_csc(); a, i = L.csc_ind(); L = sp.csc_matrix((L.csc_val(), i, a), shape=(len(P),)*2); inner = np.where(np.minimum(P, 1-P).min(1) > 1e-9)[0]; LU = sl.splu(L[inner][:, inner]); at = lambda f, x, y: gf.compute_interpolate_on(f[0], f[1], np.array([x, y])); runs = {}
for q in BN:
    md.set_variable("bn", q); z, k = newton(system, power, z, free); U = z[:n].copy(); w = gf.asm_generic(mi, 1, "(Grad_u(2,1)-Grad_u(1,2))*Test_s", -1, "u", 0, mu, U, "s", 1, ms, np.zeros(len(P))); psi = np.zeros(len(P)); psi[inner] = LU.solve(np.asarray(w).ravel()[-len(P):][inner]); yy = np.linspace(.5, .999, 4000); a_ = np.abs(at((ms, psi), 0*yy+.5, yy)).ravel(); i = int(a_.argmax()); print("Bn", q, "steps", k, "%.0f s" % (time.time()-t0), flush=True)
    runs[q] = dict(u=lambda y, U=U: np.asarray(at((mu, U), np.full(len(y), .5), y))[0], centre=(yy[i], a_[i]), solid=float(gf.asm_generic(mi, 0, f"1-Heaviside({G}+bn*(1-exp(-{M}*{G}))-bn)", -1, "u", 0, mu, U, "bn", 0, np.array([q]))))
judge("getfem", runs, nn, time.time()-t0)
