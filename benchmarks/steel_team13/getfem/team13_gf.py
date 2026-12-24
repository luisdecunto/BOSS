"""GetFEM with a scalar potential: H = T - grad f, where T carries the current of the coil, and f makes the magnetic flux closed. Bricks, second order. f = 0 in the middle plane. python team13_gf.py"""
import getfem as gf
from team13 import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); m = gf.Mesh("cartesian", X, Y, Z); mf = gf.MeshFem(m, 1); mf.set_classical_fem(2); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(3,4)")); n = mf.nbdof(); P = mf.basic_dof_nodes(); free = np.where(P[2] > 1e-9)[0]; part = gf.MeshFem("partial", mf, free); none = np.zeros(len(free)); md = gf.Model("real"); md.add_fem_variable("f", mf); D3, D9, D1 = (gf.MeshImData(mi, -1, k) for k in (3, [3, 3], 1)); Q = np.asarray(md.interpolation("X", D3)).reshape(-1, 3); iron = steel(*Q.T); T = np.zeros_like(Q); T[:, 2] = coil(*Q.T); f = np.zeros(n)
def law(f):
    md.set_variable("f", f); H = T-np.asarray(md.interpolation("Grad_f", D3)).reshape(-1, 3); a = np.linalg.norm(H, axis=1); B = MU0*H; D = np.tile(MU0*np.eye(3), (len(H), 1, 1)); W = MU0*a*a/2; i = np.where(iron)[0]; h = np.maximum(a[i], 1e-3); b = B_of_H(h); u = H[i]/h[:, None]; B[i] = (b/h)[:, None]*H[i]; D[i] = (b/h)[:, None, None]*np.eye(3)+(dB(h)-b/h)[:, None, None]*np.einsum("ni,nj->nij", u, u); W[i] = WH(h); return B, D, W
def energy(W): return float(gf.asm_generic(mi, 0, "w", -1, "w", 0, D1, W))
B, D, W = law(f); E = energy(W)
for it in range(60):
    r = np.asarray(gf.asm_generic(mi, 1, "b.Grad_Test_f", -1, "f", 1, part, none, "b", 0, D3, B.ravel())).ravel(); K = gf.asm_generic(mi, 2, "Grad_Test_f.(d*Grad_Test2_f)", -1, "f", 1, part, none, "d", 0, D9, D.ravel()); s = np.zeros(n); s[free] = np.asarray(gf.linsolve_mumps(K, r)).ravel(); a = 1.
    while a > 1e-4:
        q = law(f+a*s); e = energy(q[2])
        if e <= E+1e-12*abs(E): break
        a /= 2
    f = f+a*s; B, D, W = q; print("step", it, "length", a, "energy %.10g" % e, "%.0f s" % (time.time()-t0), flush=True)
    if abs(e-E) < 1e-9*abs(e) and a == 1: break
    E = e
def field(p):
    H = -np.asarray(gf.compute_interpolate_on(mf0, gf.compute_gradient(mf, f, mf0), p.T)).reshape(3, -1).T; H[:, 2] += coil(*p.T); a = np.maximum(np.linalg.norm(H, axis=1), 1e-3); return np.where(steel(*p.T), B_of_H(a)/a, MU0)[:, None]*H
mf0 = gf.MeshFem(m, 1); mf0.set_classical_discontinuous_fem(2); judge(field, n, time.time()-t0)
