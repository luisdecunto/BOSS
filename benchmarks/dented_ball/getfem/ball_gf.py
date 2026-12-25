"""GetFEM: triangles; w from cubic pieces with continuous slopes (Hsieh, Clough and Tocher), u and v quadratic. python ball.py (FEniCSx environment), then python ball_gf.py"""
import getfem as gf
from ball import *
gf.util("trace level", 0); gf.util("warning level", 0)
class Shell:
    def __init__(s):
        d = np.load("mesh.npz"); m = s.m = gf.Mesh("empty", 2); [m.add_convex(gf.GeoTrans("GT_PK(2,1)"), d["x"][c].T) for c in d["t"]]; s.mi = gf.MeshIm(m, gf.Integ("IM_HCT_COMPOSITE(IM_TRIANGLE(6))")); mu, mw = s.mu, s.mw = gf.MeshFem(m, 1), gf.MeshFem(m, 1); mu.set_classical_fem(2); mw.set_fem(gf.Fem("FEM_HCT_TRIANGLE")); md = s.md = gf.Model("real"); [md.add_fem_variable(k, f) for k, f in (("u", mu), ("v", mu), ("w", mw))]; md.add_fem_data("w0", mw); I = s.I = {k: int(md.interval_of_variable(k)[0]) for k in "uvw"}; xu, xw = mu.basic_dof_nodes().T, mw.basic_dof_nodes().T; s.nw = len(xw); s.n = 2*len(xu)+s.nw; rim = m.outer_faces(); m.set_region(1, rim); s.fixed = np.unique(np.concatenate([I["u"]+np.asarray(mu.basic_dof_on_region(1)), I["v"]+np.asarray(mu.basic_dof_on_region(1)), I["w"]+np.asarray(mw.basic_dof_on_region(1))])); s.free = np.setdiff1d(np.arange(s.n), s.fixed); mid = np.where(np.abs(xw).max(1) < 1e-9*HALF)[0]
        W, U = "(Grad_w+Grad_w0)", "Grad_w0"; ex, ey, g = f"(Grad_u(1)+w+sqr({W}(1))/2-sqr({U}(1))/2)", f"(Grad_v(2)+w+sqr({W}(2))/2-sqr({U}(2))/2)", f"(Grad_u(2)+Grad_v(1)+{W}(1)*{W}(2)-{U}(1)*{U}(2))"; A, D = T/(1-NU**2), T**3/K12; s.energy = f"{A/2}*(sqr({ex})+sqr({ey})+{2*NU}*{ex}*{ey}+{(1-NU)/2}*sqr({g}))+{D/2}*(sqr(Hess_w(1,1))+sqr(Hess_w(2,2))+{2*NU}*Hess_w(1,1)*Hess_w(2,2)+{2*(1-NU)}*sqr(Hess_w(1,2)))"; s.mass = s.csr(gf.asm("generic", s.mi, 2, "u*Test_u+v*Test_v+w*Test_w", -1, md)); one = [i for i in mid if abs(s.at(np.eye(1, s.n, I["w"]+i).ravel(), np.zeros(1), np.zeros(1))[0]) > .5]; s.tip = I["w"]+one[0]; assert len(one) == 1
        kind = np.array([abs(v) for v in s.heights()]); s.height = set((I["w"]+np.where(kind)[0]).tolist())
    def heights(s):                                          # which unknowns of w are heights (the others are slopes): on every node the first one
        x = np.round(s.mw.basic_dof_nodes().T*1e7).astype(int); seen, out = set(), []
        for p in map(tuple, x): out.append(p not in seen); seen.add(p)
        return out
    def isw(s, keep): return np.array([k in s.height for k in keep])
    def csr(s, M): M.to_csc(); a, i = M.csc_ind(); return sp.csc_matrix((M.csc_val(), i, a), shape=(s.n, s.n)).tocsr()
    def system(s, q): s.md.to_variables(q); return np.asarray(gf.asm("generic", s.mi, 1, s.energy, -1, s.md)).ravel(), s.csr(gf.asm("generic", s.mi, 2, s.energy, -1, s.md))
    def at(s, q, x, y): return np.asarray(gf.compute_interpolate_on(s.mw, q[s.I["w"]:s.I["w"]+s.nw], np.array([x, y]))).ravel()
    def dent(s, f):
        D2, D1 = gf.MeshImData(s.mi, -1, 2), gf.MeshImData(s.mi, -1, 1); x = np.asarray(s.md.interpolation("X", D2)).reshape(-1, 2); s.md.add_im_data("aim", D1); s.md.set_variable("aim", f(x[:, 0], x[:, 1])); r = np.asarray(gf.asm("generic", s.mi, 1, "aim*Test_w", -1, s.md)).ravel(); k = np.arange(s.I["w"], s.I["w"]+s.nw); s.md.set_variable("w0", sl.spsolve(s.mass[k][:, k].tocsc(), r[k]))
if __name__ == "__main__": run(Shell)
