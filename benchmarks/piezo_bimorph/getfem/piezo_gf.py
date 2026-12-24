"""GetFEM: the same coupled problem as text, quadratic quadrilaterals. python piezo_gf.py CELLS_THROUGH_HALF"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from piezo import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); m_ = int(sys.argv[1]) if len(sys.argv) > 1 else 2; nx, ny = 100*m_, 2*m_; m = gf.Mesh("cartesian", np.linspace(0, L, nx+1), np.linspace(0, H, ny+1))
mu_ = gf.MeshFem(m, 2); mu_.set_fem(gf.Fem("FEM_QK(2,2)")); mp = gf.MeshFem(m, 1); mp.set_fem(gf.Fem("FEM_QK(2,2)")); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(2,4)")); S0 = 1e5; md = gf.Model("real"); md.add_fem_variable("u", mu_); md.add_fem_variable("f", mp)
for a, b in dict(c=EY/(1-NU**2), nu=NU, e31=E31, eps=EPS, S0=S0, Hh=H/2).items(): md.add_initialized_data(a, b)
P = "(1-2*Heaviside(X(2)-Hh))"; ex, dx = "Grad_u(1,1)", "Grad_Test_u(1,1)"
md.add_linear_term(mi, f"c*((1-nu)*Sym(Grad_u):Grad_Test_u+nu*Trace(Grad_u)*Trace(Grad_Test_u))+S0*{P}*e31*Grad_f(2)*{dx}+S0*{P}*e31*{ex}*Grad_Test_f(2)-S0*S0*eps*Grad_f.Grad_Test_f"); md.assembly("build_matrix"); T = md.tangent_matrix(); T.to_csc(); q, r = T.csc_ind(); K = sp.csc_matrix((T.csc_val(), r, q), shape=(md.nbdof(),)*2)
Iu, If = md.interval_of_variable("u"), md.interval_of_variable("f"); Xu, Xf = mu_.basic_dof_nodes(), mp.basic_dof_nodes(); near = lambda a, b: np.abs(a-b) < 1e-7; odd = np.arange(Iu[1])%2
clamp = Iu[0]+np.flatnonzero(near(Xu[0], 0)&((odd == 0)|near(Xu[1], H/2))); tip = Iu[0]+np.flatnonzero(near(Xu[0], L)&near(Xu[1], H/2)&(odd == 1)); ground = If[0]+np.flatnonzero(near(Xf[1], 0))
def electrodes(n): return [If[0]+np.flatnonzero(near(Xf[1], H)&(Xf[0] > a-1e-7)&(Xf[0] < b+1e-7)) for a, b in spans(n)]
def run(n, load):
    el = electrodes(n); lift = any(l[0] == "lift" for l in load); fixed = np.unique(np.concatenate([clamp, ground, *el]+([tip] if lift else []))); free = np.setdiff1d(np.arange(K.shape[0]), fixed); lu = sl.splu(K[free][:, free]); out = []
    for l in load:
        z = np.zeros(K.shape[0])
        if l[0] == "v": z[el[l[1]]] = 1/S0
        else: z[tip] = LIFT
        z[free] = lu.solve(-(K@z)[free]); r = K@z; out.append((z, -np.array([r[q].sum() for q in el])/S0))
    return out
z, _ = run(1, [("v", 0)])[0]; up = abs(z[tip][0])
def sensor(n): R = run(n, [("lift",)]+[("v", i) for i in range(n)]); return np.abs(floating(R[0][1], np.array([r[1] for r in R[1:]]).T))
store(up, sensor(1)[0], sensor(NE), len(z), time.time()-t0)
