"""GetFEM: the same elements; matrices from GetFEM, time steps with SciPy. python porous_gf.py [CELL_SIZE_FACTOR]"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from porous import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); g = mesh(float(sys.argv[1]) if len(sys.argv) > 1 else 1.); g.finalize(); m = gf.Mesh("import", "gmsh", "porous.msh"); mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); mi = gf.MeshIm(m, 5)
def matrix(expr):
    md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); [md.add_initialized_data(a, b) for a, b in (("la", LA), ("G", G), ("kap", KAP))]; md.add_linear_term(mi, expr); md.assembly("build_matrix"); T = md.tangent_matrix(); jc, ir = T.csc_ind(); n = mu.nbdof()+mp.nbdof(); A = sp.csc_matrix((np.ravel(T.csc_val()), ir, jc), shape=(n, n)); iu, ip = (md.interval_of_variable(q) for q in "up"); return A, iu, ip
A1, iu, ip = matrix("X(1)*(la*(Div_u+u(1)/X(1))*(Div_Test_u+Test_u(1)/X(1))+2*G*(Sym(Grad_u):Sym(Grad_Test_u)+u(1)*Test_u(1)/sqr(X(1)))-p*(Div_Test_u+Test_u(1)/X(1))-Test_p*(Div_u+u(1)/X(1)))"); A2 = matrix("-X(1)*kap*Grad_p.Grad_Test_p+0*u.Test_u")[0]
nu, U, P = mu.nbdof(), iu[0], ip[0]; Xu, Xp = mu.basic_dof_nodes(), mp.basic_dof_nodes(); c = np.arange(nu); n = A1.shape[0]; C = A1.tocsr(); pp = np.arange(P, P+mp.nbdof()); mask = np.zeros(n); mask[pp] = 1; prev = sp.diags(mask)@C@sp.diags(1-mask)          # rows of the pressure times the old displacement
tiny = 1e-9; crack = np.where((Xp[1] < tiny) & (Xp[0] < 1+tiny))[0]; far = np.where((Xp[0] > L-1e-6) | (Xp[1] > L-1e-6))[0]; hold = np.r_[U+np.where((c % 2 == 0) & (Xu[0] < tiny))[0], U+np.where((c % 2 == 1) & (Xu[1] < tiny) & (Xu[0] > 1-tiny))[0], P+far, P+crack]; free = np.setdiff1d(np.arange(n), hold); mid = U+int(np.argmin(np.hypot(*Xu)+10*(c % 2 == 0))); ax = np.where((Xp[0] < tiny) & (Xp[1] < 1))[0]; ax = ax[np.argsort(Xp[1, ax])]
F = np.zeros(n); F[U:U+nu] = np.ravel(gf.asm("generic", mi, 1, "X(1)*Test_v(2)", 1, "v", 1, mu, np.zeros(nu))); res = {}
for load in ("pull", "leak"):
    y = np.zeros(n); value = np.zeros(n); value[P+crack] = float(load == "leak"); f = F*(load == "pull"); o = dict(w=[], q=[]); it = int(np.argmin(np.abs(TIMES-3e-3)))
    for i, h in enumerate(BLOCKS):
        A = (A1+h*A2).tocsc(); lu = splu(A[free][:, free]); lift = A@value
        for _ in range(SUB): b = f+prev@y; y = value.copy(); y[free] = lu.solve((b-lift)[free])
        o["w"].append(2*y[mid]); o["q"].append(-4*np.pi*(A@y-b)[P+crack].sum()/h)
        if load == "leak" and i == it: o.update(z=Xp[1, ax], p=y[P+ax], tp=TIMES[i])
    res[load] = o
judge(res, time.time()-t0, n)
