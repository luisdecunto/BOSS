"""GetFEM: the same mesh and elements; matrices from GetFEM, solved with SciPy. python gel_gf.py [CELLS PER QUARTER TURN]"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from gel import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); X, C = mesh(int(sys.argv[1]) if len(sys.argv) > 1 else 20); m = gf.Mesh("empty", 2); f = 1e4; m.add_convex(gf.GeoTrans("GT_PK(2,1)"), f*X[C].transpose(2, 1, 0)); assert m.nbpts() == len(X), "GetFEM merged points of the mesh"; m.transform(np.eye(2)/f)
mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); mi = gf.MeshIm(m, 4); assert mp.nbdof() == len(X), "GetFEM merged or doubled unknowns"
def matrix(expr):
    md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_linear_term(mi, expr+"+0*u.Test_u+0*p*Test_p"); md.assembly("build_matrix"); T = md.tangent_matrix(); jc, ir = T.csc_ind(); n = mu.nbdof()+mp.nbdof(); return sp.csc_matrix((np.ravel(T.csc_val()), ir, jc), shape=(n, n)), md.interval_of_variable("u")[0], md.interval_of_variable("p")[0]
SHEAR, U, P = matrix("2*Sym(Grad_u):Sym(Grad_Test_u)-2/3*Div_u*Div_Test_u-p*Div_Test_u"); BULK, FLOW, STORE, MOVE = (matrix(q)[0] for q in ("Div_u*Div_Test_u", "-Grad_p.Grad_Test_p", "-Div_u*Test_p", "-Div_u*Grad_Test_p(1)"))
xu, xp = mu.basic_dof_nodes()[:, 0::2], mp.basic_dof_nodes(); n = SHEAR.shape[0]; nn = xu.shape[1]; ux, uy, _ = far(xu); pf = far(xp)[2]; ring = lambda x: np.isclose(np.hypot(*x), R1, rtol=1e-2); low = lambda x: np.abs(x[1]) < 1e-12; val = np.zeros(n); hold = np.zeros(n, bool); iu, ip = U+2*np.arange(nn), P+np.arange(xp.shape[1])
k = ring(xu); hold[iu[k]] = hold[iu[k]+1] = True; val[iu[k]], val[iu[k]+1] = ux[k], uy[k]; k = low(xu) & (xu[0] > -1e-12); hold[iu[k]+1] = True; val[iu[k]+1] = 0; k = ring(xp); hold[ip[k]] = True; val[ip[k]] = pf[k]; opened = ip[low(xp) & (xp[0] < 1e-12)]
face = np.where(low(xu) & (xu[0] < 0))[0]; face = face[np.argsort(-xu[0, face])]; ahead = np.where(low(xp) & (xp[0] > 0))[0]; ahead = ahead[np.argsort(xp[0, ahead])]; out = {"grow": {}, "hold": {}}
def solve(A):                                     # returns a function: right side -> solution
    A = A.tocsc(); lu = splu(A[free][:, free]); lift = A@val
    def go(b): y = val.copy(); y[free] = lu.solve((b-lift)[free]); return y
    return go
for kg in KG:
    for load in ("grow", "hold"):
        hold[opened] = load == "grow"; free = np.where(~hold)[0]
        if load == "grow": y = solve(SHEAR+kg*BULK+PERM(kg)*FLOW+MOVE)(np.zeros(n))
        else:
            y = np.zeros(n)
            for h in BLOCKS:
                go = solve(SHEAR+kg*BULK+h*PERM(kg)*FLOW+STORE)
                for _ in range(SUB): y = go(STORE@y)
        out[load][kg] = dict(x=xu[0, face], uy=y[iu[face]+1], r=xp[0, ahead], p=y[ip[ahead]]); print(load, kg, 1/tip(xu[0, face], y[iu[face]+1], kg), PAPER[kg] if load == "grow" else EXACT(kg), round(time.time()-t0), "s", flush=True)
judge(out, time.time()-t0, n)
