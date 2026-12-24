"""GetFEM: the same equations as text, same elements. python cells_gf.py CELLS_OVER_THE_DEPTH"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from cells import *
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; t0 = time.time(); rows = []
for R in SHARES:
    for a in waves(R):
        m = gf.Mesh("cartesian", np.linspace(0, np.pi/a, int(1.5*n)+1), .5+.5*np.sin(np.pi*(np.linspace(0, 1, n+1)-.5))); F = m.outer_faces(); m.set_region(1, F[:, m.normal_of_faces(F)[1] > .5]); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(2,6)")); md = gf.Model("real"); f = {}
        for k, d, o in (("u", 2, 2), ("p", 1, 1), ("T", 1, 2)): f[k] = gf.MeshFem(m, d); f[k].set_fem(gf.Fem(f"FEM_QK(2,{o})")); md.add_fem_variable(k, f[k])
        def mat(e, reg=-1): A = gf.asm("generic", mi, 2, e, reg, md); A.to_csc(); q, r = A.csc_ind(); return sp.csc_matrix((A.csc_val(), r, q), shape=(md.nbdof(),)*2)
        slow = mat("Grad_u:Grad_Test_u-p*Div_Test_u-Test_p*Div_u+Grad_T.Grad_Test_T-u(2)*Test_T"); lift, pull = mat("T*Test_u(2)"), mat("-Grad_T(1)*Test_u(1)", 1); X = {k: v.basic_dof_nodes() for k, v in f.items()}; at = lambda k: int(md.interval_of_variable(k)[0]); near = np.isclose
        x, z = X["u"]; c = np.arange(len(x))%2; side = near(x, 0)|near(x, np.pi/a); fix = np.r_[at("u")+np.flatnonzero(((c == 0)&(side|near(z, 0)))|((c == 1)&(near(z, 0)|near(z, 1)))), at("T")+np.flatnonzero(near(X["T"][1], 0)), at("p")+np.flatnonzero(near(X["p"][1], 0)&near(X["p"][0], 0))]; i = np.setdiff1d(np.arange(slow.shape[0]), fix)
        A, B = (slow-R*lift, pull) if R < 660 else (slow, lift); A, B = A[i][:, i], B[i][:, i]; lu = sl.splu(A.tocsc()); val = sl.eigs(sl.LinearOperator(A.shape, lambda z: lu.solve(B@z), dtype=float), k=4, which="LR", v0=np.ones(len(i)), return_eigenvectors=False); rows.append((R, a, 1/val.real.max()))
store(rows, slow.shape[0], time.time()-t0)
