"""GetFEM: solves the beam for the present crack, quadratic triangles, plane strain. python crack_gf.py [TEST ...]"""
import sys, time
import getfem as gf, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from holes import *
gf.util("trace level", 0); gf.util("warning level", 0)
def solve(name, g):
    g.finalize(); m = gf.Mesh("import", "gmsh", name+".msh"); mf, md = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mf.set_classical_fem(2); md.set_classical_fem(0); mi = gf.MeshIm(m, 4); n = md.nbdof(); la = 2*G*NU/(1-2*NU); K = gf.asm_linear_elasticity(mi, mf, md, np.full(n, la), np.full(n, G)); K.to_csc(); p, i = K.csc_ind(); K = sp.csc_matrix((K.csc_val(), i, p), shape=(mf.nbdof(),)*2); X = mf.basic_dof_nodes()[:, ::2].T; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))
    f = np.zeros(mf.nbdof()); f[2*at(10, H)+1] = -1; free = np.setdiff1d(np.arange(len(f)), [2*at(1, 0), 2*at(1, 0)+1, 2*at(19, 0)+1]); u = np.zeros(len(f)); u[free] = sl.spsolve(K[free][:, free], f[free]); return X, u.reshape(-1, 2)
if __name__ == "__main__": t0 = time.time(); judge({t: grow(t, solve) for t in sys.argv[1:] or TESTS}, time.time()-t0)
