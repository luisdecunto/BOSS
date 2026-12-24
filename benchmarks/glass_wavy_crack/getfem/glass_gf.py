"""GetFEM: thermal stress in the cracked strip for several places of the water surface at once (one matrix), quadratic triangles, plane stress. python glass_gf.py start|8.44|9.52"""
import getfem as gf, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from glass import *
gf.util("trace level", 0); gf.util("warning level", 0)
def solve(name, g, L, fronts, P):
    g.finalize(); m = gf.Mesh("import", "gmsh", name+".msh"); mf, md = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mf.set_classical_fem(2); md.set_classical_fem(0); mi = gf.MeshIm(m, 6); n = md.nbdof(); K = gf.asm_linear_elasticity(mi, mf, md, np.full(n, NU/(1-NU**2)), np.full(n, G)); K.to_csc(); p, i = K.csc_ind(); K = sp.csc_matrix((K.csc_val(), i, p), shape=(mf.nbdof(),)*2); X = mf.basic_dof_nodes()[:, ::2].T; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))
    free = np.setdiff1d(np.arange(len(X)*2), [2*at(L, -1), 2*at(L, -1)+1, 2*at(L, 1)]); lu = sl.splu(K[free][:, free]); U = []
    for f in fronts: b = gf.asm_generic(mi, 1, "%.15g*(1-exp(-%.15g*max(X(1)-(%.15g),0)))*Div_Test_u" % (1/(1-NU), P, f), -1, "u", True, mf, np.zeros(len(X)*2)); u = np.zeros(len(b)); u[free] = lu.solve(b[free]); U.append(u.reshape(-1, 2))
    return X, np.array(U)
if __name__ == "__main__": main(solve)
