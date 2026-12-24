"""GetFEM: matrices from text formulas, quadratic triangles with curved edges; waves first, then the temperature. python micro_gf.py"""
import time
import getfem as gf, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from micro import *
gf.util("trace level", 0); gf.util("warning level", 0); out = {}
for name, a in RADII.items():
    t0 = time.time(); m = gf.Mesh("import", "gmsh", f"{name}.msh"); mf = gf.MeshFem(m, 1); mf.set_classical_fem(2); mi = gf.MeshIm(m, 6); mfT = gf.MeshFem(m, 1); mfT.set_classical_fem(2, m.region(1)[0]); al, be = absorb(outer(a)); m.set_region(5, m.outer_faces(m.region(1)[0])); m.set_region(6, m.outer_faces())
    def mat(e, reg, f=mf, z=None): T = gf.asm("generic", mi, 2, e, reg, "E", 1, f, np.zeros(f.nbdof()) if z is None else z); T.to_csc(); q, r = T.csc_ind(); return sp.csc_matrix((T.csc_val(), r, q), shape=(f.nbdof(),)*2)
    def vec(e, reg): return np.ravel(gf.asm("generic", mi, 1, e, reg, "E", 1, mf, np.zeros(mf.nbdof())))
    s, n = "([-X(2);X(1)]/Norm(X))", "(X/Norm(X))"; c, z, dc, dz = f"cos({K0!r}*X(1))", f"(-sin({K0!r}*X(1)))", f"(-{K0!r}*sin({K0!r}*X(1)))", f"(-{K0!r}*cos({K0!r}*X(1)))"
    A = mat("Grad_E.Grad_Test_E", -1)-K0**2*(mat("E*Test_E", 2)+ER*mat("E*Test_E", 1))-al*mat("E*Test_E", 6)+be*mat(f"(Grad_E.{s})*(Grad_Test_E.{s})", 6)
    B = lambda f, d: vec(f"{d}*{n}(1)*Test_E".replace(f"{n}(1)", "X(1)/Norm(X)"), 6)-al*vec(f"{f}*Test_E", 6)+be*vec(f"{d}*(-X(2)/Norm(X))*(Grad_Test_E.{s})", 6); E = E0*sl.splu(A).solve(B(c, dc)+1j*B(z, dz))
    q = f"{W*EPS0*(-ER.imag)/2!r}*(sqr(Er)+sqr(Ei))"; arg = ("Er", 0, mf, E.real, "Ei", 0, mf, E.imag); P = float(np.ravel(gf.asm("generic", mi, 0, q, 1, *arg))[0]); L = np.ravel(gf.asm("generic", mi, 1, q+"*Test_T", 1, *arg, "T", 1, mfT, np.zeros(mfT.nbdof())))
    K = KT*mat("Grad_E.Grad_Test_E", 1, mfT)+HT*mat("E*Test_E", 5, mfT); T = sl.splu(K.tocsc()).solve(L); X, Y = mfT.basic_dof_nodes(), mf.basic_dof_nodes(); from scipy.spatial import cKDTree
    i = cKDTree(Y.T).query(X.T)[1]; out[name] = judge(name, X[0], X[1], E[i], T, P, mf.nbdof(), time.time()-t0)
store(out)
