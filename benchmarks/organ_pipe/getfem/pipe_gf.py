"""GetFEM: triangles of third order. python pipe_gf.py"""
import getfem as gf, scipy.sparse as sp
from pipe import *
gf.util("trace level", 0); gf.util("warning level", 0); mesh("pipe").finalize(); m = gf.Mesh("import", "gmsh", "pipe.msh"); mf = gf.MeshFem(m, 1); mf.set_classical_fem(3); mi = gf.MeshIm(m, 8); N = mf.nbdof(); zero = np.zeros(N); d = gf.MeshImData(mi, -1, 1); f = m.outer_faces(); mid = np.array([m.normal_of_face(int(c), int(k))[0] for c, k in f.T]); f = f[:, mid < -.999]; m.set_region(2, f)
md = gf.Model("real"); md.add_fem_data("z", mf); X = np.asarray(md.interpolation("X", gf.MeshImData(mi, -1, 2))).reshape(-1, 2)
def csr(K): K.to_csc(); a, i = K.csc_ind(); return sp.csc_matrix((K.csc_val(), i, a), shape=(N, N)).tocsr()
def matrix(f): a = f(X[:, 0], X[:, 1]); return csr(gf.asm_generic(mi, 2, "a*Grad_Test_p(1)*Grad_Test2_p(1)+b*Grad_Test_p(2)*Grad_Test2_p(2)+c*Test_p*Test2_p", -1, "p", 1, mf, zero, "a", 0, d, a[0], "b", 0, d, a[1], "c", 0, d, a[2]))
cut = f"Heaviside({LONG}+1e-6-abs(X(1)))*Heaviside(1+1e-6-X(2))*X(2)*"; back = csr(gf.asm_generic(mi, 2, cut+"Test_p*Test2_p", 2, "p", 1, mf, zero)), np.asarray(gf.asm_generic(mi, 1, cut+"Test_p", 2, "p", 1, mf, zero)).ravel()
judge(matrix, back, N)
