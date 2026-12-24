"""GetFEM: cells of second order (triangles, bricks for the cube). python heap_gf.py"""
import getfem as gf
from heap import *
from shapes import *
gf.util("trace level", 0); gf.util("warning level", 0)
def build(shape):
    n = round(1/H)
    if shape == "slab": m = gf.Mesh("regular simplices", np.linspace(0, 1, n+1), np.linspace(0, .1, 2))
    elif shape == "cube": s = np.linspace(0, 1, max(6, round(.4/H))+1); m = gf.Mesh("cartesian", s, s, s)
    else: quarter(shape).finalize(); m = gf.Mesh("import", "gmsh", shape+".msh")
    mf = gf.MeshFem(m, 1); mf.set_classical_fem(2); mi = gf.MeshIm(m, 5); X = mf.basic_dof_nodes(); N = X.shape[1]; free = np.where(~outside[shape](X))[0]; mid = int(np.abs(X[:, free]).sum(0).argmin()); r = "2*pi*X(1)*" if shape == "ball" else ""; zero = np.zeros(N)
    def mat(e, U=zero): K = gf.asm_generic(mi, 2, r+e, -1, "T", 1, mf, U); K.to_csc(); a, i = K.csc_ind(); return sp.csc_matrix((K.csc_val(), i, a), shape=(N, N))[free][:, free]
    def react(U): Z = zero.copy(); Z[free] = U; return np.asarray(gf.asm_generic(mi, 1, r+"exp(T)*Test_T", -1, "T", 1, mf, Z)).ravel()[free], mat("exp(T)*Test_T*Test2_T", Z)
    return Heap(mat("Grad_Test_T.Grad_Test2_T"), mat("Test_T*Test2_T"), react, mid), N
if __name__ == "__main__": main(build, 0)
