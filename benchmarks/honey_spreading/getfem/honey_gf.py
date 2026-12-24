"""GetFEM: linear cells along the plate. python honey_gf.py"""
import getfem as gf
from honey import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); runs = {}
for kind in POWER:
    m = gf.Mesh("cartesian", np.linspace(0, WIDE[kind], N+1)); mf = gf.MeshFem(m, 1); mf.set_classical_fem(1); mi = gf.MeshIm(m, 4); n = mf.nbdof(); r = "*2*pi*X(1)" if kind == "round" else ""; x = mf.basic_dof_nodes()[0]; o = np.argsort(x)
    def csr(A): A.to_csc(); a, i = A.csc_ind(); return sp.csc_matrix((A.csc_val(), i, a), shape=(n, n)).tocsr()
    M = csr(gf.asm_generic(mi, 2, "Test_h*Test2_h"+r, -1, "h", 1, mf, np.zeros(n)))
    def flux(q): e = "pow(h,3)*Grad_h.Grad_Test_h"+r; return np.asarray(gf.asm_generic(mi, 1, e, -1, "h", 1, mf, q)).ravel(), csr(gf.asm_generic(mi, 2, e, -1, "h", 1, mf, q))
    runs[kind] = (x[o], [(t, q[o]) for t, q in spread(kind, x, M, flux)])
judge(runs, N+1, time.time()-t0)
