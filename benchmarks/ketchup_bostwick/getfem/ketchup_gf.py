"""GetFEM: linear cells along the channel. python ketchup_gf.py"""
import getfem as gf
from ketchup import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); runs = {}; m = gf.Mesh("cartesian", np.linspace(0, WIDE, N+1)); mf = gf.MeshFem(m, 1); mf.set_classical_fem(1); mi = gf.MeshIm(m, 8); q = mf.nbdof(); x = mf.basic_dof_nodes()[0]; o = np.argsort(x)
def csr(A): A.to_csc(); a, i = A.csc_ind(); return sp.csc_matrix((A.csc_val(), i, a), shape=(q, q)).tocsr()
M = csr(gf.asm_generic(mi, 2, "Test_h*Test2_h", -1, "h", 1, mf, np.zeros(q)))
for k, n in LIQUIDS.items():
    e = f"pow(abs(h),{2+1/n})*pow(Norm_sqr(Grad_h)+1e-16,{(1/n-1)/2})*Grad_h.Grad_Test_h"
    def flux(u): return np.asarray(gf.asm_generic(mi, 1, e, -1, "h", 1, mf, u)).ravel(), csr(gf.asm_generic(mi, 2, e, -1, "h", 1, mf, u))
    runs[k] = (x[o], [(t, u[o]) for t, u in spread(n, x, M, flux)]); print(k, "%.0f s" % (time.time()-t0), flush=True)
judge(runs, N+1, time.time()-t0)
