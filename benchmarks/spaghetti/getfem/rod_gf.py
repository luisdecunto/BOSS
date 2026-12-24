"""GetFEM: beam elements with deflection and slope at every node (Hermite). python rod_gf.py"""
import getfem as gf
from rod import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); m = gf.Mesh("cartesian", np.linspace(0, 1, N+1)); mf = gf.MeshFem(m, 1); mf.set_fem(gf.Fem("FEM_HERMITE(1)")); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS1D(8)")); n = mf.nbdof(); md = gf.MeshFem(m, 1); md.set_classical_fem(0)
def csr(e): A = gf.asm_generic(mi, 2, e, -1, "w", 1, mf, np.zeros(n)); A.to_csc(); a, i = A.csc_ind(); return sp.csc_matrix((A.csc_val(), i, a), shape=(n, n)).tocsr()
A = gf.asm_bilaplacian(mi, mf, md, np.ones(md.nbdof())); A.to_csc(); a, i = A.csc_ind(); K = sp.csc_matrix((A.csc_val(), i, a), shape=(n, n)).tocsr(); M = csr("Test_w*Test2_w"); X = mf.basic_dof_nodes()[0]; free = np.where(X < 1-1e-9)[0]; b = np.asarray(gf.asm_generic(mi, 1, "sqr(1-X(1))/2*Test_w", -1, "w", 1, mf, np.zeros(n))).ravel(); w = sl.spsolve(M[free][:, free].tocsc(), b[free])
P = (np.arange(N)[:, None]+[.2113, .7887]).ravel()/N
def curvature(q): z = np.zeros(n); z[free] = q; return np.asarray(gf.compute_interpolate_on(mc, gf.compute_hessian(mf, z, mc).ravel(), P[None])).ravel()
mc = gf.MeshFem(m, 1); mc.set_classical_discontinuous_fem(1); T, C = march(K[free][:, free], M[free][:, free], w, curvature); judge(P, T, C, n, time.time()-t0)
