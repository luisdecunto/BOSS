"""GetFEM: the same matrices from text formulas, quadratic squares. python ring_gf.py CELLS_THROUGH_THE_THICKNESS"""
import sys, time
import getfem as gf
from ring import *
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; rows = []
for x in XS:
    t0 = time.time(); b = thickness(x); m = gf.Mesh("cartesian", np.linspace(0, ASPECT*b, 16*n+1), np.linspace(0, b, n+1)); mu, mt = gf.MeshFem(m, 2), gf.MeshFem(m, 1); [f.set_fem(gf.Fem("FEM_QK(2,2)")) for f in (mu, mt)]; mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(2,4)"))
    md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("T", mt); [md.add_initialized_data(k, v) for k, v in dict(c=EY/(1-NU**2), nu=NU, r=RHO, p=EY*AL/(1-NU)).items()]; a, k = mu.nbdof(), mt.nbdof(); U, W = [slice(*(lambda i: (int(i[0]), int(i[0])+int(i[1])))(md.interval_of_variable(s))) for s in ("u", "T")]
    def mat(e): A = gf.asm("generic", mi, 2, e, -1, md); A.to_csc(); q, r = A.csc_ind(); return sp.csc_matrix((A.csc_val(), r, q), shape=(a+k,)*2)
    S = mat("c*((1-nu)*Sym(Grad_u):Grad_Test_u+nu*Div_u*Div_Test_u)")[U, U]; X = mu.basic_dof_nodes()[0]; free = np.flatnonzero((X > 1e-9*b)&(X < ASPECT*b*(1-1e-9)))
    d, w, z, t = ring(mat("r*u.Test_u")[U, U], S, mat("p*T*Div_Test_u")[U, W], mat("Grad_T.Grad_Test_T")[W, W], mat("T*Test_T")[W, W], free); rows.append((x, b, d, w, a+k, time.time()-t0))
store(rows)
