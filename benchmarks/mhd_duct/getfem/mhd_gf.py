"""GetFEM: the same equations as text, quadratic quadrilaterals, a quarter of the duct. python mhd_gf.py [CELLS]"""
import sys, time
import getfem as gf, numpy as np
from mhd import *
gf.util("trace level", 0); gf.util("warning level", 0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 32; rows = []
for kind, Ha in CASES:
    t0 = time.time(); gx, gy = grid(n, Ha); m = gf.Mesh("cartesian", gx, gy); F = m.outer_faces(); N = m.normal_of_faces(F); R, T, B = F[:, N[0] > .5], F[:, N[1] > .5], F[:, N[1] < -.5]
    m.set_region(1, np.hstack([R, T])); m.set_region(2, np.hstack([R, B]+([T] if kind == "shercliff" else []))); mf = gf.MeshFem(m, 1); mf.set_fem(gf.Fem("FEM_QK(2,2)")); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(2,6)"))
    md = gf.Model("real"); md.add_fem_variable("u", mf); md.add_fem_variable("b", mf); md.add_initialized_data("Ha", Ha)
    md.add_linear_term(mi, "Grad_u.Grad_Test_u+Grad_b.Grad_Test_b-Ha*Grad_b(2)*Test_u-Ha*Grad_u(2)*Test_b"); md.add_source_term(mi, "Test_u"); md.add_Dirichlet_condition_with_simplification("u", 1); md.add_Dirichlet_condition_with_simplification("b", 2)
    md.solve("max_res", 1e-11, "lsolver", "mumps"); u, b = md.variable("u"), md.variable("b"); Q = 4*float(gf.asm("generic", mi, 0, "u", -1, md)); P = mf.basic_dof_nodes(); rows.append(judge(kind, Ha, Q, P[0], P[1], u, b, 2*mf.nbdof(), time.time()-t0))
store(rows)
