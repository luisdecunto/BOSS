"""GetFEM: electric potential (cubic), then slow flow of both liquids (quadratic with bubble, pressure free to jump), pulled by the electric stress on the surface. python drop_gf.py"""
import time
import getfem as gf, numpy as np
from drop import *
gf.util("trace level", 0); gf.util("warning level", 0); m = gf.Mesh("import", "gmsh", "drop.msh"); GAM = 1e7; s_ = m.outer_faces(m.region(1)[0]); ravel = np.ravel
# faces of the drop on its surface: the outward normal points away from the middle
nf = m.normal_of_faces(s_); m.set_region(8, s_[:, (nf[0] > 1e-6)&(nf[1] > 1e-6)])
mi = gf.MeshIm(m, gf.Integ("IM_TRIANGLE(8)")); mf0 = gf.MeshFem(m, 1); mf0.set_classical_discontinuous_fem(0); mfe = gf.MeshFem(m, 1); mfe.set_classical_fem(3); mfu = gf.MeshFem(m, 2); mfu.set_fem(gf.Fem("FEM_PK_WITH_CUBIC_BUBBLE(2,2)")); mfp = gf.MeshFem(m, 1); mfp.set_classical_discontinuous_fem(1); mfs = gf.MeshFem(m, 2); mfs.set_classical_fem(2); out = {}
where = np.zeros(mf0.nbdof(), bool); where[mf0.basic_dof_on_region(1)] = True
for name, c in CASES.items():
    t0 = time.time(); P = [np.where(where, a, 1.) for a in c]; md = gf.Model("real"); [md.add_initialized_fem_data(k, mf0, v) for k, v in zip(("R", "S", "M"), P)]; md.add_fem_variable("f", mfe); md.add_linear_term(mi, "R*X(1)*Grad_f.Grad_Test_f"); md.add_initialized_fem_data("g", mfe, -mfe.basic_dof_nodes()[1]); md.add_Dirichlet_condition_with_simplification("f", 4, "g"); md.add_Dirichlet_condition_with_simplification("f", 5); md.solve("max_res", 1e-11, "lsolver", "mumps"); f = md.variable("f")
    q = gf.Model("real"); [q.add_initialized_fem_data(k, mf0, v) for k, v in zip(("R", "S", "M"), P)]; q.add_initialized_fem_data("f", mfe, f); q.add_initialized_data("G", GAM); q.add_fem_variable("u", mfu); q.add_fem_variable("p", mfp)
    q.add_linear_term(mi, "X(1)*(2*M*(Sym(Grad_u):Grad_Test_u+u(1)*Test_u(1)/sqr(X(1)))-p*(Trace(Grad_Test_u)+Test_u(1)/X(1))-Test_p*(Trace(Grad_u)+u(1)/X(1)))"); q.add_linear_term(mi, "G*X(1)*(u.X)*(Test_u.X)/Norm_sqr(X)", 8)
    out_, in_ = "Interpolate(Grad_f,neighbor_element)", "Grad_f"; T = lambda s, g: f"{s}*(({g}.Normal)*{g}-Norm_sqr({g})/2*Normal)"; q.add_source_term(mi, f"X(1)*(({T('Interpolate(S,neighbor_element)', out_)})-({T('S', in_)})).Test_u", 8)
    for i, reg in ((1, 6), (2, 5)): q.add_initialized_data(f"H{i}", [[1., 0.], [0., 0.]] if i == 1 else [[0., 0.], [0., 1.]]); q.add_initialized_data(f"z{i}", [0., 0.]); q.add_generalized_Dirichlet_condition_with_penalization(mi, "u", 1e9, reg, f"z{i}", f"H{i}")
    q.solve("max_res", 1e-7, "max_iter", 3, "lsolver", "mumps"); u = q.variable("u"); part = 5*float(ravel(gf.asm("generic", mi, 0, "G*X(1)*(u.X)/Norm(X)*(3*sqr(X(2))/Norm_sqr(X)-1)/2", 8, q))[0]); I = float(ravel(gf.asm("generic", mi, 0, "-X(1)*Grad_f(2)", 1, q))[0])/float(ravel(gf.asm("generic", mi, 0, "X(1)", 1, q))[0])
    z = gf.compute_interpolate_on(mfu, u, mfs).reshape(-1, 2); x = mfs.basic_dof_nodes()[:, ::2].T; i = np.flatnonzero(np.abs(np.hypot(*x.T)-1) < 1e-6); t = np.arctan2(x[i, 0], x[i, 1]); out[name] = judge(c, x, z, t, z[i, 0]*np.cos(t)-z[i, 1]*np.sin(t), part, I, mfu.nbdof()+mfp.nbdof(), time.time()-t0)
store(out)
