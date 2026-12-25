"""GetFEM: rectangles of second order, Newton with the distance of the rings as one more unknown. python film_gf.py [N]"""
import sys
import getfem as gf
from film import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24; t0 = time.time()
def block(x, y): m = gf.Mesh("regular simplices", x, y); f = gf.MeshFem(m, 1); f.set_classical_fem(2); return m, f, gf.MeshIm(m, gf.Integ("IM_TRIANGLE(8)"))
m, f, im = block(np.linspace(0, np.pi/2, N+1), np.linspace(0, 1, 2*N+1)); P = m.pts(); side = lambda y, i: m.set_region(i, m.faces_from_pid(np.where(np.isclose(P[1], y))[0])); side(0, 1); side(1, 2); md = gf.Model("real"); md.add_fem_variable("r", f); md.add_variable("H", 1); md.add_initialized_data("a", [.995]); q = f.basic_dof_nodes(); md.set_variable("r", .995+.005*q[1]**2); md.set_variable("H", [.1]); D = "sqrt(sqr(r)*(sqr(H)+sqr(Grad_r(2)))+sqr(H)*sqr(Grad_r(1)))"
md.add_nonlinear_term(im, f"(r*(sqr(H)+sqr(Grad_r(2)))*Test_r+sqr(r)*Grad_r(2)*Grad_Test_r(2)+sqr(H)*Grad_r(1)*Grad_Test_r(1))/{D}"); md.add_nonlinear_term(im, "(r-a)*Test_H", 1); md.add_initialized_data("one", [1.]); md.add_Dirichlet_condition_with_simplification("r", 2, "one"); hs, F, S, keepers = [], [], [], []
for a in NECKS:
    md.set_variable("a", [a]); md.solve("max_res", 1e-11, "max_iter", 60, "lsolver", "mumps"); H = float(md.variable("H")[0]); hs.append(2*H); F.append(4*float(gf.asm_generic(im, 0, f"(sqr(r)*H+H*sqr(Grad_r(1)))/{D}", -1, md))); S.append(8*float(gf.asm_generic(im, 0, D, -1, md))); keepers.append(md.variable("r").copy()); print(f"neck {a:.3f} distance {hs[-1]:.6f} exact {distance(a):.6f}", flush=True)
n1 = f.nbdof(); o = np.where(np.isclose(q[0], 0))[0]; o = o[q[1, o].argsort()]
m2, f2, im2 = block(np.linspace(0, 1, 2*N+1), np.linspace(0, 1, 2*N+1)); m2.set_region(1, m2.outer_faces()); q2 = f2.basic_dof_nodes(); md = gf.Model("real"); md.add_fem_variable("z", f2); z0 = FRAME(*q2); md.set_variable("z", z0); md.add_nonlinear_term(im2, "Grad_z.Grad_Test_z/sqrt(1+Norm_sqr(Grad_z))"); md.add_initialized_fem_data("z0", f2, z0); md.add_Dirichlet_condition_with_simplification("z", 1, "z0"); md.solve("max_res", 1e-11, "max_iter", 60, "lsolver", "mumps")
judge(hs, F, S, float(gf.asm_generic(im2, 0, "sqrt(1+Norm_sqr(Grad_z))", -1, md)), n1+f2.nbdof(), time.time()-t0); np.savez_compressed("fields.npz", s=q[1, o], r=np.array(keepers)[:, o], h=hs, a=NECKS, x=q2.T, z=md.variable("z"))
