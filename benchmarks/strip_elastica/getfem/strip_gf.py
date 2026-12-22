"""GetFEM: the strip as an ordinary solid (no shell theory), 2D, large deformation. python strip_gf.py CELLS DEGREE
Exact curve: the bent line that cannot stretch, solved here. The solid can stretch by 0.003 %."""
import json, math, sys, time
import getfem as gf, numpy as np
from scipy.integrate import solve_bvp
gf.util("trace level", 0); gf.util("warning level", 0); n, k = int(sys.argv[1]), int(sys.argv[2]); E, L, h, P, NS = 1.2e6, 10., .1, 4., 20; EI = E*h**3/12
def curve(p, old): return solve_bvp(lambda s, y: np.vstack([y[1], -p*np.cos(y[0])/EI, np.cos(y[0]), np.sin(y[0])]), lambda a, b: np.array([a[0], b[1], a[2], a[3]]), old.x, old.y, tol=1e-9, max_nodes=50000)
class Start: x = np.linspace(0, L, 101); y = np.vstack([0*x, 0*x, x, 0*x])
m = gf.Mesh("cartesian", np.linspace(0, L, n+1), np.array([-h/2, h/2])); f = m.outer_faces(); N = m.normal_of_faces(f); m.set_region(1, f[:, N[0] < -.5]); m.set_region(2, f[:, N[0] > .5]); mf = gf.MeshFem(m, 2); mf.set_classical_fem(k); mi = gf.MeshIm(m, 2*k); md = gf.Model("real"); md.add_fem_variable("u", mf); md.add_initialized_data("E", E); md.add_initialized_data("t", [0., 0.]); md.add_nonlinear_term(mi, "E/8*Norm_sqr((Id(2)+Grad_u)'*(Id(2)+Grad_u)-Id(2))"); md.add_linear_term(mi, "-t.Test_u", 2); md.add_Dirichlet_condition_with_simplification("u", 1)
X = mf.basic_dof_nodes()[:, 0::2]; mid = np.where(np.abs(X[1]) < 1e-9)[0] if k % 2 == 0 else None; mid = mid[np.argsort(X[0, mid])]; t0, its, ex, old, U, T = time.time(), 0, [], Start, [], []
for i in range(1, NS+1):
    p = P*i/NS; md.set_variable("t", [0., p/h]); a = md.solve("max_res", 1e-7, "max_iter", 60, "lsearch", "simplest", "alpha min", .1)[0]; its += a; assert a < 60, f"no convergence at load {p}"; old = curve(p, old); ex.append((old.y[2, -1]-L, old.y[3, -1])); u = md.variable("u").reshape(-1, 2)[mid]; U.append(u.copy()); T.append(i/NS)
err = max(math.hypot(u[-1, 0]-a, u[-1, 1]-b) for u, (a, b) in zip(U, ex))/L; r = dict(unknowns=int(mf.nbdof()), newton=int(its), wall=time.time()-t0, tip_dx=float(U[-1][-1, 0]), tip_dz=float(U[-1][-1, 1]), exact_dx=float(ex[-1][0]), exact_dz=float(ex[-1][1]), max_error_over_length=float(err)); print("RESULT", n, k, r); json.dump(dict(r, t=T, s=X[0, mid].tolist(), line=[u.tolist() for u in U]), open(f"strip_{n}_{k}.json", "w"))
