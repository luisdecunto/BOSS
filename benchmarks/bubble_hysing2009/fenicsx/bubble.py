"""Rising bubble (Hysing et al. 2009, case 1) with a Cahn-Hilliard interface.

Half domain by symmetry. The interface has a finite width eps, so this is an approximation
to the sharp-interface benchmark. Reference: centre 1.081 at t=3, peak rise speed 0.2417 at t=0.921.
Usage: python bubble.py [cells_across_half] [eps] [dt] [tag]
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from mpi4py import MPI
from common import BLUE, HEAT, SEQ, Video, node_map, plt, save, triangulation

nx = int(sys.argv[1]) if len(sys.argv) > 1 else 32; eps = float(sys.argv[2]) if len(sys.argv) > 2 else .01
dt = float(sys.argv[3]) if len(sys.argv) > 3 else .006; tag = sys.argv[4] if len(sys.argv) > 4 else "fine"
r1, r2, e1, e2, grav, sig = 1000., 100., 10., 1., .98, 24.5; M = .1*eps**2; st = sig*3/(2*np.sqrt(2))
m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [.5, 2]], [nx, 4*nx], diagonal=mesh.DiagonalType.left_right)
el = lambda k, **a: basix.ufl.element("Lagrange", "triangle", k, **a)
C = fem.functionspace(m, basix.ufl.mixed_element([el(2), el(2)])); W = fem.functionspace(m, basix.ufl.mixed_element([el(2, shape=(2,)), el(1)]))
c, c0, w = fem.Function(C), fem.Function(C), fem.Function(W); w0 = fem.Function(W)
S, mS = C.sub(0).collapse(); V, mV = W.sub(0).collapse(); g = ufl.grad; dx = ufl.dx(metadata={"quadrature_degree": 6})
c.sub(0).interpolate(lambda x: np.tanh((np.hypot(x[0], x[1]-.5)-.25)/(np.sqrt(2)*eps))); c0.x.array[:] = c.x.array   # -1 in the bubble
ph, mu = ufl.split(c); p0, _ = ufl.split(c0); a, b = ufl.TestFunctions(C); u0, _ = ufl.split(w0)
# Fully implicit: the usual convex splitting (lagged phi) drags on the interface and halved the rise speed.
Fc = ((ph-p0)/dt*a - ph*ufl.dot(u0, g(a)) + M*ufl.dot(g(mu), g(a)) + mu*b - st/eps*(ph**3-ph)*b - st*eps*ufl.dot(g(ph), g(b)))*dx
lu = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
ch = NonlinearProblem(Fc, c, petsc_options_prefix="ch_", petsc_options={**lu, "snes_rtol": 1e-7, "snes_atol": 1e-10, "snes_error_if_not_converged": True})
cl = lambda q: ufl.max_value(-1., ufl.min_value(1., q)); rho = lambda q: .5*(r1*(1+cl(q)) + r2*(1-cl(q))); eta = .5*(e1*(1+cl(ph)) + e2*(1-cl(ph)))
(u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
aN = (rho(ph)/dt*ufl.inner(u, v) + rho(ph)*ufl.inner(ufl.dot(g(u), u0), v) + 2*eta*ufl.inner(ufl.sym(g(u)), ufl.sym(g(v))) - p*ufl.div(v) - q*ufl.div(u))*dx
LN = (rho(ph)/dt*ufl.inner(u0, v) - (rho(ph)-r1)*grav*v[1] + mu*ufl.dot(g(ph), v))*dx      # hydrostatic part removed
z = fem.Function(V); Vx, _ = W.sub(0).sub(0).collapse(); zx = fem.Function(Vx); Q, _ = W.sub(1).collapse(); zq = fem.Function(Q)
side = lambda x: np.isclose(x[0], 0) | np.isclose(x[0], .5); tb = lambda x: np.isclose(x[1], 0) | np.isclose(x[1], 2)
bcs = [fem.dirichletbc(z, fem.locate_dofs_geometrical((W.sub(0), V), tb), W.sub(0)),
       fem.dirichletbc(zx, fem.locate_dofs_geometrical((W.sub(0).sub(0), Vx), side), W.sub(0).sub(0)),
       fem.dirichletbc(zq, fem.locate_dofs_geometrical((W.sub(1), Q), lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 2)), W.sub(1))]
ns = LinearProblem(aN, LN, bcs=bcs, u=w, petsc_options_prefix="ns_", petsc_options=lu)
x = ufl.SpatialCoordinate(m); un, _ = ufl.split(w); bub = .5*(1-ph)
area, ym, vm = (fem.form(k*dx) for k in (bub, bub*x[1], bub*un[1])); A0 = fem.assemble_scalar(area)
dofs = sum(s.dofmap.index_map.size_global*s.dofmap.index_map_bs for s in (C, W)); print("dofs", dofs, flush=True)
mS, mV = mS[0], mV[0]; perm = node_map(V, S)
tri = triangulation(S); X = S.tabulate_dof_coordinates(); hist, t0 = [], time.perf_counter()
if tag == "fine":
    vid = Video("bubble_bubble.mp4", 25); fig, ax = plt.subplots(1, 2, figsize=(10, 7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.4]))
    from matplotlib.tri import Triangulation
    mir = Triangulation(np.r_[X[:, 0], -X[:, 0]], np.r_[X[:, 1], X[:, 1]], np.vstack([tri.triangles, tri.triangles+len(X)]))
N = int(round(3/dt))
for n in range(1, N+1):
    ch.solve(); ns.solve(); A = fem.assemble_scalar(area)
    hist.append([n*dt, fem.assemble_scalar(ym)/A, fem.assemble_scalar(vm)/A, A/A0-1]); c0.x.array[:] = c.x.array; w0.x.array[:] = w.x.array
    if n % 50 == 0: print(f"t={n*dt:.2f} y={hist[-1][1]:.4f} v={hist[-1][2]:.4f} dA={hist[-1][3]:.1e} wall={time.perf_counter()-t0:.0f}s", flush=True)
    if tag == "fine" and n % 4 == 0:
        f = c.x.array[mS]; s = np.linalg.norm(w.x.array[mV].reshape(-1, 2), axis=1)[perm]; h = np.array(hist); k = ax[0]; k.clear()
        k.tripcolor(mir, np.r_[s, s], cmap=SEQ, vmin=0, vmax=.45, shading="gouraud"); k.tricontour(mir, np.r_[f, f], [0], colors="#f47230", linewidths=3)
        k.set_aspect("equal"); k.set_axis_off(); k.set_title(f"Flow speed and interface\nt = {n*dt:.2f} s", loc="left")
        k = ax[1]; k.clear(); k.plot(h[:, 0], h[:, 2], color=BLUE); k.axhline(.2417, color="#666666", lw=1, ls="--"); k.text(3, .2417, "reference peak 0.2417", ha="right", va="bottom", color="#666666")
        k.set_xlim(0, 3); k.set_ylim(0, .28); k.set_xlabel("Time [s]"); k.set_title("Rise speed", loc="left"); vid.add(fig)
if tag == "fine": fig.savefig("bubble_bubble.png", dpi=130); vid.close()
h = np.array(hist); np.save(f"bubble_{tag}.npy", h); k = h[:, 2].argmax()
res = dict(tag=tag, dofs=dofs, eps=eps, dt=dt, vmax=h[k, 2], t_vmax=h[k, 0], y_end=h[-1, 1], area_drift=h[-1, 3], wall=time.perf_counter()-t0, ref=dict(vmax=.2417, t_vmax=.9213, y_end=1.0813))
print(res); save("bubble_"+tag, res)
