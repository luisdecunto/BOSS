"""Buoyancy-driven flow in a square cavity, air, Pr = 0.71.

Steady monolithic Newton, raising Ra until it fails. Average Nusselt numbers:
de Vahl Davis 1983 (Ra<=1e6), Le Quere 1991 (Ra>=1e7).
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from common import HEAT, SEQ, node_map, plt, save, triangulation

REF = {1e3: 1.118, 1e4: 2.243, 1e5: 4.519, 1e6: 8.800, 1e7: 16.523, 1e8: 30.225}
PR, N = 0.71, 48
m = mesh.create_unit_square(MPI.COMM_WORLD, N, N, diagonal=mesh.DiagonalType.crossed)
X = m.geometry.x                               # cluster cells at the walls
X[:, :2] = 0.5*(1 + np.tanh(2.2*(2*X[:, :2] - 1))/np.tanh(2.2))
v2 = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
q2, p1 = (basix.ufl.element("Lagrange", "triangle", k) for k in (2, 1))
W = fem.functionspace(m, basix.ufl.mixed_element([v2, p1, q2]))
w = fem.Function(W); u, p, T = ufl.split(w); v, q, s = ufl.TestFunctions(W)
Ra = fem.Constant(m, 1e3)
nu, ka = ufl.sqrt(PR/Ra), 1/ufl.sqrt(PR*Ra)    # free-fall scaling
g = ufl.grad
F = (ufl.inner(ufl.dot(u, ufl.nabla_grad(u)), v) + nu*ufl.inner(g(u), g(v)) - p*ufl.div(v)
     - T*v[1] - q*ufl.div(u) + ufl.dot(u, g(T))*s + ka*ufl.inner(g(T), g(s)))*ufl.dx
V0, _ = W.sub(0).collapse(); Q0, _ = W.sub(1).collapse(); T0, _ = W.sub(2).collapse()
wall = lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)
z = fem.Function(V0); hot = fem.Function(T0); hot.x.array[:] = .5
cold = fem.Function(T0); cold.x.array[:] = -.5; pz = fem.Function(Q0)
def bc(f, sub, V, where):
    return fem.dirichletbc(f, fem.locate_dofs_geometrical((W.sub(sub), V), where), W.sub(sub))
bcs = [bc(z, 0, V0, wall), bc(hot, 2, T0, lambda x: np.isclose(x[0], 0)),
       bc(cold, 2, T0, lambda x: np.isclose(x[0], 1)),
       bc(pz, 1, Q0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0))]
prob = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="cav_", petsc_options={
    "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
    "snes_rtol": 1e-9, "snes_atol": 1e-11, "snes_max_it": 25})
nuss = fem.form((u[0]*T/ka - T.dx(0))*ufl.dx)

if __name__ == "__main__":
    n = W.dofmap.index_map.size_global*W.dofmap.index_map_bs
    out, fields, ra, good, step = [], {}, 1e3, None, 0.5
    print("dofs", n, flush=True)
    targets = sorted(REF); i = 0; lg = 3.0; last = None; t0 = time.perf_counter(); its = 0
    while i < len(targets) and time.perf_counter() - t0 < 420:
        Ra.value = 10**lg
        try:
            prob.solve(); ok = prob.solver.getConvergedReason() > 0
        except Exception as e:
            ok = False
        its += prob.solver.getIterationNumber()
        if not ok:
            print(f"  Newton failed at Ra=1e{lg:.3f}", flush=True)
            if last is None or lg - last < 0.02:
                break
            w.x.array[:] = good; lg = (lg + last)/2; continue
        good, last = w.x.array.copy(), lg
        if abs(lg - np.log10(targets[i])) < 1e-9:
            R = targets[i]; val = fem.assemble_scalar(nuss)
            out.append(dict(Ra=R, Nu=val, ref=REF[R], err=abs(val/REF[R]-1), newton_total=its,
                            seconds=time.perf_counter()-t0)); print(out[-1], flush=True)
            fields[R] = (w.sub(2).collapse().x.array.copy(), w.sub(0).collapse().x.array.reshape(-1, 2).copy()); i += 1
        if i < len(targets):
            lg = min(last + step, np.log10(targets[i]))
    save("cavity", dict(dofs=n, runs=out, reached=10**last))
    np.savez("cavity_start.npz", w=good, Ra=10**last)
    tri = triangulation(T0); show = [r for r in (1e4, 1e6, 1e8, 1e7) if r in fields][:3]; show.sort()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    for a, r in zip(ax, show):
        c = a.tricontourf(tri, fields[r][0], np.linspace(-.5, .5, 21), cmap=HEAT)
        a.tricontour(tri, np.linalg.norm(fields[r][1], axis=1)[node_map(V0, T0)], 6, colors="#191919", linewidths=.6)
        k = next(o for o in out if o["Ra"] == r)
        a.set_title(f"Ra = 1e{np.log10(r):.0f}\nNu {k['Nu']:.3f}, reference {k['ref']:.3f}", loc="left")
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.colorbar(c, ax=ax, label="Temperature (lines: flow speed)")
    fig.savefig("cavity_cavity.png", dpi=160)
